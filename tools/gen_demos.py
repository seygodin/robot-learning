"""Generate our own expert demonstrations with the scripted IK expert (tools/expert.py).

Output layout/format is identical to piper_data (train.py reads it unchanged):
    <out>/taskXX/episode_NNNN.npz   front/wrist (T,240,320,3) uint8, state/action (T,7) float32,
                                    instruction (str scalar), task_id (int64 scalar)
    <out>/manifest_taskXX.jsonl     one line per saved episode (seed, dart, colour, success...)

Recording matches evaluate_multitask.build_obs: front_cam/wrist_cam rendered and state read *before*
each env step. Only episodes whose success criterion holds for >= 5 consecutive steps at the end are
saved. Seeds: seed = seed_base + 100000*task + k (never 0, disjoint from small eval seeds).

DART (recovery data): in a fraction of episodes the *executed* arm command gets AR(1)-correlated
Gaussian noise while the *recorded* action stays the clean expert command. The noise is tapered to 0
around the gripper close/open holds so that grasps stay reliable.

Usage:
  MUJOCO_GL=egl python tools/gen_demos.py --out piper_data_aug --n-per-task 200 --workers 32 \
      --dart-frac 0.4 --dart-sigma 0.03
  (resumable: existing episode files are skipped)
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STABLE = 5
E_LEN = 187   # one pick-place (tools/expert.py EP_LEN)


def dart_gain(tl):
    """Noise envelope over one 187-step pick-place (0 near the gripper holds)."""
    if 58 <= tl <= 80 or 150 <= tl <= 170:
        return 0.0
    if 52 <= tl < 58:
        return (58 - tl) / 6.0
    if 80 < tl <= 86:
        return (tl - 80) / 6.0
    if 144 <= tl < 150:
        return (150 - tl) / 6.0
    if 170 < tl <= 176:
        return (tl - 170) / 6.0
    return 1.0


_CACHE = {}


def _task_objs(tid):
    import mujoco
    import env
    if tid not in _CACHE:
        model = env.build_model_for_task(tid)
        task = env.MultiTask(model, tid)
        task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
        # The very first render of a fresh EGL Renderer differs from all later ones (shadow pass not yet
        # initialised: ~60% of pixels, up to 29 levels). Warm up once so that recorded frames do not
        # depend on the worker's history (replays then reproduce images up to +-1 rasterisation noise).
        for cam in ("front_cam", "wrist_cam"):
            task.renderer.update_scene(task.d, camera=cam)
            task.renderer.render()
        _CACHE[tid] = task
    return _CACHE[tid]


STRATEGIES = [0.0, 0.5 * 3.141592653589793]   # yaw_shift: default rule, then the other finger axis


def run_episode(tid, seed, dart_sigma, dart_rho=0.8, record=True, want_colour=None, yaw_shift=0.0, noise_draw=0,
                clip=None, expert="canon"):
    """clip=(t0, t1): simulate the whole episode (success judged at the end) but record only t0 <= t < t1."""
    import numpy as np
    import env
    import expert as E

    task = _task_objs(tid)
    rng = np.random.default_rng(seed)
    task.reset(rng)
    sdl = task.source_dest_list()
    colour = task._plate_block or task._basket_block
    if want_colour is not None and colour != want_colour:
        return {"task": tid, "seed": int(seed), "colour": colour, "success": False, "skip": True}
    ex = (E.TiltGraspExpert(task, yaw_shift=yaw_shift) if expert == "tilt"
          else E.ScriptedExpert(task, yaw_shift=yaw_shift))
    ex.reset()
    nrng = np.random.default_rng([seed, 7, noise_draw])
    eps = np.zeros(6)
    F, W, S, A = [], [], [], []
    streak = 0
    for t in range(ex.T):
        st = task.state()
        rec_t = record and (clip is None or clip[0] <= t < clip[1])
        if rec_t:
            task.renderer.update_scene(task.d, camera="front_cam")
            F.append(task.renderer.render().copy())
            task.renderer.update_scene(task.d, camera="wrist_cam")
            W.append(task.renderer.render().copy())
        a = ex.act(t, st)
        if rec_t:
            S.append(st)
            A.append(a)
        q = a[:6].astype(np.float64)
        if dart_sigma > 0:
            eps = dart_rho * eps + np.sqrt(1 - dart_rho ** 2) * dart_sigma * nrng.standard_normal(6)
            q = q + dart_gain(t % E.EP_LEN) * eps
        q = np.clip(q, task.arm_range[:, 0], task.arm_range[:, 1])
        task.step(q, float(np.clip(a[6], 0, 1)))
        streak = streak + 1 if env.task_success(task, sdl) else 0
    out = {"task": tid, "seed": int(seed), "T": ex.T, "dart_sigma": dart_sigma, "dart_rho": dart_rho, "colour": colour,
           "yaw_shift": yaw_shift, "noise_draw": noise_draw, "clip": list(clip) if clip else None,
           "expert": expert, "betas": [round(b, 4) for _, b in getattr(ex, "betas", [])],
           "success": bool(streak >= STABLE), "final_streak": int(streak)}
    if record:
        out["arrays"] = dict(front=np.stack(F), wrist=np.stack(W), state=np.stack(S).astype(np.float32),
                             action=np.stack(A).astype(np.float32))
    return out


MAX_TRIES = 40


def load_seed_list(path, split=-1):
    """{tid: [entry, ...]} from tools/mine_hard.py; split 0/1 keeps every other entry *per colour* so the
    two halves are disjoint and stay colour-balanced."""
    raw = json.load(open(path))
    out = {}
    for tid, entries in raw.items():
        rank = {}
        keep = []
        for e in entries:
            r = rank.get(e["colour"], 0)
            rank[e["colour"]] = r + 1
            if split < 0 or r % 2 == split:
                keep.append(e)
        out[int(tid)] = keep
    return out
NOISE_DRAWS = 3


def _attempts(tid, s, sigma, colour, rho=0.8, clean_fallback=False, clip=None, expert="canon"):
    """Strategy ladder for one scene seed. The yaw fallback (pi/2) is only allowed in scenes where the
    canonical noise-free expert fails, i.e. scenes the released demos cannot contain, so it never
    contradicts the released labels. DART episodes first retry with fresh noise draws."""
    log = []
    for nd in range(NOISE_DRAWS if sigma > 0 else 1):
        r = run_episode(tid, s, sigma, dart_rho=rho, want_colour=colour, noise_draw=nd, clip=clip, expert=expert)
        if r.get("skip") or r["success"]:
            return r, log
        log.append({"seed": s, "yaw_shift": 0.0, "noise_draw": nd, "final_streak": r["final_streak"]})
    if sigma > 0:
        canon = run_episode(tid, s, 0.0, want_colour=colour, record=False, expert=expert)
        if canon["success"]:
            if clean_fallback:   # fixed scene list: keep the scene, record the clean canonical run
                log.append({"seed": s, "note": "DART failed, canonical ok -> clean episode"})
                return run_episode(tid, s, 0.0, dart_rho=rho, want_colour=colour, clip=clip, expert=expert), log
            log.append({"seed": s, "note": "canonical ok -> no yaw fallback, next seed"})
            return None, log
    if expert == "tilt":      # TILT-R: canonical grasp yaw only (no pi/2 bimodality)
        return None, log
    r = run_episode(tid, s, sigma, dart_rho=rho, want_colour=colour, yaw_shift=STRATEGIES[1], clip=clip)
    if r["success"]:
        return r, log
    log.append({"seed": s, "yaw_shift": STRATEGIES[1], "final_streak": r["final_streak"]})
    return None, log


def worker(job):
    """Try the planned seed with the strategy ladder; on failure move on to alternative seeds."""
    import numpy as np
    import env
    tid, k, seed, sigma, path, colour = job[:6]
    rho = job[6] if len(job) > 6 else 0.8
    max_tries = job[7] if len(job) > 7 else MAX_TRIES   # 1 = only this scene (mined seed lists)
    clip = job[8] if len(job) > 8 else None
    expert = job[9] if len(job) > 9 else "canon"
    tried = []
    r = None
    done = False
    for a in range(max_tries):
        s = seed if a == 0 else seed * 7919 + a
        try:
            r, log = _attempts(tid, s, sigma, colour, rho, clean_fallback=(max_tries == 1), clip=clip,
                               expert=expert)
        except Exception as e:  # scene sampling errors etc.
            tried.append({"seed": s, "error": repr(e)})
            continue
        tried += log
        if r is not None and not r.get("skip") and r["success"]:
            done = True
            break
    if not done:
        return {"task": tid, "k": k, "seed": seed, "success": False, "tried": tried}
    arr = r.pop("arrays")
    r["k"] = k
    r["failed_attempts"] = tried
    if r["success"]:
        # temp name must not match the consumers' glob "episode_*.npz"
        tmp = os.path.join(os.path.dirname(path), ".tmp_" + os.path.basename(path))
        np.savez_compressed(tmp, front=arr["front"], wrist=arr["wrist"], state=arr["state"],
                            action=arr["action"], instruction=np.array(env.TASKS[tid]),
                            task_id=np.array(tid, dtype=np.int64))
        os.replace(tmp, path)
        r["path"] = path
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="piper_data_aug")
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--n-per-task", type=int, default=200)
    ap.add_argument("--seed-base", type=int, default=10_000_000)
    ap.add_argument("--dart-frac", type=float, default=0.4)
    ap.add_argument("--dart-sigma", type=float, default=0.03)
    ap.add_argument("--dart-rho", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--balance-colour", type=int, default=1, help="tasks 5-8: exactly 50/50 block colour")
    ap.add_argument("--seed-file", default=None, help="JSON from tools/mine_hard.py: use exactly these scenes")
    ap.add_argument("--seed-split", type=int, default=-1,
                    help="with --seed-file: 0/1 = every other entry per colour (two disjoint halves), -1 = all")
    ap.add_argument("--expert", default="canon", choices=["canon", "tilt"],
                    help="tilt = TiltGraspExpert (TILT-R far-reach fix, canonical yaw only)")
    ap.add_argument("--clip-grasp", action="store_true",
                    help="with --seed-file: record only t in [20, 112) of the mined (hard) pick-place")
    args = ap.parse_args()
    if args.seed_base <= 0:
        raise SystemExit("seed_base must be > 0 (seed 0 = the released data)")

    import numpy as np
    tasks = [int(x) for x in args.tasks.split(",")]
    os.makedirs(args.out, exist_ok=True)

    # Pre-pass (cheap, no rendering): decide which seeds to use so that colours are balanced.
    # The colour of tasks 5-8 is determined by the reset alone, so we can read it without simulating.
    import env
    jobs = []
    if args.seed_file:
        lists = load_seed_list(args.seed_file, args.seed_split)
        for tid in tasks:
            d = os.path.join(args.out, f"task{tid:02d}")
            os.makedirs(d, exist_ok=True)
            for k, e in enumerate(lists.get(tid, [])[:args.n_per_task]):
                sigma = args.dart_sigma if ((k * 0.6180339887) % 1.0) < args.dart_frac else 0.0
                path = os.path.join(d, f"episode_{k:04d}.npz")
                clip = (E_LEN * e["pair"] + 20, E_LEN * e["pair"] + 112) if args.clip_grasp else None
                if not os.path.exists(path):
                    jobs.append((tid, k, e["seed"], sigma, path, None, args.dart_rho, 1, clip, args.expert))
    for tid in (tasks if not args.seed_file else []):
        d = os.path.join(args.out, f"task{tid:02d}")
        os.makedirs(d, exist_ok=True)
        model = env.build_model_for_task(tid)
        task = env.MultiTask(model, tid)
        k, j = 0, 0
        while k < args.n_per_task:
            # tasks 5-8: colour alternates with k (even = red, odd = yellow) and the seed is the next one
            # in sequence with that colour -> deterministic and independent of n_per_task (extendable)
            want = ("red", "yellow")[k % 2] if (tid in (5, 6, 7, 8) and args.balance_colour) else None
            while True:
                seed = args.seed_base + 100_000 * tid + j
                j += 1
                if want is None:
                    break
                task.reset(np.random.default_rng(seed))
                if (task._plate_block or task._basket_block) == want:
                    break
            # DART on a deterministic subset (golden-ratio sequence over k)
            sigma = args.dart_sigma if ((k * 0.6180339887) % 1.0) < args.dart_frac else 0.0
            path = os.path.join(d, f"episode_{k:04d}.npz")
            if not os.path.exists(path):
                jobs.append((tid, k, seed, sigma, path, want, args.dart_rho, MAX_TRIES, None, args.expert))
            k += 1
    print(f"{len(jobs)} episodes to generate with {args.workers} workers", flush=True)

    t0 = time.time()
    n_ok, n_fail, fails = 0, 0, []
    ctx = mp.get_context("spawn")
    man = {tid: open(os.path.join(args.out, f"manifest_task{tid:02d}.jsonl"), "a") for tid in tasks}
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(worker, jobs, chunksize=1)):
            man[r["task"]].write(json.dumps(r) + "\n")
            man[r["task"]].flush()
            if r.get("success"):
                n_ok += 1
            else:
                n_fail += 1
                fails.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                el = time.time() - t0
                print(f"[{i+1}/{len(jobs)}] ok={n_ok} fail={n_fail}  {el/60:.1f} min  "
                      f"({el/(i+1):.2f} s/ep effective)", flush=True)
    for f in man.values():
        f.close()
    print(f"done: ok={n_ok} fail={n_fail}")
    if fails:
        print("failed (rerun with a different --seed-base offset or inspect):")
        for r in fails[:30]:
            print("  ", r)


if __name__ == "__main__":
    main()
