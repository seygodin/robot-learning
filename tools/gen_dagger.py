"""DAgger-style recovery data: roll out a trained policy, let the PlanExpert take over, record the takeover.

The policy (policy:ModelPolicy on --ckpt) runs closed loop exactly like evaluate_multitask.py (same
build_obs, clipping and gripper handling). The expert takes over
  * "stall":  when the policy makes no progress (gripper site moved < 3 mm over 40 steps, not holding the
              block, t >= 60) -- the observed failure in far-reach scenes (hover ~4 cm above the block with
              wrist joint 4 saturated), or at t = 400 at the latest;
  * "random": at a uniformly drawn step t_k in [25, 260] (policy-induced state distribution).
From the takeover state the remaining task is re-planned by tools/expert.py PlanExpert and only that part
is recorded (images rendered before each step, like build_obs). Canonical grasp yaw first; if the recovery
fails, the scene is restored to the takeover state and the pi/2 grasp is tried. Episodes in which the
policy succeeds before a takeover are discarded (nothing to correct). Saved only if the recovery succeeds
(final success streak >= 5 and plan finished).

Usage:
  MUJOCO_GL=egl python tools/gen_dagger.py --ckpt checkpoint/s3_mix500_act_plus --out piper_data_dagger \
      --seed-file logs/hard_seeds.json --seed-split 0 --n-per-task 60 --gpus 2,3 --procs-per-gpu 6
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STABLE = 5
MAX_T = 420
STALL_WIN = 40


def snapshot(task):
    d = task.d
    return dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), act=d.act.copy(), ctrl=d.ctrl.copy(),
                qacc_warmstart=d.qacc_warmstart.copy(), time=d.time)


def restore(task, s):
    import mujoco
    d = task.d
    d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:] = s["qpos"], s["qvel"], s["act"], s["ctrl"]
    d.qacc_warmstart[:] = s["qacc_warmstart"]
    d.time = s["time"]
    mujoco.mj_forward(task.m, d)


def held(task, k, pairs):
    """Block k is between the closed fingers (lifted or not): grip_state blocked at ~0.70 by the cube and
    the cube centre at the grasp site. gen_recovery.in_hand additionally requires the cube to be lifted
    (z > 0.035), which mislabels a fresh grasp (cube still on the table) as 'pick' -> 'open and regrasp'."""
    import numpy as np
    from gen_recovery import in_hand
    qadr = pairs[k][0]
    near = np.linalg.norm(task.d.qpos[qadr:qadr + 3] - task.d.site_xpos[task.site]) < 0.02
    return in_hand(task, k, pairs) or (task.grip_state() < 0.85 and near)


def stage_at(task, pairs):
    """(pair index, stage) of the first pair whose block is not at its destination."""
    import env
    for k, (qadr, _d, _b, kind) in enumerate(pairs):
        pos = task.d.qpos[qadr:qadr + 3]
        dxy, dz = env._dest_pos(task, kind)
        if not env._dest_ok(kind, pos, dxy, dz):
            return k, ("carry" if held(task, k, pairs) else "pick")
    return len(pairs) - 1, "done"


def rollout(task, pol, tid, seed, mode, t_k, record, until_lift=False):
    """Policy prefix + expert takeover. Returns a result dict (with arrays if recorded and successful)."""
    import numpy as np
    import env
    import evaluate_multitask as ev
    import expert as E

    task.reset(np.random.default_rng(seed))
    pairs = task.source_dest_list()
    pol.reset()
    instr = env.TASKS[tid]
    lo, hi = task.arm_range[:, 0], task.arm_range[:, 1]
    hist = []
    streak = 0
    t_take = None
    reason = None
    for t in range(500):
        if mode == "random" and t == t_k:
            t_take, reason = t, "random"
            break
        # 40-step window: the nominal grasp keeps the arm still for ~15-20 steps (descend end + close ramp)
        if mode == "stall" and t >= 60 and len(hist) >= STALL_WIN:
            k, stg = stage_at(task, pairs)
            moved = np.linalg.norm(hist[-1] - hist[-STALL_WIN])
            if moved < 0.003 and not held(task, k, pairs) and stg != "done":
                t_take, reason = t, "stall"
                break
        if mode == "stall" and t >= 400:
            t_take, reason = t, "timeout"
            break
        obs = ev.build_obs(task, instr)
        a = np.asarray(pol.act(obs), dtype=np.float32)
        task.step(np.clip(a[:6], lo, hi), float(np.clip(a[6], 0.0, 1.0)))
        hist.append(task.d.site_xpos[task.site].copy())
        streak = streak + 1 if env.task_success(task, pairs) else 0
        if streak >= STABLE:
            return {"policy_success": True, "t_policy": t + 1}
    snap = snapshot(task)
    k0, stage = stage_at(task, pairs)
    out = {"policy_success": False, "t_take": t_take, "reason": reason, "pair": k0, "stage": stage}
    for ys in (0.0, 0.5 * np.pi):
        restore(task, snap)
        pe = E.PlanExpert(task, yaw_shift=ys)
        pe.plan(task.state(), k0, stage)
        F, W, S, A = [], [], [], []
        streak = 0
        n = 0
        rec_on = record
        while n < MAX_T:
            st = task.state()
            a = pe.act(st)
            if a is None:
                break
            # --record-until-lift (pick-stage takeovers): stop recording 10 steps into the move after the
            # re-grasp of pair k0; the rest is still simulated so that only successful recoveries are saved
            if until_lift and stage == "pick" and pe.cur["k"] == k0 and pe.cur["name"] == "move" \
                    and pe.cur["i"] > 10:
                rec_on = False
            if rec_on:
                task.renderer.update_scene(task.d, camera="front_cam")
                F.append(task.renderer.render().copy())
                task.renderer.update_scene(task.d, camera="wrist_cam")
                W.append(task.renderer.render().copy())
            if rec_on:
                S.append(st)
                A.append(a)
            task.step(np.clip(a[:6].astype(np.float64), lo, hi), float(np.clip(a[6], 0, 1)))
            streak = streak + 1 if env.task_success(task, pairs) else 0
            n += 1
        ok = n > 0 and streak >= STABLE and pe.done
        if ok:
            out.update(success=True, yaw_shift=ys, T=len(A), T_sim=n, final_streak=streak)
            if record:
                out["arrays"] = dict(front=np.stack(F), wrist=np.stack(W),
                                     state=np.stack(S).astype(np.float32), action=np.stack(A).astype(np.float32))
            return out
        out.setdefault("failed_yaws", []).append(ys)
    out["success"] = False
    return out


def worker_main(args):
    """One process: loads the policy once, works through its shard of jobs, appends to a shard manifest."""
    import gl_select  # noqa: F401
    import mujoco
    import numpy as np
    import env
    import policy as policy_lib

    jobs = json.load(open(args.jobs))
    pol = policy_lib.load_policy("policy:ModelPolicy", ckpt_dir=args.ckpt)
    tasks = {}
    man = open(args.manifest, "a")
    for job in jobs:
        tid, k, seeds, mode, path = job["task"], job["k"], job["seeds"], job["mode"], job["path"]
        if os.path.exists(path):
            continue
        if tid not in tasks:
            model = env.build_model_for_task(tid)
            task = env.MultiTask(model, tid)
            task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
            for cam in ("front_cam", "wrist_cam"):       # warm-up (first EGL render differs)
                task.renderer.update_scene(task.d, camera=cam)
                task.renderer.render()
            tasks[tid] = task
        task = tasks[tid]
        log = []
        res = None
        for i, seed in enumerate(seeds):
            rng = np.random.default_rng([seed, 17, k])
            t_k = int(rng.integers(25, 261))
            r = rollout(task, pol, tid, seed, mode, t_k, record=True, until_lift=args.record_until_lift)
            r["seed"] = int(seed)
            if mode == "random":
                r["t_k"] = t_k
            if r.get("success"):
                res = r
                break
            log.append({x: r.get(x) for x in ("seed", "policy_success", "reason", "stage", "failed_yaws")})
        rec = {"task": tid, "k": k, "mode": mode, "n_attempts": len(log), "attempts": log[-10:]}
        if res is not None:
            arr = res.pop("arrays")
            tmp = os.path.join(os.path.dirname(path), ".tmp_" + os.path.basename(path))
            np.savez_compressed(tmp, front=arr["front"], wrist=arr["wrist"], state=arr["state"],
                                action=arr["action"], instruction=np.array(env.TASKS[tid]),
                                task_id=np.array(tid, dtype=np.int64))
            os.replace(tmp, path)
            rec.update(res, path=path)
        else:
            rec["success"] = False
        man.write(json.dumps(rec) + "\n")
        man.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="piper_data_dagger")
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,8")
    ap.add_argument("--n-per-task", type=int, default=60)
    ap.add_argument("--seed-file", required=True, help="JSON from tools/mine_hard.py")
    ap.add_argument("--seed-split", type=int, default=-1)
    ap.add_argument("--mix", default="stall:0.7,random:0.3")
    ap.add_argument("--extra-seed-base", type=int, default=50_000_000,
                    help="fallback scenes when a mined scene yields nothing (policy succeeds / no recovery)")
    ap.add_argument("--tries", type=int, default=8, help="scenes tried per episode slot")
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--procs-per-gpu", type=int, default=6)
    ap.add_argument("--record-until-lift", action="store_true",
                    help="pick-stage takeovers: record only until 10 steps into the move after the re-grasp")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--jobs", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--manifest", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker_main(args)

    import numpy as np
    from gen_demos import load_seed_list
    lists = load_seed_list(args.seed_file, args.seed_split)
    mix = [(kv.split(":")[0], float(kv.split(":")[1])) for kv in args.mix.split(",")]
    cum = np.cumsum([w for _, w in mix]) / sum(w for _, w in mix)
    jobs = []
    for tid in [int(x) for x in args.tasks.split(",")]:
        d = os.path.join(args.out, f"task{tid:02d}")
        os.makedirs(d, exist_ok=True)
        entries = lists.get(tid, [])
        for k in range(args.n_per_task):
            u = (k * 0.6180339887 + 0.5) % 1.0
            mode = mix[int(np.searchsorted(cum, u, side="right"))][0]
            # mined hard scenes k, k+N, k+2N, ... (disjoint across slots, N = n_per_task), then fresh scenes
            seeds = [entries[i]["seed"] for i in range(k, len(entries), args.n_per_task)][:args.tries]
            seeds += [args.extra_seed_base + 100_000 * tid + 1000 * k + j for j in range(args.tries - len(seeds))]
            jobs.append({"task": tid, "k": k, "seeds": [int(s) for s in seeds], "mode": mode,
                         "path": os.path.join(d, f"episode_{k:04d}.npz")})
    jobs = [j for j in jobs if not os.path.exists(j["path"])]
    gpus = args.gpus.split(",")
    n_proc = len(gpus) * args.procs_per_gpu
    os.makedirs(os.path.join(args.out, "_shards"), exist_ok=True)
    procs = []
    t0 = time.time()
    for i in range(n_proc):
        shard = jobs[i::n_proc]
        if not shard:
            continue
        jp = os.path.join(args.out, "_shards", f"jobs_{i:02d}.json")
        json.dump(shard, open(jp, "w"))
        mp_ = os.path.join(args.out, "_shards", f"manifest_{i:02d}.jsonl")
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)], MUJOCO_GL="egl")
        cmd = [sys.executable, os.path.abspath(__file__), "--ckpt", args.ckpt, "--seed-file", args.seed_file,
               "--worker", "1", "--jobs", jp, "--manifest", mp_] + \
              (["--record-until-lift"] if args.record_until_lift else [])
        log = open(os.path.join(args.out, "_shards", f"log_{i:02d}.txt"), "a")
        procs.append(subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT))
    print(f"{len(jobs)} episode slots over {len(procs)} processes", flush=True)
    bad = [i for i, p in enumerate(procs) if p.wait() != 0]
    # merge shard manifests into per-task manifests
    recs = {}
    for f in sorted(os.listdir(os.path.join(args.out, "_shards"))):
        if not f.startswith("manifest_"):
            continue
        for l in open(os.path.join(args.out, "_shards", f)):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            key = (r["task"], r["k"])
            good = r.get("success") and os.path.exists(r.get("path", ""))
            # keep a successful record whose file exists; otherwise the latest record
            if good or not (recs.get(key, {}).get("success") and os.path.exists(recs[key].get("path", ""))):
                recs[key] = r
    recs = list(recs.values())
    for tid in sorted({r["task"] for r in recs}):
        with open(os.path.join(args.out, f"manifest_task{tid:02d}.jsonl"), "w") as f:
            for r in sorted((r for r in recs if r["task"] == tid), key=lambda r: r["k"]):
                f.write(json.dumps(r) + "\n")
    ok = sum(1 for r in recs if r.get("success"))
    print(f"done: ok={ok}/{len(recs)}  failed procs {bad}  {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
