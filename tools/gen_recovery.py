"""Recovery / off-distribution demonstrations: corrupt the scene, then record the expert re-planning.

Each episode = (unrecorded) nominal prefix with a corruption -> recorded PlanExpert recovery to the end.
Only the recovery part is saved, so every saved (obs, action-chunk) pair is a clean expert label for the
observed state (no gap inside an episode; the corrupted executed commands are never recorded).

Corruption types (--mix, weights):
  cart    arm pushed in Cartesian space (xy 2-6 cm, z +-2 cm, yaw +-0.35 rad) during a transit / descend
          segment, recording starts at the displaced state (incl. "hovering misaligned above the block").
  joint   arm pushed in joint space (|dq| 0.08-0.25 rad, random direction) at the same phases.
  miss    grasp target offset (xy 2-4 cm or z +3-4.5 cm) -> gripper closes on nothing; recording starts
          after the close (or after the empty lift): open, re-approach, re-grasp, finish.
  drop    block released during the late lift / carry, lands somewhere on the table; recording starts
          when it has settled: re-approach, re-grasp, finish.
  stall   (far-reach scenes, use with --seed-file from tools/mine_hard.py) orientation-first descent stalls
          above the block with wrist joint 4 saturated and the gripper half closed (the policy's observed
          failure); recording starts there: open, descend with the position-first weights, grasp, finish
          (pi/2 grasp only if the canonical re-grasp fails).
Optionally small DART noise (AR(1), labels clean) on the recorded recovery (--dart-frac, --dart-sigma).

Format/layout identical to piper_data (train.py reads it unchanged); episodes have variable length T and
do not start at the home pose. manifest_taskXX.jsonl holds the corruption parameters.
QA: tools/qa_demos.py assumes the fixed 187-step timeline -> use tools/qa_recovery.py for this set.

Usage:
  MUJOCO_GL=egl python tools/gen_recovery.py --out piper_data_rec --n-per-task 150 --workers 48
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gen_demos import STABLE, _task_objs  # noqa: E402

MAX_T = 420          # hard cap on recorded length (eval allows 500 steps)
DRAWS = 6            # corruption parameter draws per scene seed
MAX_SEEDS = 20       # alternative scene seeds per job

# (lo, hi) of the corruption time inside one 187-step pick-place, with sampling weights
PHASES = {"approach": ((12, 38), 0.22), "descend": ((40, 60), 0.25), "lift": ((84, 101), 0.10),
          "move": ((104, 136), 0.25), "place_descend": ((138, 152), 0.13), "retreat": ((170, 186), 0.05)}


def block_flat(quat):
    """True if one of the cube's local axes is within ~10 deg of world z (cube symmetry)."""
    w, x, y, z = quat
    # third row of the rotation matrix = world-z components of the local x/y/z axes
    return max(abs(2 * (x * z - w * y)), abs(2 * (y * z + w * x)), abs(1 - 2 * (x * x + y * y))) > 0.985


def in_hand(task, k, pairs):
    import numpy as np
    qadr = pairs[k][0]
    pos = task.d.qpos[qadr:qadr + 3]
    site = task.d.site_xpos[task.site]
    # holding a 5 cm cube blocks the fingers at grip_state ~0.70 (empty & closed is ~0)
    return task.grip_state() < 0.85 and pos[2] > 0.035 and np.linalg.norm(pos - site) < 0.03


def dart_gain_seg(info):
    """Noise envelope from the PlanExpert segment: 0 during gripper ramps and the 6 steps around them."""
    kind, i, dur, _name = info
    if kind in ("close", "open"):
        return 0.0
    if kind in ("descend", "place_descend"):
        return float(min(1.0, max(0.0, (dur - i - 6) / 6.0)))
    if kind in ("lift", "retreat"):
        return float(min(1.0, max(0.0, (i - 6) / 6.0)))
    return 1.0


def run_episode(tid, seed, ctype, draw, dart_sigma=0.0, dart_rho=0.8, record=True, want_colour=None,
                yaw_shift=0.0, pair=None):
    import numpy as np
    import env
    import expert as E

    task = _task_objs(tid)
    task.reset(np.random.default_rng(seed))
    pairs = task.source_dest_list()
    colour = task._plate_block or task._basket_block
    base = {"task": tid, "seed": int(seed), "ctype": ctype, "draw": int(draw), "colour": colour,
            "yaw_shift": yaw_shift, "dart_sigma": dart_sigma}
    if want_colour is not None and colour != want_colour:
        return {**base, "success": False, "skip": True}
    prng = np.random.default_rng([seed, 11, draw, int(1000 * yaw_shift)])
    nom = E.ScriptedExpert(task, yaw_shift=yaw_shift)
    nom.reset()
    ik = E.IK(task, w_ori=0.015)
    n_pp = len(pairs)
    kk = int(prng.integers(n_pp))                      # which pick-place gets corrupted
    if pair is not None:
        kk = int(pair)                                 # mined scenes: the pair with the hard grasp
    lo_cl, hi_cl = task.arm_range[:, 0], task.arm_range[:, 1]
    info = {}

    def step_nominal(t):
        st = task.state()
        a = nom.act(t, st)
        task.step(np.clip(a[:6], lo_cl, hi_cl), float(np.clip(a[6], 0, 1)))
        return a

    # ------------------------------------------------------------------ corrupted prefix (not recorded)
    if ctype in ("cart", "joint"):
        # retreat corruption only makes sense if another pick-place follows (else already successful)
        names = [n for n in PHASES if n != "retreat" or kk < n_pp - 1]
        w = np.array([PHASES[n][1] for n in names])
        ph = names[int(prng.choice(len(names), p=w / w.sum()))]
        lo, hi = PHASES[ph][0]
        t0 = kk * E.EP_LEN + int(prng.integers(lo, hi + 1))
        L = int(prng.integers(6, 13))
        ts = t0 - L
        for t in range(ts):
            step_nominal(t)
        if ctype == "cart":
            ang = prng.uniform(0, 2 * np.pi)
            r = prng.uniform(0.02, 0.06)
            dp = np.array([r * np.cos(ang), r * np.sin(ang), prng.uniform(-0.02, 0.02)])
            dyaw = prng.uniform(-0.35, 0.35)
            info.update(phase=ph, t0=t0, L=L, dp=dp.round(4).tolist(), dyaw=round(float(dyaw), 3))
        else:
            v = prng.standard_normal(6)
            dq = v / np.linalg.norm(v) * prng.uniform(0.08, 0.25)
            info.update(phase=ph, t0=t0, L=L, dq=dq.round(4).tolist())
        q_exec = None
        for t in range(ts, t0):
            st = task.state()
            a = nom.act(t, st)
            s = E.smoothstep((t - ts + 1) / L)
            if ctype == "cart":
                p, R = ik.fk(a[:6].astype(np.float64))
                pt = p + s * dp
                # never push into the table / the block below
                floor = 0.06 if ph in ("lift", "move", "place_descend") else 0.035
                pt[2] = max(pt[2], min(p[2], floor))
                c, sn = np.cos(s * dyaw), np.sin(s * dyaw)
                Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
                q_exec = ik.solve(a[:6] if q_exec is None else q_exec, pt, Rz @ R, w=0.015)
            else:
                q_exec = a[:6] + s * dq
            task.step(np.clip(q_exec, lo_cl, hi_cl), float(np.clip(a[6], 0, 1)))
        tl = t0 % E.EP_LEN
        if ph in ("approach", "descend"):
            stage = "pick"
        elif ph == "retreat":
            stage = "done"
        else:
            stage = "carry" if in_hand(task, kk, pairs) else "pick"
    elif ctype == "miss":
        t_desc = kk * E.EP_LEN + 38
        for t in range(t_desc):
            step_nominal(t)
        if prng.random() < 0.7:
            ang = prng.uniform(0, 2 * np.pi)
            r = prng.uniform(0.02, 0.04)
            dp = np.array([r * np.cos(ang), r * np.sin(ang), 0.0])
        else:
            dp = np.array([0.0, 0.0, prng.uniform(0.03, 0.045)])
        do_lift = bool(prng.random() < 0.5)
        t_end = kk * E.EP_LEN + (101 if do_lift else 75)
        info.update(dp=dp.round(4).tolist(), lift=do_lift)
        q_exec = None
        for t in range(t_desc, t_end + 1):
            st = task.state()
            a = nom.act(t, st)
            s = E.smoothstep((t - t_desc + 1) / 10.0)
            p, R = ik.fk(a[:6].astype(np.float64))
            q_exec = ik.solve(a[:6] if q_exec is None else q_exec, p + s * dp, R, w=0.015)
            task.step(np.clip(q_exec, lo_cl, hi_cl), float(np.clip(a[6], 0, 1)))
        t0 = t_end + 1
        if in_hand(task, kk, pairs):
            return {**base, **info, "success": False, "reject": "grasped anyway"}
        stage = "pick"
    elif ctype == "drop":
        t_drop = kk * E.EP_LEN + int(prng.integers(92, 131))
        for t in range(t_drop):
            a = step_nominal(t)
        if not in_hand(task, kk, pairs):
            return {**base, "success": False, "reject": "not carrying at drop time"}
        q_hold = a[:6].astype(np.float64)
        qadr, dadr = pairs[kk][0], pairs[kk][1]
        t = t_drop
        settle = None
        for j in range(150):
            task.step(np.clip(q_hold, lo_cl, hi_cl), float(min(1.0, (j + 1) / 4.0)))
            t += 1
            v = np.linalg.norm(task.d.qvel[dadr:dadr + 3])      # linear speed (m/s)
            w_ = np.linalg.norm(task.d.qvel[dadr + 3:dadr + 6])  # angular speed (rad/s)
            if j >= 12 and v < 0.01 and w_ < 0.1:
                settle = j
                break
        t0 = t
        info.update(t_drop=t_drop, settle=settle)
        if settle is None:
            return {**base, **info, "success": False, "reject": "block did not settle"}
        stage = "pick"
    elif ctype == "stall":
        # Policy failure mode in far-reach scenes: the gripper keeps its top-down orientation, wrist joint 4
        # saturates and the descent stops ~4 cm above the block; the gripper command drifts to a half-closed
        # value. Reproduced with the nominal expert whose orientation weight is NOT lowered during the
        # descent (w_lo = w_stall), then a gripper command ramp to g_stall and a hold. Canonical yaw (what the
        # policy imitates); the recovery below may use yaw_shift.
        w_stall = float(np.exp(prng.uniform(np.log(0.015), np.log(0.3))))
        g_stall = float(prng.uniform(0.55, 1.0))
        n_hold = int(prng.integers(5, 41))
        t_desc = kk * E.EP_LEN + 38
        for t in range(t_desc):
            step_nominal(t)
        nom.w_lo = w_stall
        for t in range(t_desc, kk * E.EP_LEN + 65):
            a = step_nominal(t)
        q_hold = a[:6].astype(np.float64)
        for j in range(11 + n_hold):
            g = 1.0 - (1.0 - g_stall) * (1.0 - float(E.CLOSE_RAMP[min(j + 1, 11)]))
            task.step(np.clip(q_hold, lo_cl, hi_cl), g)
        t0 = kk * E.EP_LEN + 65 + 11 + n_hold
        qadr = pairs[kk][0]
        gap = float(task.d.site_xpos[task.site][2] - task.d.qpos[qadr + 2])
        info.update(w_stall=round(w_stall, 4), g_stall=round(g_stall, 3), n_hold=n_hold, gap=round(gap, 4))
        if in_hand(task, kk, pairs):
            return {**base, **info, "success": False, "reject": "grasped anyway"}
        if gap < 0.02:
            return {**base, **info, "success": False, "reject": "no stall (reached the block)"}
        stage = "pick"
    else:
        raise ValueError(ctype)

    # validity of the corrupted state
    if env.task_success(task, pairs):
        return {**base, **info, "success": False, "reject": "already successful"}
    for k in range(kk, n_pp):
        q7 = task.d.qpos[pairs[k][0]:pairs[k][0] + 7]
        if not block_flat(q7[3:7]) and not (k == kk and stage == "carry"):
            return {**base, **info, "success": False, "reject": "block tilted"}
    if stage == "pick" and task.d.qpos[pairs[kk][0] + 2] > 0.04 and pairs[kk][3] != "stack_on_yellow":
        # block resting on something (the other block / basket rim) -> skip such odd scenes
        return {**base, **info, "success": False, "reject": "block not on the table"}

    # ------------------------------------------------------------------ recorded recovery
    pe = E.PlanExpert(task, yaw_shift=yaw_shift)
    st0 = task.state()
    pe.plan(st0, kk, stage)
    nrng = np.random.default_rng([seed, 13, draw])
    eps = np.zeros(6)
    F, W, S, A = [], [], [], []
    streak = 0
    n = 0
    while n < MAX_T:
        st = task.state()
        a = pe.act(st)
        if a is None:
            break
        if record:
            task.renderer.update_scene(task.d, camera="front_cam")
            F.append(task.renderer.render().copy())
            task.renderer.update_scene(task.d, camera="wrist_cam")
            W.append(task.renderer.render().copy())
        S.append(st)
        A.append(a)
        q = a[:6].astype(np.float64)
        if dart_sigma > 0:
            eps = dart_rho * eps + np.sqrt(1 - dart_rho ** 2) * dart_sigma * nrng.standard_normal(6)
            q = q + dart_gain_seg(pe.seg_info) * eps
        task.step(np.clip(q, lo_cl, hi_cl), float(np.clip(a[6], 0, 1)))
        streak = streak + 1 if env.task_success(task, pairs) else 0
        n += 1
    if n == 0:
        return {**base, **info, "success": False, "reject": "empty plan"}
    out = {**base, **info, "t0": int(t0), "stage": stage, "pair": kk, "T": n,
           "success": bool(streak >= STABLE and pe.done), "final_streak": int(streak)}
    if record:
        out["arrays"] = dict(front=np.stack(F), wrist=np.stack(W), state=np.stack(S).astype(np.float32),
                             action=np.stack(A).astype(np.float32))
    return out


def worker(job):
    import numpy as np
    import env
    tid, k, seed, ctype, sigma, path, colour = job[:7]
    pair = job[7] if len(job) > 7 else None
    max_seeds = job[8] if len(job) > 8 else MAX_SEEDS
    # stall recovery: canonical re-grasp first; the pi/2 grasp only if no canonical draw succeeds
    yaws = (0.0, 0.5 * np.pi) if ctype == "stall" else (0.0,)
    tried = []
    r = None
    for a in range(max_seeds):
        s = seed if a == 0 else seed * 7919 + a
        for ys, dr in [(y, d) for y in yaws for d in range(DRAWS)]:
            try:
                r = run_episode(tid, s, ctype, dr, dart_sigma=sigma, want_colour=colour, yaw_shift=ys,
                                pair=pair)
            except Exception as e:
                tried.append({"seed": s, "draw": dr, "error": repr(e)[:200]})
                r = None
                continue
            if r.get("skip"):
                break
            if r["success"]:
                break
            tried.append({kk: r[kk] for kk in ("seed", "draw", "reject", "final_streak", "T") if kk in r})
            r = None
        if r is not None and not r.get("skip") and r["success"]:
            break
        r = None
    if r is None:
        return {"task": tid, "k": k, "seed": seed, "ctype": ctype, "success": False, "tried": tried[-20:],
                "n_tried": len(tried)}
    arr = r.pop("arrays")
    r["k"] = k
    r["n_failed_attempts"] = len(tried)
    tmp = os.path.join(os.path.dirname(path), ".tmp_" + os.path.basename(path))
    np.savez_compressed(tmp, front=arr["front"], wrist=arr["wrist"], state=arr["state"], action=arr["action"],
                        instruction=np.array(env.TASKS[tid]), task_id=np.array(tid, dtype=np.int64))
    os.replace(tmp, path)
    r["path"] = path
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="piper_data_rec")
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--n-per-task", type=int, default=150)
    ap.add_argument("--seed-base", type=int, default=30_000_000)
    ap.add_argument("--mix", default="cart:0.33,joint:0.17,miss:0.27,drop:0.23")
    ap.add_argument("--dart-frac", type=float, default=0.25)
    ap.add_argument("--dart-sigma", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--balance-colour", type=int, default=1)
    ap.add_argument("--seed-file", default=None, help="JSON from tools/mine_hard.py (uses entry seed + pair)")
    ap.add_argument("--seed-split", type=int, default=-1, help="0/1: disjoint colour-balanced halves")
    args = ap.parse_args()
    if args.seed_base <= 0:
        raise SystemExit("seed_base must be > 0")
    import numpy as np
    import env
    mix = [(kv.split(":")[0], float(kv.split(":")[1])) for kv in args.mix.split(",")]
    cum = np.cumsum([w for _, w in mix]) / sum(w for _, w in mix)
    tasks = [int(x) for x in args.tasks.split(",")]
    os.makedirs(args.out, exist_ok=True)
    jobs = []
    if args.seed_file:
        from gen_demos import load_seed_list
        lists = load_seed_list(args.seed_file, args.seed_split)
        for tid in tasks:
            d = os.path.join(args.out, f"task{tid:02d}")
            os.makedirs(d, exist_ok=True)
            for k, e in enumerate(lists.get(tid, [])[:args.n_per_task]):
                u = (k * 0.6180339887 + 0.5) % 1.0
                ctype = mix[int(np.searchsorted(cum, u, side="right"))][0]
                sigma = args.dart_sigma if ((k * 0.7548776662 + 0.25) % 1.0) < args.dart_frac else 0.0
                path = os.path.join(d, f"episode_{k:04d}.npz")
                if not os.path.exists(path):
                    jobs.append((tid, k, e["seed"], ctype, sigma, path, None, e["pair"], 1))
    for tid in (tasks if not args.seed_file else []):
        d = os.path.join(args.out, f"task{tid:02d}")
        os.makedirs(d, exist_ok=True)
        task = env.MultiTask(env.build_model_for_task(tid), tid)
        k, j = 0, 0
        while k < args.n_per_task:
            want = ("red", "yellow")[k % 2] if (tid in (5, 6, 7, 8) and args.balance_colour) else None
            while True:
                seed = args.seed_base + 100_000 * tid + j
                j += 1
                if want is None:
                    break
                task.reset(np.random.default_rng(seed))
                if (task._plate_block or task._basket_block) == want:
                    break
            # low-discrepancy assignment of corruption type and DART over k (deterministic, extendable)
            u = (k * 0.6180339887 + 0.5) % 1.0
            ctype = mix[int(np.searchsorted(cum, u, side="right"))][0]
            sigma = args.dart_sigma if ((k * 0.7548776662 + 0.25) % 1.0) < args.dart_frac else 0.0
            path = os.path.join(d, f"episode_{k:04d}.npz")
            if not os.path.exists(path):
                jobs.append((tid, k, seed, ctype, sigma, path, want))
            k += 1
    print(f"{len(jobs)} episodes to generate with {args.workers} workers", flush=True)
    t0 = time.time()
    n_ok, fails = 0, []
    man = {tid: open(os.path.join(args.out, f"manifest_task{tid:02d}.jsonl"), "a") for tid in tasks}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(worker, jobs, chunksize=1)):
            man[r["task"]].write(json.dumps(r) + "\n")
            man[r["task"]].flush()
            if r.get("success"):
                n_ok += 1
            else:
                fails.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                el = time.time() - t0
                print(f"[{i+1}/{len(jobs)}] ok={n_ok} fail={len(fails)}  {el/60:.1f} min", flush=True)
    for f in man.values():
        f.close()
    print(f"done: ok={n_ok} fail={len(fails)}")
    for r in fails[:20]:
        print("  ", {kk: r[kk] for kk in ("task", "k", "ctype", "n_tried") if kk in r})


if __name__ == "__main__":
    main()
