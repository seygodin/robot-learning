"""TILT-R simulator-branched corrective clips (replaces DAgger for the task-4 far-reach failures).

No policy in the loop: the S7 failure manifold was measured once (task-4 analysis, docs/CONSTRAINTS.md H-5:
finger resting on the block top, site 4 cm above the block centre, wrist joint 4 saturated, 11-17 mm off,
usually radially outward) and is sampled here directly by branching the simulator:

  stall (40%)       TiltGraspExpert prefix whose far pick is forced un-tilted (beta = 0, i.e. the canonical
                    saturated descend that jams), cut at tl in [44, 75]; 50% with an extra offset of 8-20 mm at
                    a bearing radial-outward +-60 deg and dz in [0, +1 cm] (ramped over 4-8 steps).
  tilt_offset (25%) TiltGraspExpert prefix cut at tl in [40, 64] with a 5-20 mm xy offset, +-0.25 rad yaw and
                    dz in [0, +2 cm].
  hover (20%)       prefix cut at tl in [28, 38] (approach end) displaced 5-25 mm in xy to a height in
                    [0.10, 0.14] m.
  air (15%)         TiltGraspExpert descend/close 10-30 mm beside the block (gripper closes on nothing).

The perturbation itself is never recorded. From the perturbed state tools/expert.py TiltPlanExpert re-plans
(direct tilted descend when low and aligned, open first after an air grasp) and is recorded until 10 steps
into the move after the re-grasp of the far pair; the rest is simulated unrecorded. A clip is saved only if
the episode succeeds (5-step streak, plan finished) AND the whole episode fits the evaluation budget
(t_branch + recovery <= 490 steps).

Usage: MUJOCO_GL=egl python tools/gen_branch.py --out piper_data_t4c2 --seed-file logs/t4_seeds_c2.json \
           --tasks 4 --n-per-task 300 --workers 40
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gen_demos import STABLE, _task_objs, load_seed_list  # noqa: E402
from gen_recovery import block_flat, in_hand  # noqa: E402

DRAWS = 6
T_BUDGET = 490
MIX = (("stall", 0.40), ("tilt_offset", 0.25), ("hover", 0.20), ("air", 0.15))


def run_branch(tid, seed, kf, btype, draw, record=True):
    import numpy as np
    import env
    import expert as E

    task = _task_objs(tid)
    task.reset(np.random.default_rng(seed))
    pairs = task.source_dest_list()
    prng = np.random.default_rng([seed, 23, draw, kf])
    lo, hi = task.arm_range[:, 0], task.arm_range[:, 1]
    base = {"task": tid, "seed": int(seed), "pair": int(kf), "btype": btype, "draw": int(draw)}
    ex = E.TiltGraspExpert(task)
    ex.reset()
    t0p = kf * E.EP_LEN
    info = {}

    def step_nom(t):
        a = ex.act(t, task.state())
        task.step(np.clip(a[:6], lo, hi), float(np.clip(a[6], 0, 1)))
        return a

    if btype == "stall":
        tb = t0p + int(prng.integers(44, 76))
        use_off = bool(prng.random() < 0.5)
    elif btype == "tilt_offset":
        tb = t0p + int(prng.integers(40, 65))
        use_off = True
    elif btype == "hover":
        tb = t0p + int(prng.integers(28, 39))
        use_off = True
    else:  # air
        tb = t0p + 76
        use_off = True
    L = int(prng.integers(4, 9)) if btype != "air" else 36
    ts = tb - L
    for t in range(t0p):
        step_nom(t)
    if btype == "stall":
        ex.beta_max = 0.0             # the far pick: canonical saturated descend (the jam the policy hits)
    for t in range(t0p, ts):
        step_nom(t)
    # offset target for the perturbation window
    blk = task.d.qpos[pairs[kf][0]:pairs[kf][0] + 3].copy()
    rad = blk[:2] / np.linalg.norm(blk[:2])
    if btype == "stall":
        ang = np.arctan2(rad[1], rad[0]) + prng.uniform(-np.pi / 3, np.pi / 3)
        r = prng.uniform(0.008, 0.020)
        dp = np.array([r * np.cos(ang), r * np.sin(ang), prng.uniform(0.0, 0.01)]) if use_off else np.zeros(3)
        dyaw, z_abs = 0.0, None
    elif btype == "tilt_offset":
        ang = prng.uniform(0, 2 * np.pi)
        r = prng.uniform(0.005, 0.020)
        dp = np.array([r * np.cos(ang), r * np.sin(ang), prng.uniform(0.0, 0.02)])
        dyaw, z_abs = prng.uniform(-0.25, 0.25), None
    elif btype == "hover":
        ang = prng.uniform(0, 2 * np.pi)
        r = prng.uniform(0.005, 0.025)
        dp = np.array([r * np.cos(ang), r * np.sin(ang), 0.0])
        dyaw, z_abs = 0.0, prng.uniform(0.10, 0.14)
    else:
        ang = prng.uniform(0, 2 * np.pi)
        r = prng.uniform(0.010, 0.030)
        dp = np.array([r * np.cos(ang), r * np.sin(ang), 0.0])
        dyaw, z_abs = 0.0, None
    info.update(t_branch=int(tb), L=L, dp=np.round(dp, 4).tolist(), dyaw=round(float(dyaw), 3),
                z_abs=None if z_abs is None else round(float(z_abs), 3))
    q_exec = None
    for t in range(ts, tb):
        st = task.state()
        a = ex.act(t, st)
        s = E.smoothstep((t - ts + 1) / (10 if btype == "air" else L))
        p, R = ex.ik.fk(a[:6].astype(np.float64))
        pt = p + s * dp
        if z_abs is not None:
            pt[2] = p[2] + s * (z_abs - p[2])
        pt[2] = max(pt[2], min(p[2], blk[2] + 0.005))
        c, sn = np.cos(s * dyaw), np.sin(s * dyaw)
        Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        q_exec = ex.ik.solve(a[:6] if q_exec is None else q_exec, pt, Rz @ R, w=0.015)
        task.step(np.clip(q_exec, lo, hi), float(np.clip(a[6], 0, 1)))
    # validity of the branch state
    if in_hand(task, kf, pairs) or (task.grip_state() < 0.85 and np.linalg.norm(
            task.d.qpos[pairs[kf][0]:pairs[kf][0] + 3] - task.d.site_xpos[task.site]) < 0.02):
        return {**base, **info, "success": False, "reject": "holding the block"}
    if env.task_success(task, pairs):
        return {**base, **info, "success": False, "reject": "already successful"}
    for k in range(kf, len(pairs)):
        if not block_flat(task.d.qpos[pairs[k][0] + 3:pairs[k][0] + 7]):
            return {**base, **info, "success": False, "reject": "block tilted"}
    info["gap"] = round(float(task.d.site_xpos[task.site][2] - task.d.qpos[pairs[kf][0] + 2]), 4)

    pe = E.TiltPlanExpert(task)
    pe.plan(task.state(), kf, "pick")
    info["rule"] = pe.rule
    if pe.rule != "direct" and task.d.site_xpos[task.site][2] < E.Z_HIGH - 0.01:
        # low but outside the direct-descend funnel -> 'rise and re-approach' labels next to 'down' labels
        return {**base, **info, "success": False, "reject": "low default (rise) recovery"}
    F, W, S, A = [], [], [], []
    in_window = True        # recorded part: until 10 steps into the move after the re-grasp of pair kf
    streak = 0
    n = 0
    while tb + n < 500:
        st = task.state()
        a = pe.act(st)
        if a is None:
            break
        if pe.cur["k"] == kf and pe.cur["name"] == "move" and pe.cur["i"] > 10:
            in_window = False
        if in_window:
            if record:
                task.renderer.update_scene(task.d, camera="front_cam")
                F.append(task.renderer.render().copy())
                task.renderer.update_scene(task.d, camera="wrist_cam")
                W.append(task.renderer.render().copy())
            S.append(st)
            A.append(a)
        task.step(np.clip(a[:6].astype(np.float64), lo, hi), float(np.clip(a[6], 0, 1)))
        streak = streak + 1 if env.task_success(task, pairs) else 0
        n += 1
    total = tb + n
    ok = len(A) > 0 and streak >= STABLE and pe.done and total <= T_BUDGET
    beta_kf = [b for k_, b in pe.betas if k_ == kf]
    out = {**base, **info, "T": len(A), "T_total": int(total),
           "beta": round(float(beta_kf[0]), 4) if beta_kf else None,
           "betas": [[int(k_), round(float(b), 4)] for k_, b in pe.betas],
           "success": bool(ok), "final_streak": int(streak)}
    if not ok:
        out["reject"] = "over budget" if (streak >= STABLE and total > T_BUDGET) else "recovery failed"
    elif record:
        out["arrays"] = dict(front=np.stack(F), wrist=np.stack(W), state=np.stack(S).astype(np.float32),
                             action=np.stack(A).astype(np.float32))
    return out


def worker(job):
    import numpy as np
    import env
    tid, k, seed, kf, btype, path = job
    tried = []
    r = None
    for dr in range(DRAWS):
        try:
            r = run_branch(tid, seed, kf, btype, dr)
        except Exception as e:
            tried.append({"draw": dr, "error": repr(e)[:200]})
            r = None
            continue
        if r["success"]:
            break
        tried.append({x: r.get(x) for x in ("draw", "reject", "T_total", "rule")})
        r = None
    if r is None:
        return {"task": tid, "k": k, "seed": seed, "pair": kf, "btype": btype, "success": False, "tried": tried}
    arr = r.pop("arrays")
    r.update(k=k, n_failed_draws=len(tried))
    tmp = os.path.join(os.path.dirname(path), ".tmp_" + os.path.basename(path))
    np.savez_compressed(tmp, front=arr["front"], wrist=arr["wrist"], state=arr["state"], action=arr["action"],
                        instruction=np.array(env.TASKS[tid]), task_id=np.array(tid, dtype=np.int64))
    os.replace(tmp, path)
    r["path"] = path
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-file", required=True)
    ap.add_argument("--tasks", default="4")
    ap.add_argument("--n-per-task", type=int, default=300)
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    import numpy as np
    lists = load_seed_list(args.seed_file)
    cum = np.cumsum([w for _, w in MIX])
    jobs = []
    for tid in [int(x) for x in args.tasks.split(",")]:
        d = os.path.join(args.out, f"task{tid:02d}")
        os.makedirs(d, exist_ok=True)
        for k, e in enumerate(lists.get(tid, [])[:args.n_per_task]):
            u = (k * 0.6180339887 + 0.5) % 1.0
            btype = MIX[int(np.searchsorted(cum, u, side="right"))][0]
            path = os.path.join(d, f"episode_{k:04d}.npz")
            if not os.path.exists(path):
                jobs.append((tid, k, int(e["seed"]), int(e["pair"]), btype, path))
    print(f"{len(jobs)} clips to generate with {args.workers} workers", flush=True)
    t0 = time.time()
    n_ok, fails = 0, []
    man = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(worker, jobs, chunksize=1)):
            tid = r["task"]
            if tid not in man:
                man[tid] = open(os.path.join(args.out, f"manifest_task{tid:02d}.jsonl"), "a")
            man[tid].write(json.dumps(r) + "\n")
            man[tid].flush()
            n_ok += bool(r.get("success"))
            if not r.get("success"):
                fails.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"[{i+1}/{len(jobs)}] ok={n_ok} fail={len(fails)}  {(time.time()-t0)/60:.1f} min", flush=True)
    for f in man.values():
        f.close()
    print(f"done: ok={n_ok} fail={len(fails)}")


if __name__ == "__main__":
    main()
