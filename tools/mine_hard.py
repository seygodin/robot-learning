"""Mine "hard" scenes: the canonical expert's grasp needs wrist joint 4 within --margin rad of its limit.

Why: on 1500 eval episodes (S3 checkpoint, seeds 101/202/303) every policy failure happened in a scene
whose canonical grasp has joint-4 margin < 0.03 rad (far reach; 22% of scenes). The policy stalls ~4 cm
above the block with joint 4 saturated. Such scenes are mined here for targeted demos / stall recovery.

Only the scene reset and the nominal expert up to the end of each grasp window are simulated (no
rendering). Output JSON: {"<tid>": [{"seed", "colour", "margin", "pair"}, ...]} in seed order; tasks 5-8
alternate red/yellow (balanced) like gen_demos.

Usage: MUJOCO_GL=egl python tools/mine_hard.py --out logs/hard_seeds.json --n-per-task 60 --workers 40
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

J4 = 4
GRASP_WIN = (50, 76)     # descend end + close window inside one 187-step pick-place


def scene_margin(args):
    """(seed, colour, min joint-4 margin over the grasp windows, pair index with the min margin)."""
    import numpy as np
    import expert as E
    from gen_demos import _task_objs
    tid, seed = args
    task = _task_objs(tid)
    task.reset(np.random.default_rng(seed))
    colour = task._plate_block or task._basket_block
    ex = E.ScriptedExpert(task)
    ex.reset()
    d_blocks = float(np.linalg.norm(task.d.qpos[task.cube_qadr:task.cube_qadr + 2]
                                    - task.d.qpos[task.yellow_qadr:task.yellow_qadr + 2]))
    lo, hi = task.arm_range[:, 0], task.arm_range[:, 1]
    best, pair = 9.0, 0
    t_end = (ex.n_pp - 1) * E.EP_LEN + GRASP_WIN[1]
    for t in range(t_end + 1):
        a = ex.act(t, task.state())
        tl = t % E.EP_LEN
        if GRASP_WIN[0] <= tl <= GRASP_WIN[1]:
            m = float(min(a[J4] - lo[J4], hi[J4] - a[J4]))
            if m < best:
                best, pair = m, t // E.EP_LEN
        task.step(np.clip(a[:6], lo, hi), float(np.clip(a[6], 0, 1)))
    return seed, colour, best, pair, d_blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,8")
    ap.add_argument("--n-per-task", type=int, default=60)
    ap.add_argument("--seed-base", type=int, default=40_000_000)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--max-scan", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--keep-all", action="store_true", help="store every scanned scene (with margin) instead")
    args = ap.parse_args()
    out = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for tid in [int(x) for x in args.tasks.split(",")]:
            seeds = [args.seed_base + 100_000 * tid + j for j in range(args.max_scan)]
            res = pool.map(scene_margin, [(tid, s) for s in seeds], chunksize=8)
            hard = [r for r in res if r[2] < args.margin]   # r = (seed, colour, margin, pair, d_blocks)
            sel = []
            if tid in (5, 6, 7, 8):
                pools = {c: [r for r in hard if r[1] == c] for c in ("red", "yellow")}
                for k in range(args.n_per_task):
                    c = ("red", "yellow")[k % 2]
                    if pools[c]:
                        sel.append(pools[c].pop(0))
            else:
                sel = hard[:args.n_per_task]
            sel.sort(key=lambda r: r[0])
            if args.keep_all:
                sel = sorted(res, key=lambda r: r[0])
            out[str(tid)] = [{"seed": int(s), "colour": c, "margin": round(m, 4), "pair": int(p),
                              "d_blocks": round(db, 4)} for s, c, m, p, db in sel]
            print(f"task{tid}: scanned {len(res)}, hard {len(hard)} ({100 * len(hard) / len(res):.1f}%), "
                  f"selected {len(sel)}", flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()
