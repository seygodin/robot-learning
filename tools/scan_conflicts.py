"""TILT-R label-conflict scan: list training episodes whose labels contradict the TiltGraspExpert /
TiltPlanExpert labels in the far-reach pre-grasp regime (task-4 failure analysis, docs/CONSTRAINTS.md H-5).

flag(ep): some frame i is a pre-grasp label (gripper label > 0.9 and a close (< 0.5) within the next 30
          labels) whose FK grasp-site z < 0.10 and joint-4 margin < TILT_M_REQ (0.08) -- exactly the descends
          TiltGraspExpert would tilt (the un-tilted near-saturated descend the policy jams in).
rise(ep): some frame i with the measured state low (site z < Z_HIGH - 0.01), gripper open, within 3 cm (xy)
          of the next grasp point (FK of the label at the next close), whose label min(15 steps later, the
          last open label before the close) is > 1 cm higher than the state (old PlanExpert 'rise and
          re-approach' rule).

Usage: python tools/scan_conflicts.py --tasks 4 --roots piper_data piper_data_aug ... --out logs/t4_exclude.txt
"""
import argparse
import collections
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mujoco
import numpy as np

import env
import expert as E


def scan_episode(path, m, d, arm_qadr, site, lo4, hi4):
    with np.load(path) as z:
        S, A = z["state"], z["action"]
    n = len(A)

    def fk_z(q):
        d.qpos[arm_qadr] = q[:6]
        mujoco.mj_kinematics(m, d)
        return d.site_xpos[site].copy()

    pa = np.array([fk_z(a) for a in A])
    ps = np.array([fk_z(s) for s in S])
    g = A[:, 6]
    closes = np.nonzero((g[1:] < 0.5) & (g[:-1] >= 0.5))[0] + 1
    m4 = np.minimum(A[:, 4] - lo4, hi4 - A[:, 4])
    flag = 0
    rise = 0
    for i in range(n):
        nxt = closes[closes > i]
        if g[i] <= 0.9 or not len(nxt):
            continue
        c = nxt[0]
        if c - i <= 30 and pa[i, 2] < 0.10 and m4[i] < E.TILT_M_REQ:
            flag += 1
        if c - i <= 130 and S[i, 6] > 0.9 and ps[i, 2] < E.Z_HIGH - 0.01 \
                and np.hypot(*(ps[i, :2] - pa[c, :2])) < 0.03:
            j = min(i + 15, c - 1)           # stay before the close (the lift after a grasp is not a rise)
            if j > i and g[j] > 0.9 and pa[j, 2] - ps[i, 2] > 0.01:
                rise += 1
    return flag, rise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="4")
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = []
    for tid in [int(t) for t in args.tasks.split(",")]:
        task = env.MultiTask(env.build_model_for_task(tid), tid)
        m = task.m
        d = mujoco.MjData(m)
        lo4, hi4 = task.arm_range[4]
        for root in args.roots:
            files = sorted(f for f in glob.glob(os.path.join(root, f"task{tid:02d}", "episode_*.npz"))
                           if re.fullmatch(r"episode_\d+\.npz", os.path.basename(f)))
            c = collections.Counter()
            for f in files:
                fl, ri = scan_episode(f, m, d, task.arm_qadr, task.site, lo4, hi4)
                c["eps"] += 1
                c["flag"] += fl > 0
                c["rise"] += ri > 0
                if fl or ri:
                    c["excl"] += 1
                    out.append(os.path.realpath(f))
            print(f"task{tid} {root:22s} eps {c['eps']:4d}  flag {c['flag']:4d}  rise {c['rise']:4d}  "
                  f"excluded {c['excl']:4d}", flush=True)
    with open(args.out, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"{len(out)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
