"""QA for generated demos vs the released piper_data.

Checks per task: count, T, dtypes/shapes, instruction/task_id, gripper ramps identical to the original,
initial state = home, action range/mean/std vs original, colour balance + DART share + expert
first-try success rate (from manifest), and optionally writes a montage of first/grasp/last frames.

Usage: python tools/qa_demos.py --data piper_data_aug [--ref piper_data] [--montage qa.png]
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import expert as E
from tasks import TASKS


def load_stats(files, max_n=50):
    acts, s0 = [], []
    for f in files[:max_n]:
        with np.load(f) as d:
            acts.append(d["action"])
            s0.append(d["state"][0])
    a = np.concatenate(acts)
    return a.mean(0), a.std(0), a.min(0), a.max(0), np.array(s0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ref", default="piper_data")
    ap.add_argument("--montage", default=None)
    ap.add_argument("--max-check", type=int, default=100000)
    args = ap.parse_args()
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    problems = []
    tiles = []
    for tid in range(10):
        files = sorted(f for f in glob.glob(os.path.join(args.data, f"task{tid:02d}", "episode_*.npz"))
                       if re.fullmatch(r"episode_\d+\.npz", os.path.basename(f)))
        if not files:
            continue
        exp_T = 2 * E.EP_LEN if tid == 4 else E.EP_LEN
        for f in files[:args.max_check]:
            with np.load(f) as d:
                ok = (d["front"].shape == (exp_T, 240, 320, 3) and d["front"].dtype == np.uint8
                      and d["wrist"].shape == (exp_T, 240, 320, 3) and d["state"].shape == (exp_T, 7)
                      and d["action"].shape == (exp_T, 7) and d["state"].dtype == np.float32
                      and d["action"].dtype == np.float32 and str(d["instruction"]) == TASKS[tid]
                      and int(d["task_id"]) == tid and np.isfinite(d["action"]).all())
                g = d["action"][:, 6]
                ok &= np.allclose(g[64:76], E.CLOSE_RAMP, atol=1e-6) and np.allclose(g[156:166], E.OPEN_RAMP, atol=1e-6)
                if not ok:
                    problems.append(f)
        m, s, lo, hi, s0 = load_stats(files)
        rf = sorted(f for f in glob.glob(os.path.join(args.ref, f"task{tid:02d}", "episode_*.npz"))
                    if re.fullmatch(r"episode_\d+\.npz", os.path.basename(f)))
        rm, rs, rlo, rhi, rs0 = load_stats(rf)
        man = []
        mp = os.path.join(args.data, f"manifest_task{tid:02d}.jsonl")
        if os.path.exists(mp):
            man = [json.loads(l) for l in open(mp)]
        ok_eps = [r for r in man if r.get("success")]
        n_fail_attempts = sum(len(r.get("failed_attempts", [])) for r in ok_eps) + \
            sum(len(r.get("tried", [])) for r in man if not r.get("success"))
        cols = {}
        for r in ok_eps:
            cols[r.get("colour")] = cols.get(r.get("colour"), 0) + 1
        dart = sum(1 for r in ok_eps if r.get("dart_sigma", 0) > 0)
        print(f"task{tid}: n={len(files)} T={exp_T}  expert success {len(ok_eps)}/{len(ok_eps)+n_fail_attempts}"
              f"  colours={cols}  dart={dart}/{len(ok_eps)}")
        print(f"   action mean {m}  (orig {rm})")
        print(f"   action std  {s}  (orig {rs})")
        print(f"   state0 max|dev from orig mean| {np.abs(s0 - rs0.mean(0)).max():.4f}")
        if args.montage:
            with np.load(files[0]) as d:
                fr = d["front"]
                wr = d["wrist"]
                tiles.append(np.concatenate([fr[0], fr[64], fr[160], wr[64], wr[160]], axis=1))
    print(f"format problems: {len(problems)}", problems[:10])
    if args.montage and tiles:
        import cv2
        img = np.concatenate(tiles, axis=0)
        cv2.imwrite(args.montage, cv2.cvtColor(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)), cv2.COLOR_RGB2BGR))
        print("montage ->", args.montage)


if __name__ == "__main__":
    main()
