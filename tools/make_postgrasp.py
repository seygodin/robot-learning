"""Recover the conflict-free part of episodes that the TILT-R conflict scan excluded.

scan_conflicts.py flags only PRE-grasp frames (open-gripper descend labels with joint-4 margin < 0.08 and
'rise and re-approach' labels). In a single-pair task everything after the successful grasp (lift, carry,
place, release, retreat) has the gripper label closed until the release and never matches either rule, so
it is ordinary, non-conflicting data that the whole-episode exclusion threw away.

For every listed episode of a single-pair task (task 4 has two picks -> skipped) this writes the clip
[c + LAG, end), c = the last gripper-label close edge (the successful grasp; earlier edges are failed
attempts in recovery/DAgger episodes), LAG = 4 steps so the measured gripper already holds the block
(state[6] ~0.70) and the start state cannot be confused with a pre-grasp one. Clips are kept only if
state[c+LAG, 6] < 0.75 (really holding) and at least MIN_LEN frames remain.

Usage: python tools/make_postgrasp.py --exclude logs/x_exclude_all.txt --out piper_data_xpost [--workers 32]
Writes <out>/taskXX/episode_k.npz + <out>/manifest_taskXX.jsonl (source path, c, start, length).
"""
import argparse
import json
import multiprocessing as mp
import os
import re

LAG = 4
MIN_LEN = 20
SKIP_TASKS = {4}


def task_of(path):
    m = re.search(r"/task(\d\d)/", path)
    return int(m.group(1)) if m else None


def one(job):
    import numpy as np
    src, dst = job
    with np.load(src) as z:
        arr = {k: z[k] for k in z.files}
    g = arr["action"][:, 6]
    edges = np.nonzero((g[1:] < 0.5) & (g[:-1] >= 0.5))[0] + 1
    if not len(edges):
        return {"src": src, "skip": "no close"}
    c = int(edges[-1])
    s = c + LAG
    n = len(g)
    if n - s < MIN_LEN:
        return {"src": src, "skip": f"short ({n - s})"}
    if float(arr["state"][s, 6]) >= 0.75:
        return {"src": src, "skip": f"not holding (state6={float(arr['state'][s, 6]):.2f})"}
    out = {k: (v[s:] if k in ("front", "wrist", "state", "action") else v) for k, v in arr.items()}
    tmp = dst + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, dst)
    return {"src": src, "path": dst, "close": c, "start": s, "T": n - s, "T_src": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    srcs = [l.strip() for l in open(args.exclude) if l.strip()]
    by_task = {}
    for p in srcs:
        t = task_of(p)
        if t is None or t in SKIP_TASKS:
            continue
        by_task.setdefault(t, []).append(p)
    jobs = []
    for t, ps in sorted(by_task.items()):
        d = os.path.join(args.out, f"task{t:02d}")
        os.makedirs(d, exist_ok=True)
        for k, p in enumerate(sorted(ps)):
            jobs.append((p, os.path.join(d, f"episode_{k:04d}.npz")))
    with mp.Pool(args.workers) as pool:
        res = pool.map(one, jobs, chunksize=4)
    # renumber kept clips densely per task (make_mix expects episode_<n>.npz; gaps are harmless but untidy)
    for t in sorted(by_task):
        rows = [r for r in res if "path" in r and f"/task{t:02d}/" in r["path"]]
        d = os.path.join(args.out, f"task{t:02d}")
        for k, r in enumerate(sorted(rows, key=lambda r: r["path"])):
            new = os.path.join(d, f"episode_{k:04d}.npz")
            if r["path"] != new:
                os.replace(r["path"], new)
                r["path"] = new
        with open(os.path.join(args.out, f"manifest_task{t:02d}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        skipped = [r for r in res if "skip" in r and f"/task{t:02d}/" in r["src"]]
        print(f"task{t:02d}: {len(rows)} clips, {sum(r['T'] for r in rows)} frames, skipped {len(skipped)} "
              f"{sorted(set(r['skip'].split(' ')[0] for r in skipped))}", flush=True)


if __name__ == "__main__":
    main()
