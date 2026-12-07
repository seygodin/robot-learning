"""QA for tools/gen_recovery.py output (variable-length recovery episodes).

Checks every episode: shapes/dtypes, instruction/task_id, finite values, T == manifest T, the gripper
label contains the exact CLOSE_RAMP / OPEN_RAMP sub-sequences (pick stages: >= 1 close + 1 open; carry:
>= 1 open), the last gripper label is open, no action jump > 0.25 rad (released demos reach 0.5) between consecutive steps, and the
first action is close to the first state (re-planned from the measured state).
--replay N: re-simulates N random episodes from their manifest parameters (record=False) and checks the
actions are reproduced exactly (determinism / manifest completeness).

Usage: python tools/qa_recovery.py --data piper_data_rec [--replay 20]
"""
import argparse
import collections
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


def has_sub(g, ramp):
    n = len(ramp)
    return any(np.allclose(g[i:i + n], ramp, atol=1e-6) for i in range(len(g) - n + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--replay", type=int, default=0)
    args = ap.parse_args()
    probs = collections.defaultdict(list)
    mans = []
    n = 0
    for tid in range(10):
        mp_ = os.path.join(args.data, f"manifest_task{tid:02d}.jsonl")
        if not os.path.exists(mp_):
            continue
        man = {}
        for l in open(mp_):
            r = json.loads(l)
            if r.get("success"):
                man[os.path.basename(r["path"])] = r
        files = sorted(f for f in glob.glob(os.path.join(args.data, f"task{tid:02d}", "episode_*.npz"))
                       if re.fullmatch(r"episode_\d+\.npz", os.path.basename(f)))
        for f in files:
            n += 1
            r = man.get(os.path.basename(f))
            if r is None:
                probs["no manifest entry"].append(f)
                continue
            mans.append(r)
            with np.load(f) as d:
                T = d["action"].shape[0]
                ok = (d["front"].shape == (T, 240, 320, 3) and d["front"].dtype == np.uint8
                      and d["wrist"].shape == (T, 240, 320, 3) and d["state"].shape == (T, 7)
                      and d["state"].dtype == np.float32 and d["action"].dtype == np.float32
                      and str(d["instruction"]) == TASKS[tid] and int(d["task_id"]) == tid
                      and np.isfinite(d["action"]).all() and np.isfinite(d["state"]).all())
                if not ok:
                    probs["format"].append(f)
                if T != r["T"]:
                    probs["T != manifest"].append(f)
                a, s = d["action"], d["state"]
                g = a[:, 6]
                n_close_needed = 1 if r["stage"] == "pick" else 0
                if (n_close_needed and not has_sub(g, E.CLOSE_RAMP[1:])) or not has_sub(g, E.OPEN_RAMP[1:]):
                    probs["missing gripper ramp"].append(f)
                if g[-1] < 0.999:
                    probs["last grip not open"].append(f)
                jump = np.abs(np.diff(a[:, :6], axis=0)).max() if T > 1 else 0.0
                if jump > 0.25:   # released demos: per-episode max jump median 0.24, max 0.52
                    probs["action jump > 0.25"].append((f, round(float(jump), 3)))
                if np.abs(a[0, :6] - s[0, :6]).max() > 0.05:
                    probs["first action far from state"].append(f)
    print(f"episodes checked: {n}")
    c = collections.Counter((r["task"], r["ctype"]) for r in mans)
    for tid in range(10):
        row = {ct: c[(tid, ct)] for ct in ("cart", "joint", "miss", "drop")}
        Ts = [r["T"] for r in mans if r["task"] == tid]
        if Ts:
            print(f"task{tid}: {row}  T mean {np.mean(Ts):.0f} [{min(Ts)}, {max(Ts)}]")
    for k, v in probs.items():
        print(f"PROBLEM {k}: {len(v)}  e.g. {v[:3]}")
    if not probs:
        print("no problems")
    if args.replay:
        import gen_recovery as G
        rng = np.random.default_rng(0)
        sel = rng.choice(len(mans), size=min(args.replay, len(mans)), replace=False)
        bad = 0
        for i in sel:
            r = mans[i]
            out = G.run_episode(r["task"], r["seed"], r["ctype"], r["draw"], dart_sigma=r["dart_sigma"],
                                record=True, want_colour=None, yaw_shift=r["yaw_shift"])
            with np.load(r["path"]) as d:
                same = (out["success"] and out["arrays"]["action"].shape == d["action"].shape
                        and np.array_equal(out["arrays"]["action"], d["action"])
                        and np.array_equal(out["arrays"]["state"], d["state"])
                        # EGL rasterisation differs by 1 intensity level on ~1e-6 of the pixels
                        and np.abs(out["arrays"]["front"][::20].astype(int) - d["front"][::20]).max() <= 2)
            bad += not same
            if not same:
                print("REPLAY MISMATCH", r["path"])
        print(f"replay: {len(sel) - bad}/{len(sel)} reproduced exactly")


if __name__ == "__main__":
    main()
