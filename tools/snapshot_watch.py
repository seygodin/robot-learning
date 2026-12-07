"""Copy a train.py checkpoint folder every time weights.safetensors changes (train.py keeps only the
best-val checkpoint; we select the final checkpoint by closed-loop success instead).

Usage: python tools/snapshot_watch.py --ckpt checkpoint/s1_g0 --log logs/s1_g0.log [--interval 30]
Snapshots: <ckpt>_snaps/snap_NNN_ep<epoch>/ (epoch parsed from the training log if given).
Exits when the training process writes "best val" (end of train.py) into the log, or on Ctrl-C.
"""
import argparse
import os
import re
import shutil
import time


def last_epoch(log):
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 3_000_000))
            txt = f.read().decode("utf-8", "ignore").replace("\r", "\n")
    except OSError:
        return None, False
    eps = re.findall(r"epoch\s+(\d+)/\d+\s+train loss", txt)  # last *completed* epoch
    return (int(eps[-1]) if eps else None), ("best val" in txt and "saved to" in txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--interval", type=float, default=30)
    args = ap.parse_args()
    w = os.path.join(args.ckpt, "weights.safetensors")
    snaps = args.ckpt.rstrip("/") + "_snaps"
    os.makedirs(snaps, exist_ok=True)
    last = None
    n = len(os.listdir(snaps))
    while True:
        finished = False
        if os.path.exists(w):
            mt = os.path.getmtime(w)
            if mt != last:
                time.sleep(5)  # let save_artifacts finish writing all 4 files
                ep, finished = last_epoch(args.log) if args.log else (None, False)
                dst = os.path.join(snaps, f"snap_{n:03d}" + (f"_ep{ep}" if ep is not None else ""))
                shutil.copytree(args.ckpt, dst)
                print(f"snapshot -> {dst}", flush=True)
                n += 1
                last = mt
        if args.log:
            _, finished = last_epoch(args.log)
        if finished and last is not None and os.path.getmtime(w) == last:
            print("training finished", flush=True)
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
