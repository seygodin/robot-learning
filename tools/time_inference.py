"""Measure policy.ModelPolicy.act() latency (one control step: preprocessing + predict + temporal ensembling).

Usage:
  python tools/time_inference.py --ckpt-dir checkpoint/s11_rob_ft --device cuda
  CUDA_VISIBLE_DEVICES= python tools/time_inference.py --ckpt-dir checkpoint/s11_rob_ft --device cpu --threads 2
Measured (S9/S11 architecture): RTX A5000 bf16 12.8 ms (p95 13.3), CPU 8 threads 41.8 ms, CPU 2 threads 79.6 ms.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import env  # noqa: E402
import policy as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--n", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    pol = P.ModelPolicy(args.ckpt_dir, device=args.device)
    rng = np.random.default_rng(7)
    obs = {"front": rng.integers(0, 255, (env.IMG_H, env.IMG_W, 3), dtype=np.uint8),
           "wrist": rng.integers(0, 255, (env.IMG_H, env.IMG_W, 3), dtype=np.uint8),
           "state": np.zeros(7, np.float32), "instruction": env.TASKS[4]}
    n = args.n or (200 if args.device == "cuda" else 30)
    for _ in range(10):
        pol.act(obs)
    ts = []
    for _ in range(n):
        if args.device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        pol.act(obs)
        if args.device == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    print(f"{args.device} threads={torch.get_num_threads()}: mean {ts.mean():.1f} ms, p50 {np.median(ts):.1f}, "
          f"p95 {np.percentile(ts, 95):.1f}, max {ts.max():.1f}")


if __name__ == "__main__":
    main()
