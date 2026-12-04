"""Run the official evaluation for a SUBSET of tasks (dev-time speedup only).

Reuses evaluate_multitask.run_episode / wilson_ci unchanged and seeds each task
exactly like evaluate_multitask.main (rng = default_rng(seed) per task, policy.reset()
per episode), so per-task results match the official script. Final reported numbers
should still come from evaluate_multitask.py.

Resumable: each finished episode is appended to <json>.task<T>.progress.jsonl. On restart,
finished episodes are skipped by replaying only task.reset(rng) (the episode rng is used
solely by reset), so the remaining episodes see exactly the same initial conditions.

Usage: python tools/eval_tasks.py --ckpt-dir checkpoint/act --seed 42 --tasks 0,1 --json out.json
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate_multitask as ev  # imports gl_select before mujoco
import mujoco
import numpy as np

import env
import policy as policy_lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="policy:ModelPolicy")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tasks", required=True, help="comma-separated task ids")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=ev.MAX_STEPS)
    ap.add_argument("--stable-steps", type=int, default=ev.REQUIRED_STABLE_STEPS)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    pol = policy_lib.load_policy(args.policy, ckpt_dir=args.ckpt_dir)
    results = {}
    for tid in [int(t) for t in args.tasks.split(",")]:
        t0 = time.time()
        model = env.build_model_for_task(tid)
        task = env.MultiTask(model, tid)
        task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
        rng = np.random.default_rng(args.seed)
        prog_path = f"{args.json}.task{tid}.progress.jsonl"
        done = []
        if os.path.exists(prog_path):
            with open(prog_path) as f:
                done = [json.loads(line) for line in f if line.strip()]
            done = done[:args.episodes]
        try:
            for _ in done:                      # fast-forward the episode rng
                task.reset(rng)
            if done:
                print(f"[task {tid}] resuming after {len(done)} episodes", flush=True)
            n_success = sum(int(d["ok"]) for d in done)
            with open(prog_path, "a") as prog:
                for ep in range(len(done), args.episodes):
                    ok, _ = ev.run_episode(task, pol, rng, args.max_steps, env.TASKS[tid],
                                           record=False, required_stable_steps=args.stable_steps)
                    n_success += ok
                    prog.write(json.dumps({"ep": ep, "ok": bool(ok)}) + "\n")
                    prog.flush()
        finally:
            task.renderer.close()
        lo, hi = ev.wilson_ci(n_success, args.episodes)
        results[tid] = {"success": int(n_success), "episodes": args.episodes,
                        "ci95": [lo, hi], "seconds": round(time.time() - t0, 1)}
        print(f"[task {tid}] {n_success}/{args.episodes}  ({time.time() - t0:.0f}s)", flush=True)
    with open(args.json, "w") as f:
        json.dump({"ckpt_dir": args.ckpt_dir, "seed": args.seed, "tasks": results}, f, indent=2)


if __name__ == "__main__":
    main()
