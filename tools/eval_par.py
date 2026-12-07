"""Parallel local evaluation: one process per task, spread over GPUs.

evaluate_multitask.py re-seeds `np.random.default_rng(seed)` at the start of every task, so running
each task in its own process with the same seed gives exactly the same scenes (and results) as the
official sequential run. Uses evaluate_multitask.run_episode / build_obs unchanged.

Usage:
  MUJOCO_GL=egl python tools/eval_par.py --ckpt-dir checkpoint/s1_g0_act_plus --seed 101 --gpus 1,2,3 \
      [--episodes 50] [--n-videos 2] [--out runs/eval/<name>_s101] [--cuda-graph]
Writes <out>/results.json (per-task successes, per-episode outcome) and prints the summary table.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def run_worker(args):
    import gl_select  # noqa: F401
    import mujoco
    import numpy as np

    import env
    import evaluate_multitask as ev
    import policy as policy_lib

    pol = policy_lib.load_policy(args.policy, ckpt_dir=args.ckpt_dir)
    tid = args.task
    instruction = env.TASKS[tid]
    model = env.build_model_for_task(tid)
    task = env.MultiTask(model, tid)
    task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
    rng = np.random.default_rng(args.seed)
    eps = []
    t0 = time.time()
    if args.n_videos > 0 or args.fail_videos:
        import imageio.v2 as imageio
        os.makedirs(args.out, exist_ok=True)
    for ep in range(args.episodes):
        # recording only copies the rendered obs, so it never changes the rollout or the rng stream
        record = ep < args.n_videos or args.fail_videos
        # same order as evaluate_multitask: run_episode() calls task.reset(rng) first
        success, frames = ev.run_episode(task, pol, rng, args.max_steps, instruction, record=record,
                                         required_stable_steps=args.stable_steps)
        info = {"ep": ep, "success": bool(success), "plate_block": task._plate_block,
                "basket_block": task._basket_block}
        eps.append(info)
        if record and frames and (ep < args.n_videos or not success):
            imageio.mimsave(os.path.join(args.out, f"task{tid:02d}_ep{ep:02d}_{'ok' if success else 'fail'}.mp4"),
                            frames, fps=env.CONTROL_HZ)
    task.renderer.close()
    res = {"task": tid, "n": len(eps), "success": sum(e["success"] for e in eps), "episodes": eps,
           "sec": time.time() - t0}
    with open(os.path.join(args.out, f"task{tid:02d}.json"), "w") as f:
        json.dump(res, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--policy", default="policy:ModelPolicy")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--stable-steps", type=int, default=5)
    ap.add_argument("--n-videos", type=int, default=0, help="save a video of the first N episodes per task")
    ap.add_argument("--fail-videos", action="store_true", help="also save a video of every failed episode")
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--gpus", default="1,2,3")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cuda-graph", action="store_true", help="set ACTPLUS_CUDA_GRAPH=1 (act_plus only, local speed-up)")
    ap.add_argument("--task", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.seed == 0:
        raise SystemExit("seed 0 is the training-data seed; use another one")
    if args.out is None:
        args.out = os.path.join(ROOT, "runs", "eval", f"{os.path.basename(args.ckpt_dir.rstrip('/'))}_s{args.seed}")
    os.makedirs(args.out, exist_ok=True)
    if args.task is not None:
        return run_worker(args)

    tasks = [int(t) for t in args.tasks.split(",")]
    gpus = args.gpus.split(",")
    # longest tasks first (task 4 is twice as long)
    order = sorted(tasks, key=lambda t: (t != 4, t != 9, t))
    procs = []
    t0 = time.time()
    for i, tid in enumerate(order):
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)], MUJOCO_GL="egl")
        if args.cuda_graph:
            e["ACTPLUS_CUDA_GRAPH"] = "1"
        cmd = [sys.executable, os.path.abspath(__file__), "--ckpt-dir", args.ckpt_dir, "--policy", args.policy,
               "--seed", str(args.seed), "--episodes", str(args.episodes), "--max-steps", str(args.max_steps),
               "--stable-steps", str(args.stable_steps), "--n-videos", str(args.n_videos), "--out", args.out,
               "--task", str(tid)] + (["--fail-videos"] if args.fail_videos else [])
        log = open(os.path.join(args.out, f"task{tid:02d}.log"), "w")
        procs.append((tid, subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)))
    bad = []
    for tid, p in procs:
        if p.wait() != 0:
            bad.append(tid)
    results = {}
    for tid in tasks:
        fp = os.path.join(args.out, f"task{tid:02d}.json")
        if os.path.exists(fp):
            results[tid] = json.load(open(fp))
    rates = [results[t]["success"] / results[t]["n"] for t in tasks if t in results]
    summary = {"ckpt": args.ckpt_dir, "seed": args.seed, "episodes": args.episodes,
               "per_task": {t: results[t]["success"] for t in results}, "mean": sum(rates) / max(1, len(rates)),
               "wall_min": (time.time() - t0) / 60, "failed_workers": bad}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(" ".join(f"t{t}:{results[t]['success']}/{results[t]['n']}" for t in sorted(results)))
    print(f"mean success {100 * summary['mean']:.1f}%  wall {summary['wall_min']:.1f} min  failed workers {bad}")


if __name__ == "__main__":
    main()
