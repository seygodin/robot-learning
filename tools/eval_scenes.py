"""Closed-loop evaluation on an explicit list of scenes (gate sets of hard / far-reach scenes).

Scene = task.reset(np.random.default_rng(scene_seed)) (the same convention as mine_hard / gen_demos /
gen_dagger), then the episode runs exactly like evaluate_multitask.run_episode (500 steps, 5-step streak).
Besides success it logs, per episode, the number of grasp attempts (gripper command crossing below 0.5),
the steps to success, and the min joint-4 margin of the policy's commands during the first pre-grasp descent
(gripper open, site z < 0.10, before the first close) -- ~0 = un-tilted saturated descend, >0 = tilted grasp.

Seed file: JSON {"<tid>": [{"seed": ..., ...}, ...]} (mine_hard output or a selection of it).
Usage:
  MUJOCO_GL=egl python tools/eval_scenes.py --ckpt-dir checkpoint/s8_mix9_seed1 --seed-file logs/x_gate.json \
      --gpus 2,3 --procs-per-gpu 5 --out runs/scenes/<name> [--repeats 1] [--n-per-task 40]
Writes <out>/results.json and prints per-task success / mean attempts.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def worker(args):
    import gl_select  # noqa: F401
    import mujoco
    import numpy as np

    import env
    import evaluate_multitask as ev
    import policy as policy_lib

    jobs = json.load(open(args.jobs))
    pol = policy_lib.load_policy(args.policy, ckpt_dir=args.ckpt_dir)
    tasks = {}
    out = []
    for tid, seed, rep in jobs:
        if tid not in tasks:
            m = env.build_model_for_task(tid)
            t = env.MultiTask(m, tid)
            t.renderer = mujoco.Renderer(m, height=env.IMG_H, width=env.IMG_W)
            tasks[tid] = t
        task = tasks[tid]
        lo, hi = task.arm_range[:, 0], task.arm_range[:, 1]
        task.reset(np.random.default_rng(seed))
        pairs = task.source_dest_list()
        pol.reset()
        streak, success, closes, prev_g, m4 = 0, False, 0, 1.0, 9.0
        steps = 0
        for _ in range(args.max_steps):
            obs = ev.build_obs(task, env.TASKS[tid])
            a = np.asarray(pol.act(obs), dtype=np.float32)
            arm = np.clip(a[:6], lo, hi)
            g = float(np.clip(a[6], 0.0, 1.0))
            # joint-4 margin of the first pre-grasp descent only (open gripper, low, before the first close);
            # lifts / place descents also saturate j4 and would pin the metric to 0
            if closes == 0 and g > 0.9 and task.d.site_xpos[task.site][2] < 0.10:
                m4 = min(m4, float(min(arm[4] - lo[4], hi[4] - arm[4])))
            if prev_g >= 0.5 > g:
                closes += 1
            prev_g = g
            task.step(arm, g)
            steps += 1
            streak = streak + 1 if env.task_success(task, pairs) else 0
            if streak >= args.stable_steps:
                success = True
                break
        out.append({"task": tid, "seed": int(seed), "rep": rep, "success": success, "steps": steps,
                    "closes": closes, "min_j4_low": round(m4, 4)})
    json.dump(out, open(args.result, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--policy", default="policy:ModelPolicy")
    ap.add_argument("--seed-file", required=True)
    ap.add_argument("--tasks", default=None, help="subset of tasks in the seed file")
    ap.add_argument("--n-per-task", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--stable-steps", type=int, default=5)
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--procs-per-gpu", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--jobs", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--result", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)

    sf = json.load(open(args.seed_file))
    tids = [int(t) for t in (args.tasks.split(",") if args.tasks else sf.keys())]
    jobs = []
    for tid in tids:
        for e in sf[str(tid)][:args.n_per_task]:
            for r in range(args.repeats):
                jobs.append((tid, int(e["seed"]), r))
    os.makedirs(args.out, exist_ok=True)
    gpus = args.gpus.split(",")
    n = len(gpus) * args.procs_per_gpu
    shards = [jobs[i::n] for i in range(n)]
    procs = []
    t0 = time.time()
    for i, sh in enumerate(shards):
        if not sh:
            continue
        jp = os.path.join(args.out, f".jobs{i}.json")
        rp = os.path.join(args.out, f".res{i}.json")
        json.dump(sh, open(jp, "w"))
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)], MUJOCO_GL="egl")
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--ckpt-dir", args.ckpt_dir,
               "--policy", args.policy, "--seed-file", args.seed_file, "--out", args.out, "--jobs", jp,
               "--result", rp, "--max-steps", str(args.max_steps), "--stable-steps", str(args.stable_steps)]
        log = open(os.path.join(args.out, f".log{i}"), "w")
        procs.append((rp, subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)))
    res = []
    for rp, p in procs:
        if p.wait() != 0:
            raise SystemExit(f"worker failed, see {args.out}/.log*")
        res += json.load(open(rp))
    res.sort(key=lambda r: (r["task"], r["seed"], r["rep"]))
    json.dump({"ckpt": args.ckpt_dir, "seed_file": args.seed_file, "episodes": res,
               "sec": time.time() - t0}, open(os.path.join(args.out, "results.json"), "w"), indent=1)
    tot = ok = 0
    for tid in tids:
        rs = [r for r in res if r["task"] == tid]
        s = sum(r["success"] for r in rs)
        tot += len(rs)
        ok += s
        att = sum(r["closes"] for r in rs) / max(1, len(rs))
        st = [r["steps"] for r in rs if r["success"]]
        print(f"task{tid}: {s}/{len(rs)} ({100 * s / max(1, len(rs)):.1f}%)  mean grasp attempts {att:.2f}  "
              f"mean steps(ok) {sum(st) / max(1, len(st)):.0f}  fails {[r['seed'] for r in rs if not r['success']]}")
    print(f"TOTAL {ok}/{tot} ({100 * ok / max(1, tot):.2f}%)  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
