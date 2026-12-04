"""
Evaluation conditions (the defaults are themselves the standard evaluation conditions):
  --episodes 50    number of attempts per task
  --seed           if omitted, a fresh random value is drawn on every run (avoid using seed=0)
  --max-steps 500  generous, since task 4 (moving 2 objects) is the longest (up to ~374 steps)

**Do not use a fixed seed (especially 0)**

Usage:
  python evaluate_multitask.py --ckpt-dir checkpoint/act
  python evaluate_multitask.py --ckpt-dir checkpoint/act --seed 20
  python evaluate_multitask.py --ckpt-dir checkpoint/act --n-videos 3
"""
import argparse
import math
import os
import random

import gl_select
import mujoco
import numpy as np
from tqdm import tqdm

import env
import policy as policy_lib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_STEPS = 500
# 5 steps = 0.25 s (at 20Hz). Adjust with --stable-steps if needed.
REQUIRED_STABLE_STEPS = 5


def wilson_ci(n_success, n_total, z=1.96):
    """95% Wilson score interval (more stable than the normal approximation when n is small or p is near 0/1)."""
    if n_total == 0:
        return 0.0, 0.0
    p = n_success / n_total
    denom = 1 + z**2 / n_total
    center = (p + z**2 / (2 * n_total)) / denom
    half = (z * math.sqrt(p * (1 - p) / n_total + z**2 / (4 * n_total**2))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def build_obs(task, instruction):
    task.renderer.update_scene(task.d, camera="front_cam")
    front = task.renderer.render().copy()
    task.renderer.update_scene(task.d, camera="wrist_cam")
    wrist = task.renderer.render().copy()
    return {"front": front, "wrist": wrist, "state": task.state(), "instruction": instruction}


def run_episode(task, policy, rng, max_steps, instruction, record=False,
                 required_stable_steps=REQUIRED_STABLE_STEPS):
    task.reset(rng)
    src_dest_list = task.source_dest_list()
    policy.reset()
    frames = [] if record else None

    success = False
    stable_steps = 0
    for _ in range(max_steps):
        obs = build_obs(task, instruction)
        raw_action = policy.act(obs)
        action = np.asarray(raw_action, dtype=np.float32)
        if action.shape != (7,):
            raise ValueError(f"policy.act() must return (7,) but returned {action.shape}")
        if not np.isfinite(action).all():
            raise ValueError(f"policy.act() returned NaN/Inf: {action}")

        arm_cmd = np.clip(action[:6], task.arm_range[:, 0], task.arm_range[:, 1])
        grip_cmd = float(np.clip(action[6], 0.0, 1.0))
        task.step(arm_cmd, grip_cmd)

        if record:
            frames.append(np.concatenate([obs["front"], obs["wrist"]], axis=1))

        if env.task_success(task, src_dest_list):
            stable_steps += 1
        else:
            stable_steps = 0
        if stable_steps >= required_stable_steps:
            success = True
            break

    return success, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="policy:ModelPolicy", help='"module:ClassName"')
    ap.add_argument("--ckpt-dir", required=True,
                     help="checkpoint directory saved by train.py --out (a single one that evaluates all 10 tasks). ")
    ap.add_argument("--episodes", type=int, default=50, help="number of attempts per task")
    ap.add_argument("--seed", type=int, default=None,
                     help="use a seed other than 0")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--n-videos", type=int, default=0, help="number of demo videos to save per task (0 = don't save)")
    ap.add_argument("--stable-steps", type=int, default=REQUIRED_STABLE_STEPS,
                     help="number of consecutive steps the success criteria must hold for the episode to count as a success")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "eval_videos"))
    args = ap.parse_args()

    if args.episodes < 1:
        raise SystemExit(f"--episodes must be at least 1: {args.episodes}")
    if args.max_steps < 1:
        raise SystemExit(f"--max-steps must be at least 1: {args.max_steps}")
    if args.stable_steps < 1:
        raise SystemExit(f"--stable-steps must be at least 1: {args.stable_steps}")
    if args.stable_steps > args.max_steps:
        raise SystemExit(
            f"--stable-steps ({args.stable_steps}) is greater than --max-steps ({args.max_steps}), "
            "so no episode could ever succeed")
    if args.n_videos < 0:
        raise SystemExit(f"--n-videos must be 0 or more: {args.n_videos}")

    if args.seed is None:
        args.seed = random.SystemRandom().randint(0, 2**31 - 1)
        print(f"--seed not given -> value drawn for this run: {args.seed} "
              f"(to reproduce, pass it as-is next time with --seed {args.seed})")

    if args.n_videos > 0:
        import imageio.v2 as imageio
        os.makedirs(args.out, exist_ok=True)

    # One checkpoint -> one policy instance, reused as-is for all 10 tasks.
    pol = policy_lib.load_policy(args.policy, ckpt_dir=args.ckpt_dir)

    per_task_rate = []
    print(f"=== Multi-task evaluation: {len(env.TASKS)} tasks x {args.episodes} episodes, "
          f"seed={args.seed}, max_steps={args.max_steps} ===\n")

    for tid, instruction in enumerate(env.TASKS):
        model = env.build_model_for_task(tid)
        task = env.MultiTask(model, tid)
        task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
        rng = np.random.default_rng(args.seed)

        try:
            n_success = 0
            n_saved = 0
            pbar = tqdm(range(args.episodes), desc=f"task{tid:02d}", unit="ep")
            for ep in pbar:
                need_video = n_saved < args.n_videos
                ok, frames = run_episode(task, pol, rng, args.max_steps, instruction,
                                          record=need_video, required_stable_steps=args.stable_steps)
                n_success += ok
                pbar.set_postfix(success=f"{n_success}/{ep + 1}")
                if need_video:
                    n_saved += 1
                    tag = "success" if ok else "fail"
                    out_path = os.path.join(args.out, f"task{tid:02d}_{n_saved}_{tag}.mp4")
                    with imageio.get_writer(out_path, fps=env.CONTROL_HZ, codec="libx264",
                                             quality=8, macro_block_size=None) as w:
                        for f in frames:
                            w.append_data(f)
        finally:
            # mujoco.Renderer holds a GL context/framebuffer and is not released unless
            # close() is called explicitly - across the 10 tasks (especially when an
            # exception occurs midway) it leaks (confirmed). The finally block makes sure
            # it is closed even if an exception is raised in the middle of the try block.
            task.renderer.close()

        rate = n_success / args.episodes
        lo, hi = wilson_ci(n_success, args.episodes)
        per_task_rate.append(rate)
        print(f"[task {tid}] {instruction!r}\n"
              f"    {n_success}/{args.episodes} succeeded ({rate:.1%})  95% CI [{lo:.1%}, {hi:.1%}]")

    avg = float(np.mean(per_task_rate))
    print(f"\n=== Average success rate over the 10 tasks: {avg:.1%} ===")


if __name__ == "__main__":
    main()