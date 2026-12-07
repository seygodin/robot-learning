"""Trace one official-evaluation scene (seed, task, episode k) with a checkpoint: per-step grasp-site position,
gripper command, joint-4 margin, source-block pose; prints a compact event log and saves an mp4.
Usage: MUJOCO_GL=egl python tools/diag_scene.py --ckpt-dir checkpoint/s9_mix10_ft --seed 583201947 --task 9 --ep 45 \
           --out runs/diag/<name> [--tag s9]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--ep", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--max-steps", type=int, default=500)
    args = ap.parse_args()
    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    import env
    import evaluate_multitask as ev
    import policy as policy_lib

    os.makedirs(args.out, exist_ok=True)
    pol = policy_lib.load_policy("policy:ModelPolicy", ckpt_dir=args.ckpt_dir)
    m = env.build_model_for_task(args.task)
    task = env.MultiTask(m, args.task)
    task.renderer = mujoco.Renderer(m, height=env.IMG_H, width=env.IMG_W)
    rng = np.random.default_rng(args.seed)
    for _ in range(args.ep):
        task.reset(rng)
    task.reset(rng)
    pairs = task.source_dest_list()
    qadr = pairs[0][0]
    lo, hi = task.arm_range[:, 0], task.arm_range[:, 1]
    q0 = task.d.qpos[qadr:qadr + 7].copy()
    w, x, y, z = q0[3:7]
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    scene = {"src_xy": q0[:2].round(4).tolist(), "src_yaw_deg": round(float(yaw), 1),
             "src_dist": round(float(np.hypot(*q0[:2])), 4),
             "basket": None if task.basket_xy is None else task.basket_xy.round(4).tolist(),
             "plate": None if task.plate_xy is None else task.plate_xy.round(4).tolist(),
             "yellow": task.d.qpos[task.yellow_qadr:task.yellow_qadr + 3].round(4).tolist(),
             "red": task.d.qpos[task.cube_qadr:task.cube_qadr + 3].round(4).tolist()}
    pol.reset()
    writer = imageio.get_writer(os.path.join(args.out, f"{args.tag}.mp4"), fps=25, codec="libx264",
                                macro_block_size=1)
    trace, events = [], []
    prev_g, streak, success = 1.0, 0, False
    for t in range(args.max_steps):
        obs = ev.build_obs(task, env.TASKS[args.task])
        a = np.asarray(pol.act(obs), dtype=np.float32)
        arm = np.clip(a[:6], lo, hi)
        g = float(np.clip(a[6], 0, 1))
        site = task.d.site_xpos[task.site].copy()
        blk = task.d.qpos[qadr:qadr + 3].copy()
        m4 = float(min(arm[4] - lo[4], hi[4] - arm[4]))
        if prev_g >= 0.5 > g:
            events.append((t, "close", site.round(3).tolist(), blk.round(3).tolist(), round(m4, 3)))
        if prev_g < 0.5 <= g:
            events.append((t, "open", site.round(3).tolist(), blk.round(3).tolist(), round(m4, 3)))
        prev_g = g
        trace.append({"t": t, "site": site.round(4).tolist(), "g": round(g, 3), "m4": round(m4, 4),
                      "blk": blk.round(4).tolist(), "arm": arm.round(4).tolist(),
                      "grip_state": round(float(task.grip_state()), 3)})
        task.step(arm, g)
        writer.append_data(np.concatenate([obs["front"], obs["wrist"]], axis=1))
        streak = streak + 1 if env.task_success(task, pairs) else 0
        if streak >= 5:
            success = True
            break
    writer.close()
    fin = {"red": task.d.qpos[task.cube_qadr:task.cube_qadr + 3].round(4).tolist(),
           "yellow": task.d.qpos[task.yellow_qadr:task.yellow_qadr + 3].round(4).tolist(),
           "grip_state": round(float(task.grip_state()), 3)}
    out = {"ckpt": args.ckpt_dir, "seed": args.seed, "task": args.task, "ep": args.ep, "success": success,
           "steps": t + 1, "scene": scene, "final": fin, "events": events, "trace": trace}
    json.dump(out, open(os.path.join(args.out, f"{args.tag}.json"), "w"))
    print(f"[{args.tag}] success={success} steps={t + 1} scene={scene}")
    print(f"  final={fin}")
    for e in events:
        print("  ", e)
    # low-z pre-grasp summary: min j4 margin while open and low before first close
    fc = next((e[0] for e in events if e[1] == "close"), None)
    pre = [r for r in trace[:fc] if r["site"][2] < 0.10 and r["g"] > 0.9] if fc else []
    if pre:
        print(f"  pre-grasp low steps {len(pre)}  min j4 margin {min(r['m4'] for r in pre):.3f}  "
              f"site@close {trace[fc]['site']}  blk@close {trace[fc]['blk']}")


if __name__ == "__main__":
    main()
