"""Repeat one official-evaluation scene (seed, task, episode k) N times with a checkpoint (GPU nondeterminism
makes borderline scenes flip). Scene reproduction = tools/sim_web.run_scene (reset k+1 times on default_rng(seed)).
Usage: MUJOCO_GL=egl python tools/repeat_scene.py --ckpt-dir checkpoint/s8_mix9_seed1 --seed 4242 --task 0 --ep 20 --n 10
"""
import argparse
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
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    import mujoco
    import env
    import policy as policy_lib
    import sim_web as W
    pol = policy_lib.load_policy("policy:ModelPolicy", ckpt_dir=args.ckpt_dir)
    res = []
    for _ in range(args.n):
        m = env.build_model_for_task(args.task)
        t = env.MultiTask(m, args.task)
        t.renderer = mujoco.Renderer(m, height=env.IMG_H, width=env.IMG_W)
        ok, steps, _ = W.run_scene(t, pol, W.Job(args.task, args.seed, args.ep, 500, 5), lambda x: None,
                                   sink=lambda f: None)
        t.renderer.close()
        res.append((ok, steps))
    n_ok = sum(o for o, _ in res)
    print(f"{args.ckpt_dir} seed {args.seed} task {args.task} ep {args.ep}: {n_ok}/{args.n} ok, "
          f"steps {[s for _, s in res]}", flush=True)


if __name__ == "__main__":
    main()
