"""Profile the released expert demos (piper_data/taskXX/episode_*.npz).

Reports per task: episode length T, gripper action values / switch timings, initial state,
grasp-site trajectory (FK on recorded actions and states), post-success tail, and checks
whether reset(default_rng(seed)) reproduces the first frame of each episode.

Usage:  MUJOCO_GL=egl python tools/inspect_demos.py [--data piper_data] [--json out.json]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gl_select  # noqa: F401  (must precede mujoco)
import mujoco
import numpy as np

import env


def fk_site(model, data, arm_qadr, site, q):
    data.qpos[arm_qadr] = q
    mujoco.mj_kinematics(model, data)
    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="piper_data")
    ap.add_argument("--json", default=None)
    ap.add_argument("--seed-probe", type=int, nargs="*", default=[0, 1, 42])
    args = ap.parse_args()

    report = {}
    for tid in range(10):
        files = sorted(glob.glob(os.path.join(args.data, f"task{tid:02d}", "episode_*.npz")))
        model = env.build_model_for_task(tid)
        task = env.MultiTask(model, tid)
        scratch = mujoco.MjData(model)
        Ts, grip_vals, switches, s0, tails, heights_min, heights_max = [], set(), [], [], [], [], []
        lag, instr_ok, act_minmax = [], True, []
        site_z_at_close, site_z_at_open, carry_z = [], [], []
        for f in files:
            d = np.load(f)
            st, ac = d["state"], d["action"]
            T = len(st)
            Ts.append(T)
            instr_ok &= str(d["instruction"]) == env.TASKS[tid]
            g = ac[:, 6]
            grip_vals.update(np.unique(np.round(g, 3)).tolist())
            sw = np.nonzero(np.abs(np.diff(g)) > 1e-3)[0] + 1
            switches.append(sw.tolist())
            s0.append(st[0].tolist())
            # last change in the action (any dim) -> length of static tail
            dif = np.abs(np.diff(ac, axis=0)).max(axis=1)
            moving = np.nonzero(dif > 1e-5)[0]
            tails.append(int(T - 1 - moving[-1]) if len(moving) else T)
            zs = np.array([fk_site(model, scratch, task.arm_qadr, task.site, q)[0][2] for q in ac[:, :6]])
            heights_min.append(float(zs.min()))
            heights_max.append(float(zs.max()))
            closes = [i for i in sw if g[i] < g[i - 1]]
            opens = [i for i in sw if g[i] > g[i - 1]]
            site_z_at_close += [float(zs[i]) for i in closes]
            site_z_at_open += [float(zs[i]) for i in opens]
            if closes and opens:
                carry_z.append(float(zs[closes[0]:opens[0]].max()))
            # state[t+1] vs action[t] tracking error (arm joints)
            lag.append(float(np.abs(st[1:, :6] - ac[:-1, :6]).mean()))
            act_minmax.append(np.stack([ac.min(0), ac.max(0)]))
        amm = np.stack(act_minmax)
        rep = {
            "n": len(files),
            "instruction_matches": bool(instr_ok),
            "T": {"min": int(min(Ts)), "mean": float(np.mean(Ts)), "max": int(max(Ts))},
            "grip_action_values_sample": sorted(grip_vals)[:12],
            "n_grip_values": len(grip_vals),
            "switch_example": switches[:3],
            "n_switches_hist": np.bincount([len(s) for s in switches]).tolist(),
            "state0_mean": np.mean(s0, 0).round(4).tolist(),
            "state0_std": np.std(s0, 0).round(4).tolist(),
            "static_tail": {"min": int(min(tails)), "mean": float(np.mean(tails)), "max": int(max(tails))},
            "site_z_minmax_mean": [float(np.mean(heights_min)), float(np.mean(heights_max))],
            "site_z_at_close_mean": float(np.mean(site_z_at_close)) if site_z_at_close else None,
            "site_z_at_open_mean": float(np.mean(site_z_at_open)) if site_z_at_open else None,
            "carry_z_mean": float(np.mean(carry_z)) if carry_z else None,
            "track_err_rad": float(np.mean(lag)),
            "action_min": amm[:, 0].min(0).round(3).tolist(),
            "action_max": amm[:, 1].max(0).round(3).tolist(),
        }
        # Seed probe: does reset(default_rng(seed)) reproduce episode 0..2 first frames?
        renderer = mujoco.Renderer(model, env.IMG_H, env.IMG_W)
        probe = {}
        for seed in args.seed_probe:
            rng = np.random.default_rng(seed)
            errs = []
            for k in range(3):
                task.reset(rng)
                renderer.update_scene(task.d, camera="front_cam")
                img = renderer.render().astype(np.float32)
                ref = np.load(files[k])["front"][0].astype(np.float32)
                errs.append(round(float(np.abs(img - ref).mean()), 2))
            probe[seed] = errs
        renderer.close()
        rep["seed_probe_front_L1"] = probe
        report[tid] = rep
        print(f"task{tid}: {json.dumps(rep)}", flush=True)

    tot = sum(r["n"] * r["T"]["mean"] for r in report.values())
    print(f"total frames ~ {tot:.0f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
