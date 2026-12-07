"""Sim-to-real robustness check: run the official episode loop (evaluate_multitask.run_episode, unchanged) with
the policy wrapped so that what it SEES (camera images, joint state) and what the robot DOES (action latency,
actuator noise) are corrupted the way a real deployment would corrupt them. Physics and scenes are untouched.

Every condition uses the same scenes (same --seed, the official per-task rng sequence) and a per-episode
perturbation rng derived from (condition, task, episode), so models are compared on identical, paired episodes.

Usage:
  MUJOCO_GL=egl python tools/eval_robust.py --ckpt-dir checkpoint/s9_mix10_ft --seed 20261203 --episodes 20 \
      --conds all --gpus 2,3 --procs-per-gpu 8 --out runs/robust/s9
Writes <out>/<cond>_task<tid>.json per (condition, task) and <out>/summary.json; prints a table.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# name -> (kind, magnitude, group). Level-1 magnitudes are plausible real-world levels (20 Hz control); the
# numbered variants raise the severity to find where the policy breaks.
SPEC = {
    "nominal": ("none", 0, "-"),
    "dark": ("gain", 0.6, "camera"), "dark2": ("gain", 0.4, "camera"), "dark3": ("gain", 0.25, "camera"),
    "bright": ("gain", 1.4, "camera"), "bright2": ("gain", 1.8, "camera"), "bright3": ("gain", 2.4, "camera"),
    "low_contrast": ("contrast", 0.6, "camera"), "low_contrast2": ("contrast", 0.3, "camera"),
    "gamma": ("gamma", 1.5, "camera"), "gamma2": ("gamma", 2.2, "camera"),
    "warm_wb": ("wb", 0.15, "camera"), "warm_wb2": ("wb", 0.3, "camera"),
    "cool_wb": ("wb", -0.15, "camera"), "cool_wb2": ("wb", -0.3, "camera"),
    "flicker": ("flicker", 0.2, "camera"), "flicker2": ("flicker", 0.4, "camera"),
    "noise8": ("noise", 8, "camera"), "noise16": ("noise", 16, "camera"), "noise24": ("noise", 24, "camera"),
    "noise32": ("noise", 32, "camera"),
    "blur": ("blur", 1.5, "camera"), "blur3": ("blur", 3.0, "camera"), "blur5": ("blur", 5.0, "camera"),
    "jpeg30": ("jpeg", 30, "camera"), "jpeg15": ("jpeg", 15, "camera"), "jpeg8": ("jpeg", 8, "camera"),
    "front_shift": ("shift", 8, "calibration"), "front_shift16": ("shift", 16, "calibration"),
    "front_shift24": ("shift", 24, "calibration"),
    "front_rot": ("rot", 3, "calibration"), "front_rot6": ("rot", 6, "calibration"),
    "front_rot10": ("rot", 10, "calibration"),
    "occlusion": ("occl", 60, "camera"), "occlusion90": ("occl", 90, "camera"),
    "stale_obs": ("stale", 0.2, "timing"), "stale50": ("stale", 0.5, "timing"),
    "state_noise": ("snoise", 0.01, "proprio"), "state_noise03": ("snoise", 0.03, "proprio"),
    "state_bias": ("sbias", 0.02, "proprio"), "state_bias05": ("sbias", 0.05, "proprio"),
    "state_bias10": ("sbias", 0.10, "proprio"),
    "latency1": ("lat", 1, "timing"), "latency3": ("lat", 3, "timing"), "latency5": ("lat", 5, "timing"),
    "latency8": ("lat", 8, "timing"),
    "latency10": ("lat", 10, "timing"), "latency12": ("lat", 12, "timing"),
    # same delays, but the policy knows the nominal delay d and executes chunk entry offset+d (latency compensation)
    "latency3c": ("latc", 3, "timing"), "latency5c": ("latc", 5, "timing"), "latency8c": ("latc", 8, "timing"),
    "latency10c": ("latc", 10, "timing"), "latency12c": ("latc", 12, "timing"),
    # jittered delay: each step d_t in {d-1, d, d+1} (executed index never goes backwards); 'c' = compensated with d
    "latency5j": ("latj", 5, "timing"), "latency5jc": ("latjc", 5, "timing"),
    "latency8j": ("latj", 8, "timing"), "latency8jc": ("latjc", 8, "timing"),
    "act_noise": ("anoise", 0.01, "actuation"), "act_noise03": ("anoise", 0.03, "actuation"),
}
DESC = {
    "none": "no perturbation", "gain": "global brightness x{}", "contrast": "contrast x{} around the image mean",
    "gamma": "gamma {}", "wb": "white balance R x(1+{0}), B x(1-{0})", "flicker": "per-frame brightness x U(1-{0}, 1+{0})",
    "noise": "Gaussian sensor noise sigma {}/255", "blur": "Gaussian blur sigma {} px", "jpeg": "JPEG quality {}",
    "shift": "front image shifted {} px (random direction per episode)",
    "rot": "front image rotated +-{} deg per episode", "occl": "{0}x{0} grey patch on the front image per episode",
    "stale": "camera frames repeat the previous step with p={}", "snoise": "joint-encoder noise sigma {} rad",
    "sbias": "constant joint offset +-{} rad per joint per episode",
    "lat": "actions executed {} steps late (50 ms/step)",
    "latc": "actions executed {} steps late, policy compensates (uses chunk entry offset+d)",
    "latj": "actions executed {}+-1 steps late (jitter)",
    "latjc": "actions executed {}+-1 steps late (jitter), policy compensates with d",
    "anoise": "Gaussian noise sigma {} rad on executed arm commands",
}
CONDS = {k: (g, DESC[kind].format(v)) for k, (kind, v, g) in SPEC.items()}
BASIC = ["nominal", "dark", "bright", "low_contrast", "gamma", "warm_wb", "cool_wb", "flicker", "noise8", "noise16",
         "blur", "jpeg30", "front_shift", "front_rot", "occlusion", "stale_obs", "state_noise", "state_bias",
         "latency1", "latency3", "act_noise"]


class Perturbed:
    """Wraps a policy: corrupts obs before act(), delays / perturbs the returned action."""

    def __init__(self, inner, cond):
        import numpy as np
        self.np = np
        self.inner, self.cond = inner, cond
        self.kind, self.mag, _ = SPEC[cond]
        self.rng = np.random.default_rng(0)

    def start_episode(self, key):
        np = self.np
        self.rng = np.random.default_rng(zlib.crc32(key.encode()))
        r = self.rng
        ang = r.uniform(0, 2 * np.pi)
        m = self.mag if self.kind == "shift" else 8
        self.shift = (int(round(m * np.cos(ang))), int(round(m * np.sin(ang))))
        self.rot = float(r.choice([-1.0, 1.0]) * (self.mag if self.kind == "rot" else 3))
        sz = int(self.mag) if self.kind == "occl" else 60
        self.patch = (int(r.integers(0, 240 - sz)), int(r.integers(0, 320 - sz)), sz)
        self.bias = r.choice([-1.0, 1.0], size=6) * (self.mag if self.kind == "sbias" else 0.02)
        self.prev_imgs = None
        self.hist, self.last_idx = [], 0
        if hasattr(self.inner, "lat_shift"):
            self.inner.lat_shift = int(self.mag) if self.kind in ("latc", "latjc") else 0

    def reset(self):
        self.inner.reset()

    def _img(self, im, cam):
        np, k, v, r = self.np, self.kind, self.mag, self.rng
        import cv2
        x = im.astype(np.float32)
        if k == "gain":
            x = x * v
        elif k == "contrast":
            x = (x - x.mean()) * v + x.mean()
        elif k == "gamma":
            x = 255.0 * (x / 255.0) ** v
        elif k == "wb":
            x = x * np.array([1 + v, 1.0, 1 - v], np.float32)
        elif k == "flicker":
            x = x * r.uniform(1 - v, 1 + v)
        elif k == "noise":
            x = x + r.normal(0, v, x.shape)
        elif k == "blur":
            x = cv2.GaussianBlur(x, (0, 0), v)
        elif k == "jpeg":
            ok, buf = cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(v)])
            x = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32)
        elif k == "shift" and cam == "front":
            M = np.float32([[1, 0, self.shift[0]], [0, 1, self.shift[1]]])
            x = cv2.warpAffine(x, M, (x.shape[1], x.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        elif k == "rot" and cam == "front":
            M = cv2.getRotationMatrix2D((x.shape[1] / 2, x.shape[0] / 2), self.rot, 1.0)
            x = cv2.warpAffine(x, M, (x.shape[1], x.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        elif k == "occl" and cam == "front":
            y0, x0, sz = self.patch
            x[y0:y0 + sz, x0:x0 + sz] = 128.0
        return np.clip(np.rint(x), 0, 255).astype(np.uint8)

    def act(self, obs):
        np, k, v, r = self.np, self.kind, self.mag, self.rng
        o = dict(obs)
        if k != "none":
            if k == "stale":
                if self.prev_imgs is not None and r.random() < v:
                    o["front"], o["wrist"] = self.prev_imgs
                self.prev_imgs = (o["front"], o["wrist"])
            else:
                o["front"] = self._img(obs["front"], "front")
                o["wrist"] = self._img(obs["wrist"], "wrist")
            st = np.array(obs["state"], np.float32).copy()
            if k == "snoise":
                st[:6] += r.normal(0, v, 6).astype(np.float32)
            elif k == "sbias":
                st[:6] += self.bias.astype(np.float32)
            o["state"] = st
        a = np.asarray(self.inner.act(o), np.float32).copy()
        if k in ("lat", "latc", "latj", "latjc"):   # executed = action computed d steps ago (first one held)
            d = int(v) + (int(r.integers(-1, 2)) if k in ("latj", "latjc") else 0)
            self.hist.append(a)
            idx = max(0, len(self.hist) - 1 - d, self.last_idx)
            self.last_idx = idx
            a = self.hist[idx]
        elif k == "anoise":
            a[:6] += r.normal(0, v, 6).astype(np.float32)
        return a


def add_latency_shift(pol):
    """Give a ModelPolicy a `lat_shift` d: identical to ModelPolicy.act (same temporal ensembling, same weights),
    except that each chunk contributes entry (t - predict_t + d) instead of (t - predict_t), i.e. the policy
    outputs the action meant for the step at which it will actually be executed. d=0 is exactly ModelPolicy.act."""
    import types

    import numpy as np
    import torch
    orig_act = pol.act
    pol.lat_shift = 0

    @torch.no_grad()
    def act(self, obs):
        if self.lat_shift == 0:
            return orig_act(obs)
        d = self.lat_shift

        def img(x):
            return torch.from_numpy(x).unsqueeze(0).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        state = torch.from_numpy(obs["state"]).unsqueeze(0).to(self.device).float()
        batch = {"front": img(obs["front"]), "wrist": img(obs["wrist"]),
                 "state": (state - self.state_mean) / self.state_std, "instruction": [obs["instruction"]]}
        if self.t % self.replan_every == 0:
            with torch.autocast(self.device, dtype=torch.bfloat16,
                                enabled=self.net.autocast_bf16 and self.device == "cuda"):
                pred_n = self.net.predict(batch)
            chunk = pred_n.squeeze(0).float().cpu().numpy() * self.action_std + self.action_mean
            self.history.append((self.t, chunk))
        self.history = [(pt, c) for pt, c in self.history if pt + self.chunk_size > self.t + d]
        cands, w = [], []
        for pt, c in self.history:
            off = self.t - pt
            if 0 <= off + d < self.chunk_size:
                cands.append(c[off + d])
                w.append(np.exp(-self.ensemble_tau * off))
        w = np.array(w) / np.sum(w)
        self.t += 1
        return np.sum(np.stack(cands) * w[:, None], axis=0).astype(np.float32)

    pol.act = types.MethodType(act, pol)


def worker(args):
    import gl_select  # noqa: F401
    import mujoco
    import numpy as np

    import env
    import evaluate_multitask as ev
    import policy as policy_lib

    inner = policy_lib.load_policy(args.policy, ckpt_dir=args.ckpt_dir)
    if isinstance(inner, policy_lib.ModelPolicy):
        add_latency_shift(inner)
    jobs = json.loads(args.jobs)            # [[cond, tid], ...]
    for cond, tid in jobs:
        fp = os.path.join(args.out, f"{cond}_task{tid:02d}.json")
        if os.path.exists(fp):
            continue
        model = env.build_model_for_task(tid)
        task = env.MultiTask(model, tid)
        task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
        pol = Perturbed(inner, cond)
        rng = np.random.default_rng(args.seed)          # official convention: re-seeded per task
        eps, t0 = [], time.time()
        for ep in range(args.episodes):
            pol.start_episode(f"{cond}|{tid}|{ep}|{args.seed}")
            ok, _ = ev.run_episode(task, pol, rng, args.max_steps, env.TASKS[tid])
            eps.append(bool(ok))
        task.renderer.close()
        tmp = fp + ".tmp"
        json.dump({"cond": cond, "task": tid, "n": len(eps), "success": int(sum(eps)), "episodes": eps,
                   "sec": time.time() - t0}, open(tmp, "w"))
        os.replace(tmp, fp)
        print(f"{cond} t{tid}: {sum(eps)}/{len(eps)}", flush=True)


def summarize(args, conds, tasks):
    rows = {}
    for c in conds:
        per = {}
        for t in tasks:
            fp = os.path.join(args.out, f"{c}_task{t:02d}.json")
            if os.path.exists(fp):
                per[t] = json.load(open(fp))["success"]
        rows[c] = per
    json.dump({"ckpt": args.ckpt_dir, "seed": args.seed, "episodes": args.episodes, "conds": CONDS,
               "results": rows}, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(f"{'condition':14s} " + " ".join(f"t{t:<3d}" for t in tasks) + "  total")
    for c in conds:
        per = rows[c]
        n = args.episodes * len(per)
        tot = sum(per.values())
        print(f"{c:14s} " + " ".join(f"{per.get(t, '-'):<4}" for t in tasks) +
              f"  {tot}/{n} ({100 * tot / max(1, n):.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--policy", default="policy:ModelPolicy")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--conds", default="all")
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--procs-per-gpu", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--jobs", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.seed == 0:
        raise SystemExit("never seed 0")
    os.makedirs(args.out, exist_ok=True)
    if args.worker:
        return worker(args)
    conds = (BASIC if args.conds == "basic" else list(SPEC) if args.conds == "all" else args.conds.split(","))
    assert all(c in CONDS for c in conds), conds
    tasks = [int(t) for t in args.tasks.split(",")]
    # task 4 episodes are ~2x longer: weight it double when balancing
    jobs = sorted([(c, t) for c in conds for t in tasks], key=lambda j: -(2 if j[1] == 4 else 1))
    gpus = args.gpus.split(",")
    n = len(gpus) * args.procs_per_gpu
    buckets, load = [[] for _ in range(n)], [0] * n
    for j in jobs:
        i = load.index(min(load))
        buckets[i].append(j)
        load[i] += 2 if j[1] == 4 else 1
    procs, t0 = [], time.time()
    for i, b in enumerate(buckets):
        if not b:
            continue
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)], MUJOCO_GL="egl")
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--ckpt-dir", args.ckpt_dir, "--policy",
               args.policy, "--seed", str(args.seed), "--episodes", str(args.episodes), "--max-steps",
               str(args.max_steps), "--out", args.out, "--jobs", json.dumps(b)]
        log = open(os.path.join(args.out, f"worker{i:02d}.log"), "w")
        procs.append(subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT))
    bad = [p.args[-1] for p in procs if p.wait() != 0]
    print(f"wall {(time.time() - t0) / 60:.1f} min, failed workers: {len(bad)}")
    summarize(args, conds, tasks)


if __name__ == "__main__":
    main()
