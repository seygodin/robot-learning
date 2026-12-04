"""
Common training script for models registered in model.py, using the provided
piper_data/taskXX/episode_*.npz (10 tasks).

Model-specific code lives only in model.py (the BaseModel spec). This file does
data loading / normalization / the training loop / checkpoint saving, regardless
of the model.

Note on disk space: on the first run, front/wrist images are cached under
<data>_cache/ (later runs are faster; no manual preparation needed). The cache
is much larger than the raw data: caching all 10 tasks (500 episodes) needs
roughly 40GB of disk, so free up space beforehand. If the disk fills up and
caching fails midway, an incomplete cache file (.tmp) may be left behind; in
that case delete it and rerun.
"""
import argparse
import glob
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import artifacts
import npz_image_cache as nic
from model import DEFAULT_CHUNK_SIZE, MODELS, build_model, resolve_kwargs
from tasks import TASKS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class ChunkDataset(Dataset):
    """For each frame t: the observation (front[t], wrist[t], state[t], instruction string) +
    the ground-truth action sequence of chunk_size steps starting from that point. If the chunk
    runs past the end of the episode, it is padded by repeating the last action (is_pad=True)
    and those positions are excluded from the loss.

    front/wrist are opened with mmap and only the accessed frames are read. state/action are
    just 7 floats per frame, so they are all loaded into memory."""

    def __init__(self, npz_paths, chunk_size, data_dir):
        self.chunk_size = chunk_size
        states = []
        self.episode_front = []         # per-episode mmap (T,H,W,3) uint8
        self.episode_wrist = []
        self.episode_actions = []       # per-episode (T,7) actions
        self.episode_instr = []         # per-episode instruction string
        self.index = []                 # (global_frame_idx, episode_id, local_t)

        cache_dir = nic.get_cache_dir(data_dir)
        global_idx = 0
        for ep_id, p in enumerate(npz_paths):
            front_path, wrist_path = nic.ensure_episode_image_cache(p, data_dir, cache_dir)
            self.episode_front.append(np.load(front_path, mmap_mode="r"))
            self.episode_wrist.append(np.load(wrist_path, mmap_mode="r"))

            with np.load(p) as d:
                T = d["state"].shape[0]
                states.append(d["state"])
                self.episode_actions.append(d["action"].astype(np.float32))
                self.episode_instr.append(str(d["instruction"]))
            for t in range(T):
                self.index.append((global_idx + t, ep_id, t))
            global_idx += T

        self.state = np.concatenate(states, axis=0).astype(np.float32)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        g, ep_id, t = self.index[i]
        actions = self.episode_actions[ep_id]
        T = actions.shape[0]
        end = t + self.chunk_size

        chunk = np.empty((self.chunk_size, actions.shape[1]), dtype=np.float32)
        is_pad = np.zeros(self.chunk_size, dtype=bool)
        n_valid = min(end, T) - t
        chunk[:n_valid] = actions[t:t + n_valid]
        if n_valid < self.chunk_size:
            chunk[n_valid:] = actions[T - 1]  # pad with the last action
            is_pad[n_valid:] = True

        # Copy just this one frame into real memory (don't keep the whole mmap file alive)
        front = np.array(self.episode_front[ep_id][t])
        wrist = np.array(self.episode_wrist[ep_id][t])
        return front, wrist, self.state[g], chunk, is_pad, self.episode_instr[ep_id]


def make_batch(raw, mean, std, device):
    """DataLoader output -> batch dict in the model.py spec (normalization + device transfer)."""
    front, wrist, state, chunk, is_pad, instruction = raw
    return {
        "front": front.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0,
        "wrist": wrist.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0,
        "state": (state.to(device, non_blocking=True) - mean["state"]) / std["state"],
        "actions": (chunk.to(device, non_blocking=True) - mean["action"]) / std["action"],
        "is_pad": is_pad.to(device, non_blocking=True),
        "instruction": list(instruction),
    }


def masked_action_error(pred, target, is_pad):
    """L1 error between predicted and ground-truth actions, excluding padding (the fake
    positions filled in past the end of the episode). Computed the same way as the recon
    term used by ACT.compute_loss in model.py, so the two can be compared directly."""
    valid = (~is_pad).unsqueeze(-1).float()
    return (torch.abs(pred - target) * valid).sum() / valid.sum().clamp_min(1.0)


def run_epoch(model, loader, mean, std, device, optimizer=None, desc=""):

    train = optimizer is not None
    model.train(train)
    sums, n = {}, 0
    pbar = tqdm(loader, desc=desc, leave=False)
    for raw in pbar:
        batch = make_batch(raw, mean, std, device)
        with torch.set_grad_enabled(train), torch.autocast(
                device, dtype=torch.bfloat16, enabled=model.autocast_bf16 and device == "cuda"):
            loss, metrics = model.compute_loss(batch)
        if train:
            optimizer.zero_grad()
            loss.backward()
            if model.grad_clip_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), model.grad_clip_norm)
            optimizer.step()
        else:
            pred = model.predict(batch)
            metrics = {**metrics,
                       "action_mae": masked_action_error(pred, batch["actions"], batch["is_pad"]).item()}

        bs = batch["state"].shape[0]
        metrics = {"loss": loss.item(), **metrics}
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v * bs
        n += bs
        pbar.set_postfix(loss=f"{sums['loss'] / n:.4f}")
    return {k: v / n for k, v in sums.items()}


def fmt(metrics):
    return " ".join(f"{k}={v:.4f}" for k, v in metrics.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="act", choices=sorted(MODELS), help="model name registered in model.py")
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "piper_data"),
                     help="piper_data/taskXX/episode_*.npz layout (the folder name actually provided)")
    ap.add_argument("--out", default=None,
                     help="directory to save the evaluation checkpoint to (default: checkpoint/<model>).")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--episodes-per-task", type=int, default=None,
                     help="use only the first N episodes (episode_0000~) of each task (default: all)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 2))
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    def make_worker_init_fn(base_seed):
        def worker_init_fn(worker_id):
            s = base_seed + worker_id
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
        return worker_init_fn

    data_dir = args.data if os.path.isabs(args.data) else os.path.join(BASE_DIR, args.data)
    out = args.out or os.path.join("checkpoint", args.model)
    out_dir = out if os.path.isabs(out) else os.path.join(BASE_DIR, out)
    # All hyperparameters actually in effect, including __init__ defaults (so even if
    # model.py's defaults change in the future, already-saved checkpoints are unaffected).
    model_kwargs = resolve_kwargs(args.model, chunk_size=args.chunk_size)
    model_kwargs.pop("chunk_size")

    task_dirs = sorted(glob.glob(os.path.join(data_dir, "task*")))
    if not task_dirs:
        raise SystemExit(f"No taskXX folders found in {data_dir}. "
                          "Prepare the data in the piper_data/taskXX/ layout.")

    expected = {f"task{i:02d}" for i in range(len(TASKS))}
    found = {os.path.basename(td) for td in task_dirs}
    if found != expected:
        raise SystemExit(
            f"The task folders in {data_dir} do not match the official list.\n"
            f"  Expected (from tasks.TASKS, {len(TASKS)} tasks): {sorted(expected)}\n"
            f"  Actually found: {sorted(found)}\n"
            f"  Missing: {sorted(expected - found)}  /  Extra (unknown folders): {sorted(found - expected)}")

    # Split train/val separately per task, then merge (so validation covers all 10 tasks evenly).
    rng = np.random.default_rng(args.seed)
    train_files, val_files = [], []
    too_few = []
    for td in task_dirs:
        files = sorted(glob.glob(os.path.join(td, "episode_*.npz")))
        if args.episodes_per_task is not None:
            files = files[:args.episodes_per_task]
        idx = rng.permutation(len(files))
        n_val = max(1, int(len(files) * args.val_frac))
        n_train = len(files) - n_val
        if n_train < 1:
            too_few.append((os.path.basename(td), len(files)))
            continue
        val_files += [files[i] for i in idx[:n_val]]
        train_files += [files[i] for i in idx[n_val:]]
    if too_few:
        raise SystemExit(
            "The following tasks have too few episodes (train would be empty after applying "
            f"val_frac), so a proper train/val split is impossible: {too_few}")

    print(f"model={args.model} kwargs={model_kwargs} (including defaults, actual values in effect)  episodes: train={len(train_files)} "
          f"val={len(val_files)} ({len(task_dirs)} tasks)  chunk_size={args.chunk_size}")

    train_ds = ChunkDataset(train_files, args.chunk_size, data_dir)
    val_ds = ChunkDataset(val_files, args.chunk_size, data_dir)
    print(f"frames: train={len(train_ds)} val={len(val_ds)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    state_mean = train_ds.state.mean(axis=0)
    state_std = train_ds.state.std(axis=0) + 1e-6
    all_train_actions = np.concatenate(train_ds.episode_actions, axis=0)
    action_mean = all_train_actions.mean(axis=0)
    action_std = all_train_actions.std(axis=0) + 1e-6
    mean = {"state": torch.tensor(state_mean, device=device),
            "action": torch.tensor(action_mean, device=device)}
    std = {"state": torch.tensor(state_std, device=device),
           "action": torch.tensor(action_std, device=device)}

    loader_kwargs = dict(num_workers=args.num_workers, pin_memory=(device == "cuda"))
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["worker_init_fn"] = make_worker_init_fn(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    model = build_model(args.model, chunk_size=args.chunk_size, **model_kwargs).to(device)
    optimizer = model.configure_optimizer(args.lr)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M  val_metric={model.val_metric}")

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, mean, std, device, optimizer,
                        desc=f"epoch {epoch:3d}/{args.epochs} train")
        va = run_epoch(model, val_loader, mean, std, device, optimizer=None,
                        desc=f"epoch {epoch:3d}/{args.epochs} val")
        print(f"epoch {epoch:3d}/{args.epochs}  train {fmt(tr)}  |  val {fmt(va)}  "
              f"({time.time() - t0:.1f}s)")

        if va[model.val_metric] < best_val:
            best_val = va[model.val_metric]
            config = {"model_name": args.model, "chunk_size": args.chunk_size,
                      "model_kwargs": model_kwargs}
            norm_stats = {"state_mean": state_mean, "state_std": state_std,
                          "action_mean": action_mean, "action_std": action_std}
            vocab = {"word2idx": getattr(model, "word2idx", None),
                    "max_len": getattr(model, "max_len", None)}
            artifacts.save_artifacts(model, config, norm_stats, vocab, out_dir)

    print(f"best val {model.val_metric}={best_val:.4f} -> saved to {out_dir}/")


if __name__ == "__main__":
    main()