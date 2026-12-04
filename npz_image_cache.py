"""
Caches the (large) front/wrist images of piper_data/taskXX/episode_*.npz as
uncompressed .npy files, so that train.py's ChunkDataset can read them from disk
on demand via mmap instead of loading everything into RAM.

Cache location: <data_dir>_cache/taskXX/episode_XXXX_front.npy (and _wrist.npy),
mirroring the same relative structure as data_dir.
"""
import os
import uuid

import numpy as np


def get_cache_dir(data_dir):
    data_dir = os.path.abspath(data_dir)
    parent = os.path.dirname(data_dir)
    name = os.path.basename(data_dir)
    return os.path.join(parent, name + "_cache")


def ensure_episode_image_cache(npz_path, data_dir, cache_dir=None):
    """Cache the front/wrist of npz_path (<data_dir>/taskXX/episode_XXXX.npz) as
    uncompressed .npy files and return their paths. If already cached, nothing is rebuilt."""
    if cache_dir is None:
        cache_dir = get_cache_dir(data_dir)

    rel_noext = os.path.splitext(os.path.relpath(npz_path, data_dir))[0]
    front_path = os.path.join(cache_dir, rel_noext + "_front.npy")
    wrist_path = os.path.join(cache_dir, rel_noext + "_wrist.npy")

    cache_ok = (os.path.exists(front_path) and os.path.exists(wrist_path)
                and _is_fresh(front_path, npz_path) and _is_fresh(wrist_path, npz_path))
    if not cache_ok:
        os.makedirs(os.path.dirname(front_path), exist_ok=True)
        with np.load(npz_path) as d:
            front, wrist = d["front"], d["wrist"]

        unique = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        tmp_front = f"{front_path}.{unique}.tmp"
        tmp_wrist = f"{wrist_path}.{unique}.tmp"

        with open(tmp_front, "wb") as f:
            np.save(f, front)
        with open(tmp_wrist, "wb") as f:
            np.save(f, wrist)
        os.replace(tmp_front, front_path)
        os.replace(tmp_wrist, wrist_path)

    return front_path, wrist_path


def _is_fresh(cache_path, npz_path):

    return os.path.getmtime(cache_path) >= os.path.getmtime(npz_path)