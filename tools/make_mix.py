"""Build a combined training root of symlinks for train.py (which reads a single --data root).

  <out>/taskXX/episode_0000..(n_orig-1).npz -> <orig>/taskXX/episode_*.npz   (released demos first)
  <out>/taskXX/episode_<n_orig + k>.npz     -> <aug>/taskXX/episode_k.npz    (our generated demos)

so `train.py --episodes-per-task N` = original 50 + first (N-50) generated (free data-scaling ablation).
Image caches are symlinked from the existing <orig>_cache / <aug>_cache when present, so nothing is
re-cached (train.py's freshness check follows symlinks). Extra --aug roots are appended in order; an aug
root may lack some tasks (e.g. piper_data_hard has no task 7/9). --exclude drops listed source episodes.

Usage: python tools/make_mix.py --out piper_data_mix --orig piper_data --aug piper_data_aug [--aug-per-task 200]
"""
import argparse
import glob
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EP_RE = re.compile(r"episode_\d+\.npz")


def episodes(root, tid):
    """Sorted complete episode files (ignores temp files and anything not named episode_<n>.npz)."""
    fs = glob.glob(os.path.join(root, f"task{tid:02d}", "episode_*.npz"))
    return sorted(f for f in fs if EP_RE.fullmatch(os.path.basename(f)))


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def _cache_one(a):
    import npz_image_cache as nic
    f, root = a
    nic.ensure_episode_image_cache(f, root)


def build_caches(plan, workers):
    """cache only the episodes that go into the mix (excluded ones would just fill the disk)"""
    import multiprocessing as mp
    jobs = [(f, r) for t in plan for r, f in plan[t]]
    with mp.Pool(workers) as p:
        for i, _ in enumerate(p.imap_unordered(_cache_one, jobs, chunksize=4)):
            if (i + 1) % 200 == 0:
                print(f"cache {i+1}/{len(jobs)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--orig", default="piper_data")
    ap.add_argument("--aug", nargs="+", default=["piper_data_aug"])
    ap.add_argument("--aug-per-task", type=int, default=None, help="cap per aug root and task")
    ap.add_argument("--orig-per-task", type=int, default=None)
    ap.add_argument("--build-cache", type=int, default=0, help="N workers: first build <root>_cache for every root")
    ap.add_argument("--exclude", default=None, help="text file with source episode paths to leave out")
    args = ap.parse_args()
    excl = set()
    if args.exclude:
        excl = {os.path.realpath(l.strip()) for l in open(args.exclude) if l.strip()}
    roots = [(args.orig, args.orig_per_task)] + [(a, args.aug_per_task) for a in args.aug]
    # validate everything BEFORE wiping anything: --orig must have every task, aug roots may skip tasks
    plan = {}
    n_matched = 0
    for tid in range(10):
        srcs = []
        for root, cap in roots:
            all_f = episodes(root, tid)
            files = [f for f in all_f if os.path.realpath(f) not in excl]
            n_matched += len(all_f) - len(files)
            if not files:
                if root == args.orig:
                    raise SystemExit(f"no episodes in {root}/task{tid:02d}")
                continue
            srcs += [(root, f) for f in (files[:cap] if cap else files)]
        plan[tid] = srcs
    if excl:
        print(f"--exclude: {n_matched} of {len(excl)} listed episodes matched and left out")
        if n_matched != len(excl):
            raise SystemExit("some --exclude entries matched nothing (wrong roots / paths?)")
    if args.build_cache:
        build_caches(plan, args.build_cache)
    out_cache = os.path.abspath(args.out.rstrip("/")) + "_cache"
    for tid in range(10):
        td = os.path.join(args.out, f"task{tid:02d}")
        tc = os.path.join(out_cache, f"task{tid:02d}")
        # Mix indices are positional, so every rebuild starts from scratch: a stale cache file left at a
        # reused index would pass train.py's mtime freshness check and pair the wrong images with actions.
        for d_ in (td, tc):
            if os.path.isdir(d_):
                shutil.rmtree(d_)
        os.makedirs(td, exist_ok=True)
        os.makedirs(tc, exist_ok=True)
        srcs = plan[tid]
        for i, (root, f) in enumerate(srcs):
            name = f"episode_{i:04d}"
            link(f, os.path.join(td, name + ".npz"))
            rc = os.path.abspath(root.rstrip("/")) + "_cache"
            base = os.path.splitext(os.path.basename(f))[0]
            for cam in ("front", "wrist"):
                c = os.path.join(rc, f"task{tid:02d}", f"{base}_{cam}.npy")
                if os.path.exists(c) and os.path.getmtime(c) >= os.path.getmtime(f):
                    link(c, os.path.join(tc, f"{name}_{cam}.npy"))
        print(f"task{tid:02d}: {len(srcs)} episodes")


if __name__ == "__main__":
    main()
