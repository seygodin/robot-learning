"""Rebuild the training roots piper_data_mix9 / piper_data_mix10 from the Hugging Face dataset download.

train.py reads one --data root (<root>/taskXX/episode_*.npz). Our mixes are symlink roots whose episodes come
from several generated sources plus the course-released piper_data. The dataset repo
(Seungeon2/piper-multitask-demos-team06) ships the generated episodes under data/<source>/taskXX/ and one index
per mix (mixes/<mix>_index.csv: mix_episode, source, source_episode, included_in_this_repo). Episodes whose
source is `piper_data` are the course-released demos and are NOT redistributed. Pass your own copy with
--released.

Usage:
  huggingface-cli download Seungeon2/piper-multitask-demos-team06 --repo-type dataset --local-dir hf_data
  python tools/rebuild_mix.py --hf-root hf_data --released piper_data --mix mix10   # -> piper_data_mix10/
  python tools/rebuild_mix.py --hf-root hf_data --released piper_data --mix mix9    # -> piper_data_mix9/
  python tools/rebuild_mix.py --hf-root hf_data --link-sources    # also piper_data_aug -> hf_data/data/piper_data_aug ...
"""
import argparse
import csv
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-root", required=True, help="local folder of the downloaded dataset repo")
    ap.add_argument("--released", default="piper_data", help="course-released piper_data folder")
    ap.add_argument("--mix", action="append", default=[], help="mix9 and/or mix10 (repeatable)")
    ap.add_argument("--out-prefix", default="piper_data_", help="output root = <prefix><mix>")
    ap.add_argument("--link-sources", action="store_true",
                    help="create ./<source> -> <hf-root>/data/<source> symlinks (the names the tools/ scripts use)")
    args = ap.parse_args()
    hf = os.path.abspath(args.hf_root)
    released = os.path.abspath(args.released)

    if args.link_sources:
        for src in sorted(os.listdir(os.path.join(hf, "data"))):
            if not os.path.lexists(src):
                os.symlink(os.path.join(hf, "data", src), src)
                print(f"{src} -> {os.path.join(hf, 'data', src)}")

    for mix in args.mix:
        index = os.path.join(hf, "mixes", f"{mix}_index.csv")
        out = args.out_prefix + mix
        n, missing = 0, []
        with open(index) as fh:
            for row in csv.DictReader(fh):
                if row["source"] == "piper_data":
                    target = os.path.join(released, row["source_episode"])
                else:
                    target = os.path.join(hf, "data", row["source"], row["source_episode"])
                if not os.path.exists(target):
                    missing.append(target)
                    continue
                dst = os.path.join(out, row["mix_episode"])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(target, dst)
                n += 1
        print(f"{out}: {n} episodes linked, {len(missing)} missing")
        for m in missing[:10]:
            print("  missing:", m)
        if missing:
            raise SystemExit("some episodes are missing (download incomplete or wrong --released path)")


if __name__ == "__main__":
    main()
