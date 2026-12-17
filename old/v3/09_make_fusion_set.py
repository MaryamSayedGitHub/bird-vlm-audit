# Build the list of images used to tune the fusion (CPU only, seconds).
# Conditions: has CLIP and specialist answers, not in val_v2, not used to train v2,
# not close to a val_v2 image, not a duplicate and no label conflict (same cleaning as 05).
#
#   .venv\Scripts\python.exe v3\09_make_fusion_set.py
# Writes investigation\results\14_fusion_ids.txt

import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT)]
from evalkit import RESULTS, Val  # noqa: E402


def main():
    sp = pd.read_csv(ROOT / "data" / "split_v2.csv")
    train = sp[sp.split_v2 == "train"]
    # exactly the same selection as train.py (same counts, same seed)
    args = json.loads((ROOT / "weights" / "adapter_v2" / "train_args.json").read_text())
    counts = args["per_class_counts"]
    seen = pd.concat([g.sample(min(len(g), counts[n]), random_state=args["seed"]) for n, g in train.groupby("species")])
    if len(seen) != args["n_train_images"]:
        raise SystemExit(f"cannot rebuild the v2 training list: {len(seen)} images, expected {args['n_train_images']}")

    v = Val()
    clean = set((RESULTS / "14_full_train_ids.txt").read_text().split()) | set((RESULTS / "13_dev_ids.txt").read_text().split())
    both = set(v.clip) & set(v.spec)
    ids = sorted((both & set(train.image_id) & clean) - set(seen.image_id) - set(v.ids))

    sp = sp.set_index("image_id")
    mine, val = sp.loc[ids], sp.loc[v.ids]
    shared = mine.observer_id.isin(val.observer_id).sum()
    if shared:
        raise SystemExit(f"{shared} images share an observer with val_v2")
    (RESULTS / "14_fusion_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(f"fusion set: {len(ids)} images, {mine.species.nunique()} species, {mine.observer_id.nunique()} observers")
    print(f"gulls: {mine.species.str.startswith('Larus').sum()}")
    print(f"images with an observer that v2 saw in training: {mine.observer_id.isin(seen.observer_id).sum()}")
    print(f"images with an observation that v2 saw in training: {mine.observation_id.isin(seen.observation_id).sum()}")
    print("observers shared with val_v2: 0 (checked)")


if __name__ == "__main__":
    main()
