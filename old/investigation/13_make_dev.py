"""Build the DEV set for choosing prompts and hyperparameters (CPU only, no GPU).

  .venv\\Scripts\\python.exe investigation\\13_make_dev.py

Rules:
  - dev comes from the TRAIN part of data/split_v2.csv only, never from val_v2.
  - dev holds whole observers: every dev image comes from an observer that no other chosen image uses, so
    dev is observer-disjoint from the images used in the short training runs (which are drawn from train minus dev).
  - 20 images per species (25 species = 500 images), one image per observer where possible, seed 0.
  - val_v2 is not read for any choice here (only checked that no dev observer is in val_v2).

Writes investigation/results/13_dev_ids.txt (one image_id per line) and 13_dev_selection.txt.
"""
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "investigation" / "results"
PER_SPECIES = 20
SEED = 0


def main():
    s = pd.read_csv(ROOT / "data" / "split_v2.csv")
    train = s[s.split_v2 == "train"]
    val = s[s.split_v2 == "val"]
    rng = np.random.default_rng(SEED)
    picked = []
    for sp, grp in train.groupby("species"):
        obs = grp.observer_id.unique()
        rng.shuffle(obs)
        chosen_obs = obs[:PER_SPECIES]
        for o in chosen_obs:
            imgs = grp[grp.observer_id == o].image_id.to_numpy()
            picked.append(str(rng.choice(imgs)))
        if len(chosen_obs) < PER_SPECIES:
            print(f"warning: {sp} has only {len(chosen_obs)} observers in train")
    dev = s[s.image_id.isin(picked)]
    shared_val = set(dev.observer_id) & set(val.observer_id)
    (RESULTS / "13_dev_ids.txt").write_text("\n".join(picked) + "\n", encoding="utf-8")
    lines = [
        f"DEV set: {len(picked)} images, {dev.species.nunique()} species, {dev.observer_id.nunique()} observers",
        f"dev observers also in val_v2: {len(shared_val)} (must be 0)",
        f"dev species counts: min {dev.species.value_counts().min()}, max {dev.species.value_counts().max()}",
        "per-species count = number of images, one per observer where possible",
    ]
    (RESULTS / "13_dev_selection.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if shared_val:
        raise SystemExit("dev and val_v2 share observers: stop")


if __name__ == "__main__":
    main()
