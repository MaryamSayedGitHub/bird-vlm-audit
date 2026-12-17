# Build the image list for the final training: all available train images after cleaning. CPU only.
# Removes (1) the 500 dev images, (2) exact duplicate copies, (3) the file that has two different species labels,
# (4) any train image very close to a val_v2 image (dHash <= 4), whatever its species.
# It does not read the labels of val_v2 images, only the pixels.
#
#   .venv\Scripts\python.exe v3\05_make_full_train_list.py
# Writes investigation\results\14_full_train_ids.txt and 14_full_train_selection.txt

import hashlib
import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "investigation" / "results"
MAX_HAMMING = 4


def fingerprint(image_id: str):
    """(md5 of the file, 64-bit dHash of the 9x8 grayscale image)."""
    path = ROOT / "data" / "images" / f"{image_id}.jpg"
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return hashlib.md5(path.read_bytes()).hexdigest(), np.packbits(g[:, 1:] > g[:, :-1])


def main():
    sp = pd.read_csv(ROOT / "data" / "split_v2.csv")
    dev = set((RESULTS / "13_dev_ids.txt").read_text(encoding="utf-8").split())
    train = sp[sp.split_v2 == "train"].reset_index(drop=True)
    val = sp[sp.split_v2 == "val"].reset_index(drop=True)
    with ThreadPoolExecutor(8) as ex:
        ft = list(ex.map(fingerprint, train.image_id))
        fv = list(ex.map(fingerprint, val.image_id))
    train["md5"] = [m for m, _ in ft]
    ht, hv = np.stack([h for _, h in ft]), np.stack([h for _, h in fv])
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    nearest = np.array([popcount[hv ^ h].sum(1).min() for h in ht])  # distance to the closest val_v2 image

    is_dev = train.image_id.isin(dev)
    near_val = pd.Series(nearest <= MAX_HAMMING)
    conflict = train.groupby("md5").species.transform("nunique") > 1
    # keep one copy of each file; a copy of a dev image is dropped too
    dev_md5 = set(train[is_dev].md5)
    copy = (train.duplicated("md5") | train.md5.isin(dev_md5)) & ~is_dev & ~conflict
    keep = train[~(is_dev | near_val | conflict | copy)]

    shared = set(keep.observer_id) & set(val.observer_id)
    if shared or set(keep.image_id) & (dev | set(val.image_id)):
        raise SystemExit("exclusion check FAILED: val_v2 observers or dev/val images are still in the list")
    lines = [
        f"train images in split_v2: {len(train)}",
        f"removed, dev images: {int(is_dev.sum())}",
        f"removed, close to a val_v2 image (dHash <= {MAX_HAMMING}, any species): {int((near_val & ~is_dev).sum())}",
        f"removed, same file with two species labels: {int(conflict.sum())} ({', '.join(train[conflict].image_id)})",
        f"removed, extra copies of the same file: {int(copy.sum())}",
        f"FINAL training images: {len(keep)}, species {keep.species.nunique()}, "
        f"per species min {keep.species.value_counts().min()}, max {keep.species.value_counts().max()}",
        "observers shared with val_v2: 0 (checked)",
        f"note: observers of dev images are still in this list ({int(keep.observer_id.isin(set(train[is_dev].observer_id)).sum())}"
        " images), so dev accuracy of the final adapter is a sanity check, not a clean estimate",
    ]
    (RESULTS / "14_full_train_ids.txt").write_text("\n".join(keep.image_id) + "\n", encoding="utf-8")
    (RESULTS / "14_full_train_selection.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
