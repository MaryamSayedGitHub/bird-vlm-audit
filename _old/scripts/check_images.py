import os, hashlib
import numpy as np
import pandas as pd
from PIL import Image

IMG_DIR = "data/images"
m = pd.read_csv("data/metadata.csv")

# 1) Paths: file name without extension = image_id
files = {os.path.splitext(f)[0]: os.path.join(IMG_DIR, f) for f in os.listdir(IMG_DIR)}
missing = m[~m.image_id.isin(files)]
extra = set(files) - set(m.image_id)
print("rows in metadata:", len(m), "| files in folder:", len(files))
print("missing images:", len(missing), "| extra files:", len(extra))

# 2) Corrupt files + md5 hash + dHash
rows, bad = [], []
for i, r in enumerate(m.itertuples()):
    p = files.get(r.image_id)
    if p is None:
        continue
    try:
        with open(p, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        Image.open(p).verify()           # checks the file is not corrupt
        im = Image.open(p)               # must reopen after verify()
        w, h = im.size
        g = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
        bits = (g[:, 1:] > g[:, :-1]).flatten()   # 64 bits
        dh = int(np.packbits(bits).view(np.uint64)[0])
        rows.append((r.image_id, r.observation_id, r.species, r.split,
                     md5, format(dh, "016x"), w, h))
    except Exception as e:
        bad.append((r.image_id, str(e)[:80]))
    if i % 2000 == 0:
        print("processed", i)

d = pd.DataFrame(rows, columns=["image_id", "observation_id", "species", "split",
                                "md5", "dh", "w", "h"])
print("\ncorrupt/unreadable:", len(bad), bad[:5])
print("smallest side stats:\n", d[["w", "h"]].min(axis=1).describe())

# 3) Exact duplicates (same bytes)
g = d.groupby("md5").agg(n=("image_id", "size"),
                         splits=("split", lambda s: set(s)),
                         ids=("image_id", list))
dup = g[g.n > 1]
cross = dup[dup.splits.apply(lambda s: len(s) > 1)]
print("\nexact-duplicate groups:", len(dup), "| crossing train/val:", len(cross))
print(cross.head(10)[["n", "ids"]])

# 4) Near duplicates: every val image against every train image
tr = d[d.split == "train"].reset_index(drop=True)
va = d[d.split == "val"].reset_index(drop=True)
T = np.array([int(x, 16) for x in tr.dh], dtype=np.uint64)
V = np.array([int(x, 16) for x in va.dh], dtype=np.uint64)

hits = []
for j, v in enumerate(V):
    x = np.bitwise_xor(T, v)
    dist = np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(axis=1)  # Hamming distance
    for k in np.where(dist <= 4)[0]:
        hits.append((va.image_id[j], tr.image_id[k], int(dist[k]),
                     va.observation_id[j] == tr.observation_id[k],
                     va.species[j] == tr.species[k]))

h = pd.DataFrame(hits, columns=["val_id", "train_id", "hamming", "same_obs", "same_species"])
print("\nval images with a near-duplicate in train:", h.val_id.nunique(), "of", len(va))
print(h.head(15))
h.to_csv("near_dups.csv", index=False)