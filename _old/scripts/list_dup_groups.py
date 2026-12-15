import os, hashlib
import pandas as pd

IMG_DIR = "data/images"
m = pd.read_csv("data/metadata.csv")
files = {os.path.splitext(f)[0]: os.path.join(IMG_DIR, f) for f in os.listdir(IMG_DIR)}

def md5_of(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

m["md5"] = [md5_of(files[i]) for i in m.image_id]
dups = m[m.md5.duplicated(keep=False)].sort_values(["md5", "image_id"])

print("images in duplicate groups:", len(dups), "| groups:", dups.md5.nunique())
print(dups[["image_id", "observation_id", "observer_id", "split", "species", "md5"]].to_string())

summary = dups.groupby("md5").agg(n=("image_id", "size"),
                                  splits=("split", lambda s: sorted(set(s))),
                                  species=("species", lambda s: sorted(set(s))),
                                  observers=("observer_id", lambda s: sorted(set(s))))
print("\nPer group:")
print(summary.to_string())

dups.to_csv("md5_groups.csv", index=False)