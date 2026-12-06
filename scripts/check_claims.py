import json, pathlib
import pandas as pd

meta = pd.read_csv("data/metadata.csv")
va = meta[meta.split == "val"].set_index("image_id")


def load(path):
    lines = pathlib.Path(path).read_text().splitlines()
    return pd.DataFrame([json.loads(l) for l in lines]).set_index("image_id").reindex(va.index)


rows = []
for name in ["clip", "specialist", "base_vlm", "teammate_vlm"]:
    d = load(f"components/val_{name}.jsonl")
    p = d.species.fillna("")
    com = p != ""
    rows.append({"component": name, "n": len(d),
                 "coverage": com.mean(),
                 "acc_all": (p == va.species).mean(),
                 "acc_when_committing": (p[com] == va.species[com]).mean(),
                 "err_when_committing": (p[com] != va.species[com]).mean()})
print(pd.DataFrame(rows).round(4).to_string(index=False))

for name in ["base_vlm", "teammate_vlm"]:
    t = load(f"components/val_{name}.jsonl")
    print("\n==", name, "columns:", t.columns.tolist())
    if "confidence" in t:
        print("confidence values:\n", t.confidence.round(3).value_counts().head(5))
    if "token_prob" in t:
        ok = (t.species == va.species)
        bins = pd.cut(t.token_prob, [0, 0.5, 0.9, 0.99, 1.0001], right=False)
        print("accuracy by token_prob bin (counts, accuracy):")
        print(pd.DataFrame({"n": ok.groupby(bins, observed=True).size(),
                            "acc": ok.groupby(bins, observed=True).mean().round(3)}))