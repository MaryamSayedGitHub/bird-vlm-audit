import json, pathlib, re
import pandas as pd

tax = pd.read_csv("taxonomy.csv")
official = set(tax.scientific_name)
va = pd.read_csv("data/metadata.csv").query("split == 'val'").set_index("image_id")

# name -> official scientific name (scientific, common, synonyms)
syn = {}
for t in tax.itertuples():
    names = [t.scientific_name, t.common_name] + (str(t.synonyms).split(";") if pd.notna(t.synonyms) else [])
    for n in names:
        syn[n.strip().lower()] = t.scientific_name


def load(path):
    rows = [json.loads(l) for l in pathlib.Path(path).read_text().splitlines()]
    return pd.DataFrame(rows).set_index("image_id").reindex(va.index)


for name in ["clip", "specialist", "base_vlm", "teammate_vlm"]:
    s = load(f"components/val_{name}.jsonl").species.fillna("")
    bad = s[(s != "") & ~s.isin(official)]
    fixed = s.map(lambda x: syn.get(x.lower(), x) if x else "")
    print(f"{name}: {len(bad)} answers are not an official name | accuracy {(s == va.species).mean():.4f} -> {(fixed == va.species).mean():.4f} after synonym mapping")
    if len(bad):
        print(bad.value_counts().head(4).to_string())

b = load("components/val_base_vlm.jsonl")
raw_sp = b.raw.map(lambda t: (re.search(r'"species"\s*:\s*"([^"]*)"', str(t)) or [None, ""])[1].split(" (")[0].strip())
print("\nbase VLM with abstention removed (species read from raw): answered",
      round((raw_sp != "").mean(), 4), "| accuracy over all", round((raw_sp == va.species).mean(), 4))