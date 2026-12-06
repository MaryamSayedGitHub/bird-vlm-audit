"""Current fusion rule and its evaluation.

Rule, per image:
  1. if at least 2 components give the same species, output it;
  2. otherwise, if the VLM gives a species, output the VLM's;
  3. otherwise the specialist's, otherwise CLIP's;
  4. otherwise "not sure" (empty string).

  python fusion/fuse.py --vlm components/val_base_vlm.jsonl --out base_fused.jsonl
  python fusion/fuse.py --vlm components/val_teammate_vlm.jsonl --out tm_fused.jsonl --compare base_fused.jsonl
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]


def read(path) -> dict:
    return {d["image_id"]: d["species"] for d in map(json.loads, pathlib.Path(path).read_text().splitlines())}


def read_vlm(path, thr):
    out = {}
    for d in map(json.loads, pathlib.Path(path).read_text(encoding="utf-8").splitlines()):
        p = d.get("token_prob")
        out[d["image_id"]] = d["species"] if (p is None or p >= thr) else ""
    return out


def fuse(clip: dict, spec: dict, vlm: dict) -> dict:
    out = {}
    for i in vlm:
        votes = [s for s in (clip.get(i, ""), spec.get(i, ""), vlm[i]) if s]
        agreed = [s for s in set(votes) if votes.count(s) >= 2]
        out[i] = agreed[0] if agreed else vlm[i] or spec.get(i, "") or clip.get(i, "")
    return out


def evaluate(pred: dict, labels: dict) -> dict:
    ids = [i for i in pred if i in labels]
    p = np.array([pred[i] for i in ids])
    y = np.array([labels[i] for i in ids])
    committed = p != ""
    return {"n": len(ids), "accuracy": round(float((p == y).mean()), 4),
            "coverage": round(float(committed.mean()), 4),
            "error_rate_when_committing": round(float((p[committed] != y[committed]).mean()), 4) if committed.any() else None}


def paired_bootstrap(a: dict, b: dict, labels: dict, n=2000, seed=0) -> dict:
    ids = [i for i in a if i in b and i in labels]
    da = np.array([a[i] == labels[i] for i in ids], float)
    db = np.array([b[i] == labels[i] for i in ids], float)
    rng = np.random.default_rng(seed)
    diffs = [(da[s] - db[s]).mean() for s in (rng.integers(0, len(ids), len(ids)) for _ in range(n))]
    return {"accuracy_diff": round(float(da.mean() - db.mean()), 4),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", default=str(ROOT / "components"))
    ap.add_argument("--prefix", default="val")
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=str(ROOT / "data" / "metadata.csv"))
    ap.add_argument("--min-prob", type=float, default=0.6, help="VLM abstains below this token probability")
    ap.add_argument("--compare", help="another fused output to compare against (paired bootstrap)")
    args = ap.parse_args()

    comp = pathlib.Path(args.components)
    fused = fuse(read(comp / f"{args.prefix}_clip.jsonl"), read(comp / f"{args.prefix}_specialist.jsonl"), read_vlm(args.vlm, args.min_prob))
    pathlib.Path(args.out).write_text("".join(json.dumps({"image_id": i, "species": s}) + "\n" for i, s in fused.items()))

    meta = pd.read_csv(args.labels)
    labels = dict(zip(meta.image_id, meta.species))
    report = {"fused": evaluate(fused, labels)}
    per = pd.DataFrame([{"species": labels[i], "correct": fused[i] == labels[i]} for i in fused if i in labels])
    report["per_species_accuracy"] = per.groupby("species").correct.mean().round(3).to_dict()
    if args.compare:
        report["vs_compare"] = paired_bootstrap(fused, read(args.compare), labels)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
