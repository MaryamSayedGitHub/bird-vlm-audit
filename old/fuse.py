"""Fusion of CLIP + specialist + VLM.

  python fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl

DIR must hold <prefix>_clip.jsonl and <prefix>_specialist.jsonl (prefix is found automatically).
Writes one {"image_id", "species"} per image found in any of the three files; "" means not sure. No labels needed.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent


def normalizer(taxonomy_path):
    """Map scientific name, common name or synonym (any case) to the official scientific name."""
    tax = pd.read_csv(taxonomy_path)
    table = {}
    for t in tax.itertuples():
        names = [t.scientific_name, t.common_name]
        if pd.notna(t.synonyms):
            names += str(t.synonyms).split(";")
        for n in names:
            table[n.strip().lower()] = t.scientific_name
    unmapped = set()

    def norm(s):
        s = str(s or "").split(" (")[0].strip()
        if not s:
            return ""
        hit = table.get(s.lower(), "")
        if not hit:
            unmapped.add(s)
        return hit

    norm.unmapped = unmapped
    return norm


def read(path):
    out, bad = {}, 0
    for line in pathlib.Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            try:
                d = json.loads(line)
                out[str(d["image_id"])] = d
            except (json.JSONDecodeError, KeyError, TypeError):
                bad += 1
    if bad:
        print(f"warning: skipped {bad} unreadable line(s) in {path}", file=sys.stderr)
    return out


def fuse(clip, spec, vlm, norm, rule="gated", t_vote=0.5, t_solo=0.8, field="token_prob", ids=None):
    """ids: images to output (default: those of the VLM file); an image missing from a component counts as "" there."""
    out = {}
    for i in (vlm if ids is None else ids):
        v = vlm.get(i, {})
        c = norm(clip.get(i, {}).get("species", ""))
        s = norm(spec.get(i, {}).get("species", ""))
        vs = norm(v.get("species", ""))
        p = float(v.get(field, v.get("confidence", 0.0)) or 0.0)
        if rule == "legacy":  # the teammate's rule: 2 agree, else VLM, else specialist, else CLIP
            votes = [x for x in (c, s, vs) if x]
            agreed = [x for x in dict.fromkeys(votes) if votes.count(x) >= 2]
            out[i] = agreed[0] if agreed else (vs or s or c)
        else:  # gated: the VLM votes only when it is confident; alone it needs a higher bar
            votes = [x for x in (c, s, vs if p >= t_vote else "") if x]
            agreed = [x for x in dict.fromkeys(votes) if votes.count(x) >= 2]
            out[i] = agreed[0] if agreed else (vs if p >= t_solo else "")
    return out


def find(comp, kind, prefix):
    if prefix:
        return comp / f"{prefix}_{kind}.jsonl"
    hits = sorted(comp.glob(f"*_{kind}.jsonl"))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one *_{kind}.jsonl in {comp}, found {len(hits)}; use --prefix")
    return hits[0]


def evaluate(pred, labels):
    ids = [i for i in pred if i in labels]
    if not ids:
        return None
    p = np.array([pred[i] for i in ids])
    y = np.array([labels[i] for i in ids])
    commit = p != ""
    return {"n": len(ids), "accuracy": round(float((p == y).mean()), 4),
            "coverage": round(float(commit.mean()), 4),
            "error_rate_when_committing": round(float((p[commit] != y[commit]).mean()), 4) if commit.any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", required=True)
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--taxonomy", default=str(ROOT / "taxonomy.csv"))
    ap.add_argument("--rule", default="gated", choices=["gated", "legacy"])
    # t_vote: first 0.7 (358 images outside val_v2), lowered to 0.5 after val_v2 was seen; docs/NUMBERS.md sections 17, 24
    ap.add_argument("--t-vote", type=float, default=0.5, help="VLM counts as a vote at this token_prob")
    ap.add_argument("--t-solo", type=float, default=0.8, help="VLM answers alone at this token_prob")
    ap.add_argument("--labels", default=None, help="optional metadata.csv, only to print accuracy")
    ap.add_argument("--vlm-ids-only", action="store_true",
                    help="output only the images in the VLM file (e.g. a VLM run on a val subset); "
                         "default: every image in any of the three files")
    a = ap.parse_args()

    comp = pathlib.Path(a.components)
    norm = normalizer(a.taxonomy)
    clip, spec, vlm = read(find(comp, "clip", a.prefix)), read(find(comp, "specialist", a.prefix)), read(a.vlm)
    # default: one line per image seen by any component, so an image the VLM missed still gets a line
    ids = list(vlm) if a.vlm_ids_only else list(vlm) + sorted((set(clip) | set(spec)) - set(vlm))
    for name, d in (("clip", clip), ("specialist", spec), ("vlm", vlm)):
        missing = len(set(ids) - set(d))
        if missing:
            print(f"warning: {name} is missing {missing} of {len(ids)} images; they count as not sure there",
                  file=sys.stderr)
    fused = fuse(clip, spec, vlm, norm, a.rule, a.t_vote, a.t_solo, ids=ids)
    pathlib.Path(a.out).write_text("".join(json.dumps({"image_id": i, "species": s}) + "\n" for i, s in fused.items()),
                                   encoding="utf-8")
    n_sure = sum(1 for s in fused.values() if s)
    print(f"wrote {len(fused)} lines to {a.out}; answered {n_sure}, not sure {len(fused) - n_sure}", file=sys.stderr)
    if norm.unmapped:
        print("names not found in taxonomy (treated as not sure):", sorted(norm.unmapped), file=sys.stderr)
    if a.labels:
        meta = pd.read_csv(a.labels)
        print(json.dumps(evaluate(fused, dict(zip(meta.image_id, meta.species))), indent=2))


if __name__ == "__main__":
    main()
