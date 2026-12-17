"""Result 8: fair threshold selection for all three VLMs, and a replication of the regression.

  python investigation/08_selection_and_regression.py

Part A: nested CV (same method as scripts/select_rule.py, lam=2) for step50, teammate and v2.
        Each VLM gets its own thresholds, chosen without seeing the held-out fold.
Part B: the same three VLMs with the thresholds we had (0.8 / 0.95), for comparison.
Part C: why the teammate's deployed model gave more wrong suggestions: with stated confidence and
        abstain_below 0.9 (teammate/deploy.yaml) the model never abstains, because it writes 0.95 every time.
        Compared with the token_prob setting in vlm/config.yaml (abstain below 0.99).
Writes investigation/results/08_selection_and_regression.txt and 08_nested_selection.csv. No GPU needed.
"""
import itertools
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import RESULTS, ROOT, Tee, Val, paired_bootstrap  # noqa: E402

T_VOTE = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]
T_SOLO = [0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 1.01]
GRID = list(itertools.product(T_VOTE, T_SOLO))
LAM = 2.0
VLM_FILES = {"step50": "out/val_v2_mine.jsonl", "teammate": "components/val_teammate_vlm.jsonl",
             "v2": "out/val_v2_adapter_v2.jsonl"}


def stats(pred, y, idx, lam=LAM):
    p, t = pred[idx], y[idx]
    commit = p != ""
    ok = p == t
    wrong = commit & ~ok
    return {"accuracy": ok.mean(), "coverage": commit.mean(), "wrong_per_upload": wrong.mean(),
            "error_when_answering": wrong.sum() / max(1, commit.sum()), "utility": ok.mean() - lam * wrong.mean()}


def main():
    out = Tee("08_selection_and_regression")
    v = Val()
    fold = pd.read_csv(ROOT / "data" / "split_v2.csv").set_index("image_id").loc[v.ids, "fold"].to_numpy()
    everyone = np.arange(len(v.ids))
    rows, nested_by, fixed_by = [], {}, {}

    out(f"== A) nested CV, lam={LAM}: thresholds chosen on 4 folds, scored on the 5th")
    for name, path in VLM_FILES.items():
        raw, _, _ = v.load_vlm(ROOT / path)
        preds = {g: v.fused(raw, t_vote=g[0], t_solo=g[1]) for g in GRID}
        nested = np.empty(len(v.ids), dtype=object)
        chosen = []
        for k in sorted(set(fold)):
            tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
            g = max(GRID, key=lambda g: stats(preds[g], v.y, tr)["utility"])
            chosen.append(g)
            nested[te] = preds[g][te]
        n = stats(nested, v.y, everyone)
        fixed = v.fused(raw, t_vote=0.8, t_solo=0.95)
        f = stats(fixed, v.y, everyone)
        rows.append({"vlm": name, "chosen_per_fold": str(chosen), "nested_accuracy": n["accuracy"],
                     "nested_coverage": n["coverage"], "nested_wrong_per_upload": n["wrong_per_upload"],
                     "nested_error_when_answering": n["error_when_answering"],
                     "fixed_0.8_0.95_accuracy": f["accuracy"], "fixed_wrong_per_upload": f["wrong_per_upload"]})
        nested_by[name], fixed_by[name] = nested, fixed
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "08_nested_selection.csv", index=False)
    out.table(df.drop(columns="chosen_per_fold"))
    for r in rows:
        out(f"  {r['vlm']:9s} thresholds per fold: {r['chosen_per_fold']}")

    out("\n== B) paired bootstrap, per image (95% CI of the difference)")
    for a_, b_ in [("v2", "step50"), ("v2", "teammate"), ("teammate", "step50")]:
        na, nb = nested_by[a_], nested_by[b_]
        out(f"  nested accuracy   {a_} - {b_}: {paired_bootstrap(na == v.y, nb == v.y)}")
        out(f"  nested wrong/upl  {a_} - {b_}: "
            f"{paired_bootstrap((na != '') & (na != v.y), (nb != '') & (nb != v.y))}")
    out("  v2 nested - v2 fixed 0.8/0.95, accuracy: "
        + paired_bootstrap(nested_by["v2"] == v.y, fixed_by["v2"] == v.y))

    out("\n== C) the deployed teammate model: abstention setting vs wrong suggestions (VLM alone, val_v2)")
    raw = {d["image_id"]: d for d in map(json.loads, (ROOT / VLM_FILES["teammate"]).read_text(encoding="utf-8").splitlines())}
    stated = np.array([float(raw[i]["confidence"]) for i in v.ids])
    tp = np.array([float(raw[i].get("token_prob") or 0) for i in v.ids])
    pred = np.array([v.norm(raw[i]["species"]) for i in v.ids])
    out(f"  distinct stated confidence values on val_v2: {sorted(set(np.round(stated, 4)))}")
    for label, conf, cut in [("deployed: stated, abstain below 0.9", stated, 0.9),
                             ("config:   token_prob, abstain below 0.99", tp, 0.99)]:
        answered = np.where(conf >= cut, pred, "")
        s = stats(answered, v.y, everyone)
        out(f"  {label}: coverage {s['coverage']:.3f}, accuracy {s['accuracy']:.3f}, "
            f"wrong per upload {s['wrong_per_upload']:.3f}, error when answering {s['error_when_answering']:.3f}")
    out.close()


if __name__ == "__main__":
    main()
