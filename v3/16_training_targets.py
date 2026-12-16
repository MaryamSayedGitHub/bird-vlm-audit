# Task 3: what do extra training targets (field marks, stated confidence) teach? CPU only, from saved predictions.
# Teammate's adapter: species + confidence 0.95 + field marks (9,987 images). v3 and v2: species only (10,092 and 4,440).
#
#   .venv\Scripts\python.exe v3\16_training_targets.py
# Writes investigation\results\14_training_targets.txt
# Needs teammate\field_marks.json from the assignment, which is not in this project.

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT)]
from evalkit import RESULTS, Val  # noqa: E402

VLMS = {"teammate (species + confidence + marks)": ROOT / "components" / "val_teammate_vlm.jsonl",
        "v3 (species only)": ROOT / "weights" / "experiments" / "adapter_v3" / "val_v2_predictions.jsonl",
        "v2 (species only)": ROOT / "out" / "val_v2_adapter_v2.jsonl"}
NO_BIRD = ["img_00023", "img_11138", "img_05782"]  # only a nest or eggs in the photo, seen by eye

v = Val()
lines = [f"== training targets, VLM alone on val_v2 ({len(v.ids)} images)"]
rng = np.random.default_rng(0)
draw = rng.integers(0, len(v.ids), (4000, len(v.ids)))


def auc(p, ok):
    r = np.argsort(np.argsort(p, kind="stable"), kind="stable") + 1.0
    for x in np.unique(p):  # tied values share the mean rank
        r[p == x] = r[p == x].mean()
    return (r[ok].sum() - ok.sum() * (ok.sum() + 1) / 2) / (ok.sum() * (~ok).sum())


def ece(p, ok):
    k = np.clip((p * 10).astype(int), 0, 9)
    return sum(abs(p[k == b].mean() - ok[k == b].mean()) * (k == b).mean() for b in range(10) if (k == b).any())


res = {}
for name, path in VLMS.items():
    raw, s, p = v.load_vlm(path)
    ok = s == v.y
    res[name] = (raw, s, p, ok)
    length = np.mean([len(raw[i]["raw"]) for i in v.ids])
    lines.append(f"  {name}: accuracy {ok.mean():.3f}, token_prob ECE {ece(p, ok):.3f}, token_prob ranks right above wrong {auc(p, ok):.3f}, "
                 f"accuracy where token_prob >= 0.8: {ok[p >= 0.8].mean():.3f} (n={(p >= 0.8).sum()}), mean answer length {length:.0f} characters")
names = list(VLMS)
for other in names[1:]:
    d = res[other][3].astype(float) - res[names[0]][3]
    b = d[draw].mean(1)
    a = [auc(res[other][2][k], res[other][3][k]) - auc(res[names[0]][2][k], res[names[0]][3][k]) for k in draw[:1000]]
    lines.append(f"  {other} - teammate: accuracy {d.mean():+.3f} [95% CI {np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]; "
                 f"token_prob ranking {auc(res[other][2], res[other][3]) - auc(res[names[0]][2], res[names[0]][3]):+.3f} [{np.percentile(a, 2.5):+.3f}, {np.percentile(a, 97.5):+.3f}]")

marks = {k: list(x) for k, x in json.loads((ROOT / "teammate" / "field_marks.json").read_text(encoding="utf-8")).items()}
raw, s, p, ok = res[names[0]]
said, same, conf = [], [], []
for i, sp in zip(v.ids, s):
    try:
        j = json.loads(raw[i]["raw"])
    except json.JSONDecodeError:
        j = {}
    said.append(j.get("field_marks", []))
    same.append(j.get("field_marks") == marks.get(sp))
    conf.append(j.get("confidence"))
same = np.array(same)
lines += ["", "do the teammate's field marks describe the photo?",
          f"  marks equal the fixed list of the predicted species: {same.mean():.3f} of {len(same)} images; when the species is wrong: {same[~ok].mean():.3f} of {(~ok).sum()}",
          f"  different mark lists in all answers: {len({tuple(x) for x in said})}; distinct stated confidence values: {sorted(set(conf), key=str)}",
          "  photos that show only a nest or eggs, no bird:"]
for i in NO_BIRD:
    k = v.ids.index(i)
    lines.append(f"    {i}: {v.common[s[k]]}, stated confidence {conf[k]}, token_prob {p[k]:.2f}, marks {said[k]}; "
                 f"v2 token_prob {res[names[2]][2][k]:.2f}")
(RESULTS / "14_training_targets.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
