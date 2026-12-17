# Example images for the report: errors of the teammate's deployed system and of the delivered system. CPU only.
#
#   .venv\Scripts\python.exe v3\15_error_examples.py
# Writes docs\figures\errors_teammate_herring_gull.png, docs\figures\errors_delivered_system.png
# and investigation\results\14_error_examples.csv. Examples are picked by a fixed rule, not by hand.

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "investigation"), str(ROOT)]
from evalkit import RESULTS, Val  # noqa: E402

v = Val()
show = lambda s: v.common.get(s, s)


def grid(idx, pred, vlm, prob, title, path):
    fig, axes = plt.subplots(2, 4, figsize=(10, 6.6))
    for ax in axes.flat:
        ax.axis("off")
        ax.set_anchor("NW")  # labels start at the same height in a row
    for ax, k in zip(axes.flat, idx):
        ax.imshow(Image.open(ROOT / "data" / "images" / f"{v.ids[k]}.jpg").convert("RGB"))
        ax.set_title(f"{v.ids[k]}\ntrue: {show(v.y[k])}\nsystem: {show(pred[k])}\nCLIP: {show(v.c[k])}\nspecialist: {show(v.s[k])}\n"
                     f"VLM: {show(vlm[k])} ({prob[k]:.2f})", fontsize=8.5, loc="left")
    fig.suptitle(title, fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.01, hspace=0.5, wspace=0.06)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return pd.DataFrame({"figure": path.name, "image_id": [v.ids[k] for k in idx], "true": [show(v.y[k]) for k in idx],
                         "system": [show(pred[k]) for k in idx], "clip": [show(v.c[k]) for k in idx],
                         "specialist": [show(v.s[k]) for k in idx], "vlm": [show(vlm[k]) for k in idx], "token_prob": [prob[k] for k in idx]})


figs = ROOT / "docs" / "figures"
raw, vs, p = v.load_vlm(ROOT / "components" / "val_teammate_vlm.jsonl")
old = v.fused(raw, rule="legacy")
k = np.flatnonzero((old != v.y) & (v.sp == "American Herring Gull"))
k = k[np.argsort(p[k])][:8]  # the least certain by token_prob, although the model states 0.95 for all of them
a = grid(k, old, vs, p, f"Teammate's deployed system: {((old != v.y) & (v.sp == 'American Herring Gull')).sum()} of {(v.sp == 'American Herring Gull').sum()} American Herring Gulls wrong on val_v2.\n"
         "The VLM states confidence 0.95 for each of them; in brackets: its real token probability. Shown: the 8 lowest.", figs / "errors_teammate_herring_gull.png")

raw, vs, p = v.load_vlm(ROOT / "out" / "val_v2_adapter_v2.jsonl")
new = v.fused(raw)
bad = np.flatnonzero((new != "") & (new != v.y))
k = bad[np.argsort(-v.w_usage[bad], kind="stable")][:8]  # the errors with the highest app-usage weight
b = grid(k, new, vs, p, f"Delivered system: the 8 wrong answers with the highest app-usage weight, of {len(bad)} wrong on val_v2 (536 images).\n"
         "In brackets: VLM token probability.", figs / "errors_delivered_system.png")
pd.concat([a, b]).to_csv(RESULTS / "14_error_examples.csv", index=False)
print(pd.concat([a, b]).to_string())
names = pd.DataFrame({"true": [show(x) for x in v.y[bad]], "system": [show(x) for x in new[bad]], "clip_spec_agree": v.agree[bad]})
print(names.value_counts().to_string())
