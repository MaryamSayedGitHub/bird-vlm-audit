# Write the result tables and the Pareto frontier into EXPERIMENTS.md, from investigation\results\15_fusion_lab.csv.
#
#   .venv\Scripts\python.exe v3\23_experiments_table.py

import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
IDEAS = {"baseline": "Baseline", "1": "1. Calibration", "2": "2. Threshold per group", "3": "3. Risk control", "4": "4. Better confidence signals",
         "5": "5. Test-time augmentation", "6": "6. VLM prompt", "7": "7. App-usage prior", "8": "8. Extra models", "9": "9. Stacking"}


def pct(r, name, sign=False):
    f = "{:+.1f}" if sign else "{:.1f}"
    return f"{f.format(100 * r[name])} [{f.format(100 * r[name + ' low'])}, {f.format(100 * r[name + ' high'])}]".replace("-", "−")


def verdict(r):
    if r["id"] == "B" and r["point"] == "0.5/0.8":
        return "reference"
    if r["all d_utility low"] > 0:
        if r["all d_accuracy"] > 0 and r["all d_error"] <= 0:
            return "**better**"
        return "clear trade-off: fewer errors, lower accuracy" if r["all d_accuracy"] <= 0 else "clear utility gain, higher error"
    return "worse" if r["all d_utility high"] < 0 else "no clear difference"


def table(rows):
    out = ["| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in rows.iterrows():
        out.append(f"| {r['id']} | {r['what']} | {r['point']} | {pct(r, 'all accuracy')} | {pct(r, 'all error')} | {pct(r, 'all d_accuracy', True)} | {pct(r, 'all d_error', True)} | "
                   f"{pct(r, 'all d_utility', True)} | {100 * r['val_v2 accuracy']:.1f} / {100 * r['val_v2 error']:.1f} | {100 * r['unweighted accuracy']:.1f} / {100 * r['unweighted error']:.1f} | {verdict(r)} |")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the table has a minus sign that the Windows code page lacks
    t = pd.read_csv(ROOT / "investigation" / "results" / "15_fusion_lab.csv", dtype={"id": str, "idea": str})
    methods = t[t.id != "B"].id.nunique()
    lines = [f"**{methods} methods and {len(t)} operating points were measured here**, in addition to the fixed settings of `fuse.py`. All numbers in percent or percentage points.", ""]
    for idea, title in IDEAS.items():
        rows = t[t.idea == idea]
        lines += [f"### {title}", ""] + (table(rows) if len(rows) else ["Not measured. The scripts are ready (`v3/22_vlm_scores.py --run marks,reverse,fewshot`), but three views of each photo already added nothing clear to BioCLIP-2, so this GPU time was not spent."]) + [""]
    front = t[[not ((t["all accuracy"] >= r["all accuracy"]) & (t["all error"] <= r["all error"]) & ((t["all accuracy"] > r["all accuracy"]) | (t["all error"] < r["all error"]))).any() for _, r in t.iterrows()]]
    lines += ["### Pareto frontier", "", "Points that no other measured point beats on both numbers. It is picked from all rows above, so it is optimistic.", ""] + table(front.sort_values("all accuracy", ascending=False)) + [""]
    file = ROOT / "EXPERIMENTS.md"
    text = file.read_text(encoding="utf-8")
    head, rest = text.split(START)
    file.write_text(head + START + "\n" + "\n".join(lines) + END + rest.split(END)[1], encoding="utf-8", newline="\n")
    print("\n".join(table(front.sort_values("all accuracy", ascending=False))))


if __name__ == "__main__":
    main()
