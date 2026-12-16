"""Build the final report and its evidence pack into report/v2/ (new folder; no existing report file is touched).

  python investigation/10_build_report.py

Writes:
  report/v2/final_report_v2.md   the report (markdown, same text as the PDF)
  report/v2/final_report_v2.pdf  the report with figures and tables (reportlab)
  report/v2/evidence/            copies of every investigation result, plus sha256 hashes of the submitted files
Run 01 to 09 first. Numbers that are computed here are computed from the files, not typed in.
"""
import hashlib
import json
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evalkit import GROUPS, RESULTS, ROOT, Tee, Val, paired_bootstrap  # noqa: E402

V2 = ROOT / "report" / "v2"
FIG = V2 / "figures"
EVID = V2 / "evidence"
T_VOTE, T_SOLO = 0.8, 0.95  # delivery thresholds (fuse.py defaults; product decision)


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute(v: Val):
    """Every number quoted in the report, computed here."""
    n = {}
    raw = {k: v.load_vlm(ROOT / p) for k, p in {"step50": "out/val_v2_mine.jsonl",
                                                 "teammate": "components/val_teammate_vlm.jsonl",
                                                 "v2": "out/val_v2_adapter_v2.jsonl"}.items()}
    gull = v.in_group("gulls")
    for k, (r, pred, _) in raw.items():
        ok = pred == v.y
        n[f"vlm_{k}_all"] = ok.mean()
        n[f"vlm_{k}_hard"] = ok[v.hard].mean()
        for g in GROUPS:
            n[f"vlm_{k}_{g}"] = ok[v.in_group(g)].mean()
    sub = v.fused(raw["v2"][0], t_vote=T_VOTE, t_solo=T_SOLO)
    m = v.system_metrics(sub)
    n["sub_acc"], n["sub_cov"], n["sub_wrong"] = m["accuracy"], m["coverage"], m["wrong_per_upload"]
    n["sub_err"] = m["error_when_answering"]
    n["sub_usage_acc"], n["sub_usage_wrong"] = m["usage_w_accuracy"], m["usage_w_wrong_per_upload"]
    n["sub_gull_acc"] = v.system_metrics(sub, gull)["accuracy"]
    fixed = v.fused(raw["v2"][0], t_vote=0.8, t_solo=0.95)
    n["fixed_acc"] = v.system_metrics(fixed)["accuracy"]
    n["fixed_wrong"] = v.system_metrics(fixed)["wrong_per_upload"]
    up = v.uploads
    n["top6_upload_share"] = sum(sorted(up.values(), reverse=True)[:6]) / sum(up.values())
    n["gull_upload_share"] = sum(up[g] for g in GROUPS["gulls"]) / sum(up.values())
    return n, raw, sub


def regression(v: Val):
    raw = {d["image_id"]: d for d in map(json.loads, (ROOT / "components" / "val_teammate_vlm.jsonl").read_text(encoding="utf-8").splitlines())}
    stated = np.array([float(raw[i]["confidence"]) for i in v.ids])
    tp = np.array([float(raw[i].get("token_prob") or 0) for i in v.ids])
    pred = np.array([v.norm(raw[i]["species"]) for i in v.ids])
    out = {}
    for key, conf, cut in [("deployed", stated, 0.9), ("config", tp, 0.99)]:
        a = np.where(conf >= cut, pred, "")
        out[key] = {"cov": (a != "").mean(), "wrong": ((a != "") & (a != v.y)).mean(), "acc": (a == v.y).mean()}
    return out


def write_md(n, reg, nested, bootlines):
    T = lambda x: pct(x)  # noqa: E731
    nest = nested.set_index("vlm")
    md = f"""# CVCY-VLM4: final report (v2)

Written for: course graders and the team. Language: English. Every number below comes from a file in `investigation/results/` or from `report/v2/evidence/`, and can be regenerated with the scripts listed in section 9.

## 1. Summary

- **What we recommend:** the gated fusion of CLIP, the specialist and the VLM, with the thresholds chosen by nested cross-validation for the new adapter: a VLM answer counts as a vote at token_prob >= 0.5, and the VLM answers alone at token_prob >= 0.8 (`fuse.py` defaults).
- **Whole-system result on val_v2 (536 observer-disjoint images, thresholds chosen without the held-out fold):** accuracy {T(nest.loc['v2','nested_accuracy'])}%, wrong suggestions {T(nest.loc['v2','nested_wrong_per_upload'])}% of uploaded photos. Usage-weighted (each species counted by its app uploads): accuracy {T(n['sub_usage_acc'])}%.
- **Why users saw more wrong suggestions:** the deployed teammate model writes `"confidence": 0.95` for every answer, and the deployment abstains only below 0.9. It never abstains: it answers {T(reg['deployed']['cov'])}% of photos and is wrong on {T(reg['deployed']['wrong'])}% of uploaded photos. With token_prob and the 0.99 abstention threshold from `vlm/config.yaml` the same model answers {T(reg['config']['cov'])}% of photos and is wrong on {T(reg['config']['wrong'])}%.
- **Honest comparison:** with each model's own thresholds, the new adapter and the teammate's model have the same accuracy (difference {bootlines['acc_v2_teammate']}). The new adapter makes fewer wrong suggestions ({bootlines['wrong_v2_teammate']}), a borderline result. It was trained on {4440:,} images in about 1 hour; the teammate's model used about 10,000 images for about 3 hours.
- **Main weakness:** gull species (about 40% of app uploads). The system is right on {T(n['sub_gull_acc'])}% of gull photos at the submission thresholds (35% at the old 0.8/0.95), and CLIP and the specialist often agree on the wrong gull.

![Accuracy and wrong suggestions by model, thresholds chosen by nested CV](figures/fig1_systems_nested.png)

## 2. Why the deployed model gave more wrong suggestions

| Setting (teammate model, VLM alone, val_v2) | Photos answered | Wrong per uploaded photo |
|---|---|---|
| Deployed: stated confidence, abstain below 0.9 (`teammate/deploy.yaml`) | {T(reg['deployed']['cov'])}% | {T(reg['deployed']['wrong'])}% |
| Config: token_prob, abstain below 0.99 (`vlm/config.yaml`) | {T(reg['config']['cov'])}% | {T(reg['config']['wrong'])}% |

The stated confidence is the same (0.95) for all 536 images, so the threshold 0.9 is always passed. The teammate's notes report an expected calibration error of 0.11 for this confidence, but a constant confidence carries no information, so that number only measures the gap between 0.95 and the overall accuracy. The teammate's headline numbers (83.7% VLM accuracy, 84.7% fused) were measured on the original val split, where {625} of 1161 images come from observers who also have training images (`report/tables/issues_summary.csv`). On the observer-disjoint val_v2 the same model reaches {T(n['vlm_teammate_all'])}% alone.

![Abstention setting and wrong suggestions](figures/fig5_regression.png)

## 3. Data issues found and their effect

| Issue | Measured | Status |
|---|---|---|
| Observer overlap between train and val | 625 of 1161 val images share an observer with train. On val_v2 there is none. Effect: about 4 points for the teammate model (`report/steps.md`, step 13) | confirmed; fixed by val_v2 |
| Near-duplicates across train and val | 152 val images have a train image with dHash distance <= 4; 31 of those pairs have different species | confirmed, not reviewed by eye |
| Exact duplicate files | 6 groups, 13 images; none across train and val | confirmed |
| Same file, two species labels | img_00241 (Cyanocitta cristata) and img_00750 (Poecile atricapillus): same photo, both in train | confirmed conflict; correct label not decided |
| Implausible dates | 51 images dated before 2008 (earliest 1965) | cause unknown |
| Seasonal skew | 80% of images dated April to July | effect on accuracy not measured |
| Missing region | 35 rows | minor |
| Licence | 4808 of 5073 attribution rows are CC-BY-NC (94.8%); no image link | legal risk for commercial use; needs a decision |

Synonym normalisation alone raised the specialist from 66.0% to 72.8% and the fused base system from 70.5% to 77.2% (`report/steps.md`, step 13). The fusion code now maps names through the taxonomy before comparing.

## 4. Fine-tuning that serves the system

- **Old adapter (step 50):** the training run stopped at step 50 of 156 (32%). Its log was damaged (17 NUL bytes; the process died while writing). 
- **New adapter (v2):** `configs/per_class_v2.json` gives 360 images to each gull species, 240 to Song, Savannah, Lincoln's and House Sparrow and to Downy and Hairy Woodpecker, and 120 to the other 16 species: {4440:,} images, {555} optimizer steps, finished in 61 minutes. Target is the species name only, so token_prob stays the confidence. Same LoRA settings as before (r=16, learning rate 1e-4, one epoch).
- **Changed in `train.py`:** per-species counts from a file; `--resume` refuses to continue without `step.txt` or with different settings. The old run had guessed the step from a multiple of 100.
- **Result on val_v2, VLM alone:**

| VLM | all (536) | hard (193) | gulls | sparrows | woodpeckers |
|---|---|---|---|---|---|
| Old adapter (step 50) | {T(n['vlm_step50_all'])}% | {T(n['vlm_step50_hard'])}% | {T(n['vlm_step50_gulls'])}% | {T(n['vlm_step50_sparrows'])}% | {T(n['vlm_step50_woodpeckers'])}% |
| Teammate (deployed) | {T(n['vlm_teammate_all'])}% | {T(n['vlm_teammate_hard'])}% | {T(n['vlm_teammate_gulls'])}% | {T(n['vlm_teammate_sparrows'])}% | {T(n['vlm_teammate_woodpeckers'])}% |
| New adapter (v2) | {T(n['vlm_v2_all'])}% | {T(n['vlm_v2_hard'])}% | {T(n['vlm_v2_gulls'])}% | {T(n['vlm_v2_sparrows'])}% | {T(n['vlm_v2_woodpeckers'])}% |

"Hard" = the 193 images where CLIP and the specialist do not agree; only there does the VLM decide the answer. The woodpecker group did not improve (44 images).

![Calibration of token_prob](figures/fig2_calibration.png)

token_prob is reasonably honest for all three models: above 0.99 the answers are right 99% of the time or more. Below 0.5 they are right about 22% to 35% of the time.

## 5. Choosing the thresholds

Method: `scripts/select_rule.py` logic, reproduced in `investigation/08_selection_and_regression.py`. The 536 images are split into the 5 observer-grouped, species-stratified folds that `data/split_v2.csv` already defines (no observer appears in two folds). For each fold, the thresholds are chosen on the other 4 folds to maximise utility = right - lam x wrong, and scored on the held-out fold. Each model gets its own thresholds.

| Model | lam | Nested accuracy | Nested coverage | Wrong per uploaded photo | Fixed 0.8/0.95: accuracy, wrong |
|---|---|---|---|---|---|
| Old adapter (step 50) | 2 | {T(nest.loc['step50','nested_accuracy'])}% | {T(nest.loc['step50','nested_coverage'])}% | {T(nest.loc['step50','nested_wrong_per_upload'])}% | {T(nest.loc['step50','fixed_0.8_0.95_accuracy'])}%, {T(nest.loc['step50','fixed_wrong_per_upload'])}% |
| Teammate (deployed) | 2 | {T(nest.loc['teammate','nested_accuracy'])}% | {T(nest.loc['teammate','nested_coverage'])}% | {T(nest.loc['teammate','nested_wrong_per_upload'])}% | {T(nest.loc['teammate','fixed_0.8_0.95_accuracy'])}%, {T(nest.loc['teammate','fixed_wrong_per_upload'])}% |
| New adapter (v2) | 2 | {T(nest.loc['v2','nested_accuracy'])}% | {T(nest.loc['v2','nested_coverage'])}% | {T(nest.loc['v2','nested_wrong_per_upload'])}% | {T(nest.loc['v2','fixed_0.8_0.95_accuracy'])}%, {T(nest.loc['v2','fixed_wrong_per_upload'])}% |

The trade-off parameter lam is a product decision: lam = 1 allows more wrong suggestions for more answers, lam = 4 gives the lowest wrong rate. We chose lam = 2. The choice was made after seeing the results, so it is a decision, not a fact.

Paired bootstrap on images (4000 resamples, 95% interval of the difference):

{bootlines['block']}

The v2 thresholds are chosen on the same val_v2 that was used to pick the boosted groups, so the numbers may be somewhat optimistic. The nested CV protects the thresholds, not the group choice.

## 6. Where gulls are lost

Of 68 gull images in val_v2 (v2, thresholds 0.8/0.95): 24 right, 33 not sure, 11 wrong.
- In 10 images CLIP and the specialist agree on a wrong gull; the VLM is right in only 3 of those, and disagrees with 5 of the 19 agreements that are right. If the VLM overruled the pair, the sample would gain 3 and lose 5, so that does not help on balance.
- In 18 images the VLM is right but token_prob is below 0.8. Right and wrong VLM gull answers have similar token_prob (medians 0.56 and 0.48), so lowering the threshold admits both.
- CLIP calls 25 of 49 non-California gulls "California Gull" (`investigation/results/07_gulls.txt`).

![Gull outcomes](figures/fig4_gull_outcomes.png)

Lower thresholds (0.5/0.8) raise the gull accuracy from 35% to 50% and the gull wrong rate from 16% to 22%. The submission default uses 0.5/0.8.

## 7. Hidden set: what we tested

- `predict.py --images DIR --out vlm.jsonl` and `fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl` run on a folder with only images and `hidden_clip.jsonl` / `hidden_specialist.jsonl`. No label file is read (checked by `investigation/guard.py`, which blocks reads of metadata, split files and data/).
- 8 of 8 checks pass (`investigation/results/01_hidden_set_check.txt`): one output line per image; stale lines removed; a corrupt image gives "" with an error; a .PNG is read; images missing from the VLM file still get a line.
- Sanity check on a fake hidden set of 20 copied val images: 18 answered, 15 right, 3 wrong, 3 not sure. Too small to estimate a rate.
- `fusion/fuse.py` (kit) cannot run on the hidden set: it expects files named `val_*` and reads metadata.csv. We did not merge it.

## 8. Limits and what to monitor

- **Gulls and sparrows:** the system is unreliable on them. Gulls are 40% of uploads.
- **Small groups:** gull and woodpecker groups have 44 to 68 val images each; single species figures move by several points by chance.
- **Selection bias:** the boosted groups and the lam were chosen on val_v2.
- **Usage assumption:** usage weighting assumes the hidden test is spread like the app. The task does not say so.
- **Licence:** commercial use of the photos is a legal risk until the CC-BY-NC images are removed or licensed.
- **Monitor after release:** wrong suggestions per uploaded photo (alert above {pct(n['sub_wrong'])}%, the validation value); the share of photos answered (validation: {pct(n['sub_cov'])}%); gull accuracy on a reviewed sample; the share of answers with token_prob between 0.5 and 0.8.

## 9. Reproduce

Run from the project root with `.venv\\Scripts\\python.exe`:

| Step | Command | GPU |
|---|---|---|
| Hidden-set test | `investigation/01_hidden_set_check.py --adapter weights/adapter_v2` | yes |
| Training checks | `investigation/02_check_training.py` | no |
| Where the VLM matters | `investigation/03_where_vlm_matters.py` | no |
| Species and usage | `investigation/04_species_and_usage.py` | no |
| Train setup self-test | `investigation/05_train_setup_selftest.py` | no |
| VLM comparison | `investigation/06_compare_vlms.py` | no |
| Gulls | `investigation/07_gulls.py` | no |
| Selection and regression | `investigation/08_selection_and_regression.py` | no |
| Figures | `investigation/09_figures.py` | no |
| This report | `investigation/10_build_report.py` | no |
| Training (after `per_class_v2.json`) | `train.py --per-class configs/per_class_v2.json --out weights/adapter_v2` | yes, about 1 hour |

File hashes (SHA-256) are in `evidence/hashes.txt`.
"""
    (V2 / "final_report_v2.md").write_text(md, encoding="utf-8")
    return md


def write_pdf():
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, Preformatted
    import re

    styles = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=8.6, leading=11)
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=14, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=10.5, spaceBefore=6, spaceAfter=3)
    cell = ParagraphStyle("c", parent=body, fontSize=7.4, leading=9)
    md = (V2 / "final_report_v2.md").read_text(encoding="utf-8")
    story, table_buf = [], []

    def inline(t):
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", t)
        return t

    def flush_table():
        if not table_buf:
            return
        rows = [[Paragraph(inline(c.strip()), cell) for c in r.strip().strip("|").split("|")] for r in table_buf
                if not set(r.replace("|", "").strip()) <= {"-", " "}]
        t = Table(rows, hAlign="LEFT", repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.extend([t, Spacer(1, 4)])
        table_buf.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            table_buf.append(line)
            continue
        flush_table()
        if not line.strip():
            continue
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), h1))
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), h2))
        elif line.startswith("!["):
            path = re.search(r"\((.+?)\)", line).group(1)
            img = Image(str(V2 / path))
            ratio = img.imageHeight / img.imageWidth
            img.drawWidth = 15.5 * cm
            img.drawHeight = 15.5 * cm * ratio
            story.extend([img, Spacer(1, 4)])
        elif line.startswith("- "):
            story.append(Paragraph("&bull; " + inline(line[2:]), body))
        elif line.startswith("```"):
            continue
        else:
            story.append(Paragraph(inline(line), body))
    flush_table()
    doc = SimpleDocTemplate(str(V2 / "final_report_v2.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="CVCY-VLM4 final report v2")
    doc.build(story)


def main():
    out = Tee("10_build_report")
    v = Val()
    n, raw, sub = compute(v)
    reg = regression(v)
    nested = pd.read_csv(RESULTS / "08_nested_selection.csv")
    # bootstrap lines: taken from the output of script 08, so they are the same numbers
    bl = (RESULTS / "08_selection_and_regression.txt").read_text(encoding="utf-8").splitlines()
    pick = lambda key: next(l.split(": ", 1)[1].strip() for l in bl if key in l)  # noqa: E731
    acc_vt = pick("nested accuracy   v2 - teammate")
    wr_vt = pick("nested wrong/upl  v2 - teammate")
    block = "\n".join("- " + l.strip() for l in bl if "nested accuracy" in l or "nested wrong" in l)
    bootlines = {"acc_v2_teammate": acc_vt, "wrong_v2_teammate": wr_vt, "block": block}
    write_md(n, reg, nested, bootlines)
    out(f"report written: {(V2 / 'final_report_v2.md').relative_to(ROOT)}")
    write_pdf()
    out(f"pdf written: {(V2 / 'final_report_v2.pdf').relative_to(ROOT)}")

    EVID.mkdir(parents=True, exist_ok=True)
    for f in RESULTS.iterdir():
        shutil.copy2(f, EVID / f.name)
    files = {"fuse.py": ROOT / "fuse.py", "predict.py": ROOT / "predict.py", "train.py": ROOT / "train.py",
             "vlm/common.py": ROOT / "vlm" / "common.py", "my_vlm.py": ROOT / "my_vlm.py",
             "configs/per_class_v2.json": ROOT / "configs" / "per_class_v2.json",
             "weights/adapter_v2/adapter_model.safetensors": ROOT / "weights" / "adapter_v2" / "adapter_model.safetensors",
             "out/val_v2_adapter_v2.jsonl": ROOT / "out" / "val_v2_adapter_v2.jsonl",
             "data/split_v2.csv": ROOT / "data" / "split_v2.csv", "data/val_v2_ids.txt": ROOT / "data" / "val_v2_ids.txt",
             "components/val_teammate_vlm.jsonl": ROOT / "components" / "val_teammate_vlm.jsonl"}
    (EVID / "hashes.txt").write_text("\n".join(f"{sha256(p)}  {k}" for k, p in files.items()) + "\n", encoding="utf-8")
    out(f"evidence copied to {EVID.relative_to(ROOT)} ({len(list(EVID.iterdir()))} files)")
    out.close()


if __name__ == "__main__":
    main()
