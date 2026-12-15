# TASKS: what the assignment asks, and what is done

Source of the list: `CVCY-VLM4.pdf` (the assignment, 2 pages). Status values: **done**, **partial** (something exists but not all of it), **not yet**. Numbers are from `docs/NUMBERS.md`.

Evaluation weights from the assignment: hidden test 25%, regression 20%, data issues 20%, fine-tuning 20%, honesty of the decision 15%.

## Assignment tasks

| # | Task | Status | Files that cover it | Number (NUMBERS.md) | What is missing | Evaluation area |
|---|---|---|---|---|---|---|
| 1 | **Users or numbers?** Check each claim in the teammate's notes against the evidence, decide who is right, and support it with numbers or examples. | **partial** | `investigation/results/06_compare_vlms.txt`, `08_selection_and_regression.txt` (section C), `docs/INDEX.md` (regression row) | Deployed setting: wrong per upload **18.5%** (stated 0.95, abstain below 0.9). Config setting: **0.4%** (token_prob 0.99). Teammate VLM alone on val_v2: **0.815**. | (a) The teammate's ECE 0.11 and 0.38 are **not confirmed**. (b) The teammate's headline 83.7% / 84.7% is on the old split with observer overlap; this is only explained in the report text, not in a result file. (c) No example images of the wrong suggestions are shown. | Explanation of the regression, with evidence (20%) |
| 2 | **Make the data trustworthy.** Find what would make validation misleading, fix it reproducibly, show how much each problem changes the results. | **partial** | `split.py`, `data/split_v2.csv`, `data/val_v2_ids.txt`, `data_issues.csv`, `report/steps.md`, `report/tables/issues_summary.csv`, `report/tables/leakage.csv` | Observer overlap: teammate VLM 0.856 on shared-observer images vs 0.815 on val_v2 (`leakage.csv`). Duplicates: 13 images, 6 groups. | (a) Effect of **seasonal skew** not measured. (b) Effect of **synonyms** not re-checked (steps.md says 66.0 → 72.8, not confirmed). (c) Effect of **observer overlap** "about 4 points" not confirmed. (d) The label conflict (img_00241 / img_00750) is not decided. (e) Near-duplicates not reviewed by eye. | Data issues found and their measured effect (20%) |
| 3 | **Fine-tune your own VLM.** Train a VLM useful inside the system. Explain what the training targets teach beyond the species label, and show it behaves as intended. | **partial** | `train.py`, `my_vlm.py`, `weights/adapter_v2/`, `investigation/results/02_check_training.txt`, `06_compare_vlms.txt` | v2 VLM alone on val_v2: **0.812** (teammate 0.815). Hard images: **0.642**. Training: 4440 images, 555 steps, 61 min. | **Main gap:** v2 is trained on the species name only (`json.dumps({"species": ...})` in `train.py`). It does not teach field marks or confidence. The task asks what extra targets teach. Missing: a model with extra targets and a test that it helps. Also: v2 is not better than the teammate's model (paired CI includes 0). | Fine-tuning that serves the system (20%) |
| 4 | **Decide.** Recommend components, rule and thresholds. Show how they were chosen without fitting to the data reported, and how optimistic the numbers are. | **partial** | `fuse.py` (defaults 0.8/0.95), `08_selection_and_regression.py`, `06_compare_vlms.py`, `docs/NUMBERS.md` | Delivery 0.8/0.95: accuracy **0.713**, wrong per upload **0.047**. Nested CV (for reference, not the delivery setting): **0.769**, **0.065**. | (a) Delivery thresholds are a **product choice**, not nested CV. (b) `09_figures.py`, `10_build_report.py` and `report/v2/final_report_v2.md` still recommend 0.5/0.8 (**to fix in phase 2**). (c) Optimism of the numbers: boosted groups were chosen on val_v2 (stated in report, not measured). (d) λ = 2 was chosen after seeing results. | Honesty of the decision: selection, optimism, limits (15%) |
| 5 | **Limits.** Where the recommended system fails, with examples, and what to monitor after release. | **partial** | `investigation/results/07_gulls.txt`, `03_where_vlm_matters.txt`, `04_species_and_usage.txt`, `report/v2/final_report_v2.md` (section 8) | Gulls: whole system 0.353 accuracy, 68 images. Gull species: 0.279 (v1), 0.353 (v2). | (a) **Gull examples** are only in counts, not shown as images. (b) Monitoring plan is written in the report but not tested. (c) Licence (94.8% CC-BY-NC) is a limit, not yet decided. (d) Usage weighting assumption is untested. | Honesty and limits (15%) |

## Deliverables (from the assignment)

| Deliverable | Status | File | Missing |
|---|---|---|---|
| README.md | **partial** | `README.md` | Updated for 8 GB and v2 adapter. Numbers in it must come from NUMBERS.md (phase 2 check). |
| `split.py` | **done** | `split.py` | — |
| `train.py` | **done** | `train.py` | Target is species only (see task 3). |
| `predict.py --images DIR --out vlm.jsonl` | **done** | `predict.py` | Default `--adapter` is still v1 (`weights/adapter`). Pass `--adapter weights/adapter_v2`. |
| `fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl` | **done** | `fuse.py` | Defaults 0.8/0.95 (set today). Hidden-set run must be repeated (see below). |
| Hidden set run | **partial** | `investigation/results/01_hidden_set_check.txt` | Run used 0.5/0.8 (old default). Must be re-run. |
| `data_issues.csv` (ids, issue, evidence) | **done** | `data_issues.csv` | Check that it matches `docs/INDEX.md` (not checked yet). |
| Weights or download link | **done** | `weights/adapter_v2/` | Download link: not made. |
| Report (max 8 pages) | **partial** | `docs/final/final_report_v2.pdf` (5 pages) | Has stale numbers (0.5/0.8 default, 66.5% usage number). Phase 2. |
| Reproducible commands with sample sizes and intervals | **partial** | `investigation/` scripts, bootstrap in 06 and 08 | Not all numbers have a command in README. |

## Constraints (from the assignment)

| Constraint | Status | Evidence | Missing |
|---|---|---|---|
| Open-weight VLM, at most 2B parameters | **done** | Qwen3-VL-2B-Instruct (`pyproject.toml`, `vlm/config.yaml`) | — |
| Training and serving fit an 8 GB GPU | **not yet** | No GPU memory measurement in any file. | Measure peak GPU memory (phase 2). |
| p50 latency under 2 s per image | **not yet** | No latency measurement in any file. | Measure p50 (phase 2). |
| The VLM sees only the image | **done** | `my_vlm.py` prompt has no metadata. `predict.py` does not read labels (checked in `01_hidden_set_check.txt`). | — |

## Evaluation areas: where each task counts

| Area (weight) | Tasks | Current state |
|---|---|---|
| Hidden test (25%) | 4, deliverable "hidden run" | Pipeline works (8/8 checks). Result on the hidden set is unknown. Re-run needed. |
| Regression (20%) | 1 | Evidence exists (08 section C). Missing: ECE check, example images. |
| Data issues (20%) | 2 | Issues found. Effects measured for observer overlap only. Seasonal, synonyms, label conflict open. |
| Fine-tuning (20%) | 3 | v2 trained and measured. Training target is species only; the explanation the task asks for is missing. |
| Honesty (15%) | 4, 5 | Nested CV and CIs are reported. Delivery threshold is a product choice. Stale numbers are still in the old report. |
