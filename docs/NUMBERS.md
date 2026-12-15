# NUMBERS: the only source for numbers in README and the final report

Rule: every number in README, the final report and the slides is copied from this file. If a number is not here, it is not reported.

## How to read the table

- **Eval set:** `data/val_v2_ids.txt`, 536 images, observer-disjoint from train (`data/split_v2.csv`).
- **Systems:**
  - **v1** = `out/val_v2_mine.jsonl` (LoRA adapter `weights/adapter`, stopped at step 50 of 156; file dated 2026-12-06 20:01).
  - **teammate** = `components/val_teammate_vlm.jsonl` (teammate's adapter, given in the kit; dated 2026-11-27 08:06).
  - **v2** = `out/val_v2_adapter_v2.jsonl` (LoRA adapter `weights/adapter_v2`, 555 steps; dated 2026-12-14 22:57).
- **Metrics:**
  - *accuracy*: right answers / all 536 images (a "not sure" counts as wrong).
  - *coverage*: share of images that get a species (not "not sure").
  - *wrong per upload*: wrong answers / all 536 images. This is the "how often it is wrong" number for the app.
  - *error when answering*: wrong answers / answered images.
- **Commands** (run from the project root with `.venv\Scripts\python.exe`):
  - `investigation\06_compare_vlms.py` → `investigation/results/06_compare_vlms.txt` (run 2026-12-14 23:04)
  - `investigation\08_selection_and_regression.py` → `investigation/results/08_selection_and_regression.txt` and `08_nested_selection.csv` (run 2026-12-14 23:23)
  - `investigation\07_gulls.py` → `investigation/results/07_gulls.txt` (run 2026-12-14 23:04)
  - `investigation\03_where_vlm_matters.py` → `investigation/results/03_where_vlm_matters.txt` (run 2026-12-14 23:04)
- **Reproduced:** on 2026-12-15 the scripts 02 to 08 were run in a scratch copy and gave the same output (except temporary folder names in 05).

## 1. Basic setting: fixed thresholds t_vote = 0.8, t_solo = 0.95 (delivery setting)

This is the setting in `fuse.py` now. It was chosen as a **product decision** (users complained about wrong suggestions), not by nested cross-validation.

| System | accuracy | coverage | wrong per upload | error when answering | Source |
|---|---|---|---|---|---|
| **v2** | **0.713 (71.3%)** | 0.759 | **0.047 (4.7%)** | 0.061 | 06, section 2 |
| teammate | 0.715 | 0.769 | 0.054 | 0.070 | 06, section 2 |
| v1 | 0.681 | 0.728 | 0.047 | 0.064 | 06, section 2 |

Usage-weighted (each species weighted by its app uploads), same setting: v2 accuracy 0.532, wrong per upload 0.094; teammate 0.557 and 0.111; v1 0.491 and 0.095. (06, section 2)

Paired bootstrap, per image, 4000 resamples (06, section 3):
- accuracy v2 − v1: +0.032 [95% CI +0.015, +0.049]
- wrong per upload v2 − v1: +0.000 [−0.006, +0.006]
- accuracy v2 − teammate: −0.002 [−0.015, +0.011]
- wrong per upload v2 − teammate: −0.007 [−0.015, −0.002]

## 2. Alternative with documented evidence: thresholds 0.5 / 0.8 (nested CV, λ = 2)

**Note.** 0.5 / 0.8 was chosen on val (536 images) by nested cross-validation. Nested CV protects the threshold choice from the fold it is scored on, but the same val_v2 was used to choose the boosted species groups and λ. So these numbers are **not evidence for the hidden set**. Choosing 0.8 / 0.95 for delivery is a product decision, not a statistical one.

| System | accuracy (nested) | coverage | wrong per upload | error when answering | Source |
|---|---|---|---|---|---|
| **v2** | **0.769 (76.9%)** | 0.834 | **0.065 (6.5%)** | 0.078 | 08, section A |
| teammate | 0.774 | 0.851 | 0.076 | 0.090 | 08, section A |
| v1 | 0.688 | 0.754 | 0.065 | 0.087 | 08, section A |

Thresholds chosen per fold for v2 (t_vote, t_solo): (0.5, 0.8), (0.5, 0.8), (0.5, 0.8), (0.5, 0.9), (0.5, 0.9). (08, section A)

Paired bootstrap, nested (08, section B):
- accuracy v2 − v1: +0.080 [+0.056, +0.106]
- wrong per upload v2 − v1: +0.000 [−0.013, +0.013]
- accuracy v2 − teammate: −0.006 [−0.022, +0.011]
- wrong per upload v2 − teammate: −0.011 [−0.024, +0.000]
- v2 nested − v2 fixed 0.8/0.95, accuracy: +0.056 [+0.037, +0.076]

## 3. Deployed teammate setting (08, section C)

| Setting (teammate VLM alone, val_v2) | coverage | accuracy | wrong per upload |
|---|---|---|---|
| deployed: stated confidence, abstain below 0.9 | 1.000 | 0.815 | 0.185 |
| config: token_prob, abstain below 0.99 | 0.410 | 0.407 | 0.004 |

The stated confidence has one distinct value on val_v2: 0.95 (for all 536 images), so the 0.9 threshold never abstains.

## 4. VLM alone (06, section 1)

| VLM | all (536) | hard (193) | gulls | sparrows | woodpeckers |
|---|---|---|---|---|---|
| v2 | 0.812 | 0.642 | 0.603 | 0.746 | 0.659 |
| teammate | 0.815 | 0.617 | 0.574 | 0.687 | 0.659 |
| v1 | 0.731 | 0.503 | 0.279 | 0.507 | 0.727 |

"Hard" = the 193 images where CLIP and the specialist disagree (only there the VLM decides the answer).

## 5. Gulls

- Whole system, 0.8/0.95, gulls (68 images in val_v2): accuracy 0.353 (06, section 2). Outcome: right 24, not sure 33, wrong 11 (07_gulls.txt).
- Whole system, gulls, teammate and v1: 0.353 and 0.279 (06, section 2).
- CLIP and specialist agree on a wrong gull in 10 of the 68 images; VLM right in 3 of those (07_gulls.txt).
- Gull accuracy at 0.5/0.8 (in-sample what-if, 07_gulls.txt): 0.500 right, 0.221 wrong. **Not a nested result.**

## 6. Teammate's old-split numbers (old val, 1161 images, has observer overlap)

- VLM alone: teammate 0.837; base model 0.245 (06, sections 1b and 7).
- Fused with CLIP (teammate): 0.847; without CLIP: 0.837 (06, section 7).
- These are the numbers from the teammate's notes. They are on the split that shares observers between train and val, so they are not used for decisions.

## 7. Hidden-set check (01_hidden_set_check.txt)

- 8 of 8 checks PASS (no label reads, one line per image, corrupt image handled, etc.).
- Fake hidden set of 20 copied val images + 1 PNG + 1 corrupt file: 18 answered, 15 right, 3 wrong, 3 not sure.
- **STALE:** this run used the fuse default at that time (0.5/0.8). It must be run again with 0.8/0.95. The result above is not valid for the delivery setting.

## 8. Not confirmed (do not state as fact anywhere)

| Number | Where it appears | Why it is not confirmed |
|---|---|---|
| usage-weighted accuracy **66.5%** | old final report | No result file has it. Result files say **53.2%** (v2, 0.8/0.95, 06 section 2). Unknown source. |
| ECE 0.11 (teammate) and 0.38 (base) | teammate notes | Only in the notes. No result file computes them. |
| p50 latency under 2 s per image | task requirement | Not measured. |
| GPU memory use on 8 GB | task requirement | Not measured. |
| Observer overlap effect "about 4 points" | `report/steps.md` step 13 | Not re-checked against a result file. |
| Synonym effect: specialist 66.0 → 72.8, fused 70.5 → 77.2 | `report/steps.md` step 13 | Not re-checked against a result file. |

## 9. Known stale items

- `investigation/results/01_hidden_set_check.txt`: run with the old default (see section 7). Must be re-run.
- `investigation/09_figures.py` and `10_build_report.py` use T_VOTE = 0.5, T_SOLO = 0.8 and call them "submission default". Not the current `fuse.py` default. Figures and the old report use these. To be changed in phase 2.
- `report/v2/final_report_v2.md` says the recommended thresholds are 0.5/0.8 and gives the 66.5% number (section 8). To be changed in phase 2.
