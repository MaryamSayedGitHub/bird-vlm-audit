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

## 7. Hidden-set check

- **Current (2026-12-16), fuse.py defaults 0.7/0.8:** 8 of 8 checks PASS. Source: `investigation/results/14_hidden_set_check.txt`, command `.venv\Scripts\python.exe v3\12_hidden_check.py`. 22 files (20 copied val images, 1 PNG, 1 corrupt). Scored on 21 images: answered 15, right 13, wrong 2, not sure 6. Not an accuracy estimate. The older runs below are superseded; their result file was archived outside the project.

- 8 of 8 checks PASS (no label reads, one line per image, corrupt image handled, etc.).
- Run 2026-12-15 with delivery thresholds 0.8/0.95 (`investigation/results/01_hidden_set_check.txt`, replaced the old 0.5/0.8 file): fake hidden set of 20 copied val images + 1 PNG + 1 corrupt file. Scored on 21 images: answered 14, right 13, wrong 1, not sure 7. Sample is small and made of val images, so it is not an accuracy estimate.
- Old 0.5/0.8 run (superseded): answered 18, right 15, wrong 3, not sure 3.

## 8. Not confirmed (do not state as fact anywhere)

| Number | Where it appears | Why it is not confirmed |
|---|---|---|
| usage-weighted accuracy **66.5%** | old final report | **Source found (2026-12-16):** it is v2 at 0.5/0.8, usage-weighted (`14_usage_final.txt`, section 17). At the 0.8/0.95 setting the value is **53.2%**. |
| ECE 0.11 (teammate) and 0.38 (base) | teammate notes | **Checked (section 19):** 0.113 and 0.394 (base: 1,117 images with a stated value). |
| p50 latency under 2 s per image | task requirement | **Met at batch 8** (p50 0.58–0.72 s, section 10). **Not met at batch 1** (p50 3.1–3.5 s). Earlier 5.06 s figure was batch 1 with output_scores. |
| GPU memory use on 8 GB | task requirement | **Measured: fits** (peak 1.80 GiB, section 10). |
| Observer overlap effect "about 4 points" | `report/steps.md` step 13 | **Checked (section 19):** +4.1 points [−1.0, +9.2], not clear, and the base model shows +7.3, so it is not proof of leakage. |
| Synonym effect: specialist 66.0 → 72.8, fused 70.5 → 77.2 | `report/steps.md` step 13 | **Confirmed (section 19).** |

## 9. Known stale items

- `investigation/09_figures.py` and `10_build_report.py` built the previous report. They were moved to an archive outside the project on 2026-12-16; the current report is built by `v3/17_build_report.py`.
- The previous report (`report/v2/final_report_v2.md`) said the recommended thresholds are 0.5/0.8 and gave the 66.5% number (section 8). It was moved to the archive on 2026-12-16. The current report is `docs/final/final_report.pdf`.

## 10. Phase 2 measurements (2026-12-15)

**Latency and GPU memory** (`weights/adapter_v2`, 4-bit nf4 base with bf16 compute, `vlm/common.py` of the assignment, replaced by `my_vlm.py` on 2026-12-16, one image per call, `max_new_tokens=40`, first 60 ids of `data/val_v2_ids.txt`, after one warm-up call):
- p50 **5.064 s**, p90 6.004 s, max 6.821 s (n = 60)
- peak allocated 1.80 GiB, peak reserved 1.88 GiB (`torch.cuda`); GPU RTX 5060 Laptop, total 7.96 GiB
- Measured with a one-off script that is not in the project. Use `investigation/11_latency.py` (below) to reproduce latency.
- **Result: batch 1 is NOT under 2 s; batch 8 is.** Memory fits the 8 GB GPU.

**Latency fix (2026-12-15):** the slowness is per-token overhead, not quantization. The bf16 model (no 4-bit) took the same time (generate 4.7 s vs 4.6 s, 15 tokens, 555 input tokens); the GPU itself is fast (bf16 matmul 29 TFLOPS). Batching shares the per-step cost:
- `investigation/11_latency.py` (48 val images, after warm-up), run 1 / run 2:
  - batch 1: p50 3.13 s / 3.46 s
  - batch 4: p50 0.88 s / 1.20 s
  - **batch 8: p50 0.58 s / 0.72 s** (p90 0.64 / 0.76 s); peak allocated 2.70 GiB, reserved 3.43 GiB
- End to end: `predict.py --images data/images --ids <48 ids> --adapter weights/adapter_v2 --batch 8` → 0.82 s per image (prints "includes batching"), 48/48 written.
- **Batching check:** batch 1 vs batch 8 on 16 images give the same species 16/16; token_prob differs by at most 0.028 (bf16 padding). This can flip a single answer near the 0.8/0.95 thresholds.
- **Definition:** the 2 s requirement is met per image at the default batch size 8. A one-image-at-a-time service would take about 3 s per image.

**Hidden-set check with delivery thresholds 0.8 / 0.95** (`investigation/01_hidden_set_check.py`, run 2026-12-15 in a scratch copy, not in `investigation/results/`):
- 8 of 8 checks PASS.
- Sample of 22 images (20 copied val images, 1 PNG, 1 corrupt file). Scored against private labels: 21 images, answered 14, right 13, wrong 1, not sure 7.
- **Sample is tiny and made of val images: not a hidden-set estimate.** Result file: `investigation/results/01_hidden_set_check.txt`.

**Gulls** (see section 5, `07_gulls.txt`): the main loss is the gate, not the VLM. 18 of 68 gull images have a correct VLM answer with token_prob < 0.8, so they are dropped. CLIP and specialist agree on a wrong gull answer in 10 images, and the VLM is right in only 3 of those.

## 11. Improvement experiments (2026-12-15), baseline v2 on val_v2 (536 images)

Source of all numbers in this section: `investigation/results/12_improvements.txt`, command `.venv\Scripts\python.exe investigation\12_fuse_rules.py`. Nested CV over the 5 observer folds of `data/split_v2.csv` (utility = accuracy − 2 × wrong per upload). "Nested" rows are out-of-fold, so they do not peek at the scored fold.

**Experiment 1: fusion guard (no training).**
- Fixed 0.8/0.95 (delivery): accuracy 0.713, coverage 0.759, wrong per upload 0.047, error when answering 0.061, gulls accuracy 0.353 (11 wrong gulls).
- Nested gated only: accuracy 0.769, wrong per upload 0.065, gulls 0.485 (15 wrong). Chosen thresholds per fold (0.5, 0.8) or (0.5, 0.9).
- Nested gated + guard: accuracy 0.765, wrong per upload 0.054, gulls 0.471 (15 wrong). Guard always chosen at 0.8.
- Nested gated+guard − fixed delivery: accuracy +0.052 [+0.034, +0.073]; wrong per upload +0.007 [−0.007, +0.022] (no clear change).
- Nested gated+guard − nested gated only: accuracy −0.004 [−0.009, 0.000]; wrong per upload −0.011 [−0.022, −0.004].
- Guard alone at 0.8/0.95 changes 8 answers: 2 right before, 0 right after (6 of the changed answers were wrong before).
- Caveat: the guard was chosen by nested utility on all 536 images, not for gulls. Its effect rests on 8 changed answers.

**Guard at both threshold pairs** (`investigation/results/12_improvements.txt`, command `.venv\Scripts\python.exe investigation\13_guard_thresholds.py`). Optimistic: the guard was designed after looking at gull errors on val_v2. Not in `fuse.py`.
- At t_vote 0.5, t_solo 0.8: guard on vs off: coverage 0.823 vs 0.838 (diff −0.015 [−0.026, −0.006]); error when answering 0.066 vs 0.078; accuracy 0.769 vs 0.772 (diff −0.004 [−0.009, 0.000], no clear change); wrong per upload 0.054 vs 0.065 (diff −0.011 [−0.022, −0.004]). 8 answers changed: 2 right before, 0 right after.
- At t_vote 0.8, t_solo 0.95 (delivery): guard on vs off: coverage 0.744 vs 0.759 (diff −0.015 [−0.026, −0.006]); error when answering 0.048 vs 0.061; accuracy 0.709 vs 0.713 (diff −0.004 [−0.009, 0.000], no clear change); wrong per upload 0.035 vs 0.047 (diff −0.011 [−0.022, −0.004]). Same 8 changed answers.

**Experiment 2: prompt wording, sensitivity only (no training).** Source: `investigation/results/12_improvements.txt` (section "Experiment 2"), command `.venv\Scripts\python.exe investigation\14_prompt_sensitivity.py --pred-out <scratch file>`. Prompt B is a different wording with the same species list; the v2 adapter was trained on prompt A, so this is a mismatch test.
- Prompt A (training prompt): VLM alone accuracy 0.812; system 0.8/0.95: accuracy 0.713, coverage 0.759, error when answering 0.061, wrong per upload 0.047.
- Prompt B: VLM alone accuracy 0.804; system: accuracy 0.713, coverage 0.761, error when answering 0.064, wrong per upload 0.049.
- VLM alone, B − A accuracy: −0.007 [95% CI −0.024, +0.009]: no clear difference.
- Run time: 0.81 s per image (mean, batch 8, 536 images, 435 s); p50 not measured for this run.

## 12. Prompt experiments on the dev set (2026-12-15)

Source: `investigation/results/13_dev_prompt_orig.txt`, `13_dev_prompt_short.txt`, `13_dev_prompt_expert.txt`. Commands: `.venv\Scripts\python.exe v3\03_train_variant.py --out weights\experiments\<name> --prompt <name> --max-per-class 40`, then `.venv\Scripts\python.exe v3\04_eval_dev.py --adapter weights\experiments\<name> --compare weights\experiments\prompt_orig\dev_predictions.jsonl`. All three: same 1000 training images (seed 0, dev observers excluded), 1 epoch, lr 1e-4, rank 16. Dev = 500 train images, observer-disjoint, no CLIP or specialist (VLM alone).

| prompt | accuracy | coverage at 0.8 | error at 0.8 | coverage at 0.95 | error at 0.95 | paired accuracy vs orig |
|---|---|---|---|---|---|---|
| orig | 0.744 | 0.542 | 0.015 | 0.476 | 0.008 | (reference) |
| short | 0.746 | 0.540 | 0.007 | 0.482 | 0.008 | +0.002 [−0.022, +0.024], no clear difference |
| expert | 0.742 | 0.532 | 0.015 | 0.466 | 0.009 | −0.002 [−0.024, +0.020], no clear difference |

Time: 0.59–0.61 s per image (batch 8, mean). Only 1000 training images per run, so these are short-training results and may not predict full training. Temperature: the monitor did run for all runs, but for `prompt_short` and `prompt_expert` it logged into `weights/experiments/prompt_orig/gpu_monitor.csv` (max 76 and 77 C).

**Caveat on the reference:** `prompt_orig` was stopped by the monitor (88 C max) and continued with `--resume` (elapsed time in its `train_log.csv` restarts between steps 40 and 50). The optimizer state is not saved in a checkpoint, so it restarted empty. The other runs had no such restart. The effect on accuracy was not measured.

## 13. Learning-rate experiments on the dev set (2026-12-15)

Same setup as section 12 (prompt orig, 1000 images, rank 16, 1 epoch). Source: `investigation/results/13_dev_<name>.txt`. Commands: `.venv\Scripts\python.exe v3\03_train_variant.py --out weights\experiments\<name> --prompt orig --lr <lr> --max-per-class 40`, then `v3\04_eval_dev.py --adapter weights\experiments\<name> --compare weights\experiments\prompt_orig\dev_predictions.jsonl`.

| name | lr | accuracy | coverage at 0.8 | error at 0.8 | paired accuracy vs lr 1e-4 |
|---|---|---|---|---|---|
| prompt_orig | 1e-4 | 0.744 | 0.542 | 0.015 | (reference) |
| orig_lr5e-5 | 5e-5 | 0.718 | 0.562 | 0.025 | −0.026 [−0.052, 0.000], no clear difference |
| orig_lr2e-4 | 2e-4 | 0.750 | 0.544 | 0.015 | +0.006 [−0.020, +0.032], no clear difference |

Measured training time: 1530 s (5e-5) and 1642 s (2e-4) at step 120 of 125 (`train_log.csv`), about 13 s per step. Max temperature 78 C and 75 C (`weights/experiments/orig_lr5e-5/gpu_monitor.csv`, which covers both runs).

**Choice for the final training:** prompt orig, lr 1e-4, rank 16 (the v2 settings). No prompt or learning rate was clearly better on dev. val_v2 was not used for this choice.

**Final training list:** 10,092 images (of 10,610 train images), 1,261 steps. Removed: 500 dev images, 11 close to a val_v2 image (dHash <= 4, any species), 5 extra copies, 2 with conflicting labels (img_00241, img_00750). Source: `investigation/results/14_full_train_selection.txt`, command `.venv\Scripts\python.exe v3\05_make_full_train_list.py`.

## 14. Full training (adapter_v3): training run and dev sanity check (2026-12-16)

**Training.** 1,261 of 1,261 steps on 10,092 images, prompt orig, lr 1e-4, rank 16, in several sessions with `--resume` (optimizer state saved). Training time at step 1,260: 19,977 s (about 5.5 h). Max temperature 82 C. Source: `weights/experiments/adapter_v3/train_log.csv`, `gpu_monitor.csv`. Command: `.venv\Scripts\python.exe v3\06_final_train.py --out weights\experiments\adapter_v3 --max-minutes 90` (then `--resume`).

**Dev result** (VLM alone, 500 images). Source: `investigation/results/13_dev_adapter_v3.txt`, command `.venv\Scripts\python.exe v3\04_eval_dev.py --adapter weights\experiments\adapter_v3 --compare weights\experiments\prompt_orig\dev_predictions.jsonl`.

| name | training images | accuracy | coverage at 0.8 | error at 0.8 | coverage at 0.95 | error at 0.95 | paired accuracy vs prompt_orig |
|---|---|---|---|---|---|---|---|
| prompt_orig | 1,000 | 0.744 | 0.542 | 0.015 | 0.476 | 0.008 | (reference) |
| adapter_v3 | 10,092 | 0.874 | 0.668 | 0.018 | 0.548 | 0.007 | +0.130 [+0.096, +0.164] |

**Caveat: dev is not observer-disjoint for adapter_v3.** The header of `13_dev_adapter_v3.txt` says it is, but that is true only for the 1000-image runs. No dev image is in the v3 training list, but 1,301 training images come from dev observers; 308 of the 500 dev images share an observer with training, and 147 share an observation. On the 192 dev images with no shared observer: 0.911 vs 0.781, +0.130 [+0.073, +0.182] (computed from the two `dev_predictions.jsonl` files, `14_full_train_ids.txt` and `data/split_v2.csv`; paired bootstrap, 4000 resamples). So the gain does not depend on the shared observers. This compares v3 with `prompt_orig`, not with v2. val_v2 shares 0 observers and 0 observations with the v3 training list.

## 15. Final evaluation: adapter_v3 vs v2 on val_v2, and all experiments (2026-12-16)

Source: `investigation/results/14_final_eval.txt`, command `.venv\Scripts\python.exe v3\07_final_eval.py --adapter weights\experiments\adapter_v3`. 536 images, measured once, paired bootstrap (4000 resamples). Decision rule written before the result: ship v3 only if system accuracy at 0.8/0.95 is higher with a 95% CI above 0 and wrong per upload is not clearly higher.

**Decision: ship v2.** v3 is not clearly better on any metric.

| | v2 | v3 | v3 − v2 [95% CI] |
|---|---|---|---|
| VLM alone, accuracy | 0.812 | 0.815 | +0.004 [−0.017, +0.026], no clear difference |
| VLM alone, gulls (n=68) | 0.603 | 0.559 | CI not computed |
| System 0.8/0.95, accuracy (decides) | 0.713 | 0.713 | 0.000 [−0.013, +0.013], no clear difference |
| System 0.8/0.95, coverage | 0.759 | 0.763 | +0.004 [−0.011, +0.019], no clear difference |
| System 0.8/0.95, error when answering | 0.061 | 0.066 | CI not computed |
| System 0.8/0.95, wrong per upload | 0.047 (25 images) | 0.050 (27 images) | +0.004 [0.000, +0.009], no clear difference |
| System 0.5/0.8, accuracy (information only) | 0.772 | 0.778 | +0.006 [−0.011, +0.022], no clear difference |
| System 0.5/0.8, wrong per upload (information only) | 0.065 | 0.071 | +0.006 [−0.004, +0.017], no clear difference |

- v3 speed: p50 1.05 s per image (batch 8), peak 2.76 GiB: within 2 s and 8 GB.
- Training images: v2 4,440 (`weights/adapter_v2/train_args.json`), v3 10,092. About 2.3 times more images gave no clear gain on val_v2.
- VLM alone: v2 and v3 give the same species on 478 of 536 images; v3 only right on 19, v2 only right on 17, both wrong on 82. The system answer differs on 16 images; both systems are right on 382. (Computed from the two prediction files with `investigation/evalkit.py`.)
- The dev gain in section 14 is against a 1,000-image adapter, not against v2. Dev and val_v2 numbers must not be compared with each other.

**All experiments on dev** (VLM alone, 500 images; error and wrong per image when answering only at token_prob >= 0.8; time = mean s per image, batch 8). Source: `investigation/results/13_dev_<name>.txt`.

| experiment | change | accuracy | error when answering | wrong per image | time (s) | clear difference? |
|---|---|---|---|---|---|---|
| prompt_orig | reference: 1,000 images, prompt orig, lr 1e-4 | 0.744 | 0.015 | 0.008 | 0.59 | (reference) |
| prompt_short | shorter prompt | 0.746 | 0.007 | 0.004 | 0.61 | no (+0.002 [−0.022, +0.024]) |
| prompt_expert | expert prompt | 0.742 | 0.015 | 0.008 | 0.59 | no (−0.002 [−0.024, +0.020]) |
| orig_lr5e-5 | lr 5e-5 | 0.718 | 0.025 | 0.014 | 1.02 | no (−0.026 [−0.052, 0.000]) |
| orig_lr2e-4 | lr 2e-4 | 0.750 | 0.015 | 0.008 | 0.59 | no (+0.006 [−0.020, +0.032]) |
| adapter_v3 | 10,092 images | 0.874 | 0.018 | 0.012 | 0.79 | yes (+0.130 [+0.096, +0.164]); see the section 14 caveat |

**All experiments on val_v2** (whole system, 0.8/0.95). Sources: `investigation/results/12_improvements.txt`, `14_final_eval.txt`.

| experiment | change | accuracy | error when answering | wrong per upload | clear difference vs v2? |
|---|---|---|---|---|---|
| v2 (delivered) | reference | 0.713 | 0.061 | 0.047 | (reference) |
| guard (not in `fuse.py`) | gull guard, optimistic | 0.709 | 0.048 | 0.035 | accuracy no; wrong per upload yes, lower (−0.011 [−0.022, −0.004]) |
| prompt B on v2 | other wording, no training | 0.713 | 0.064 | 0.049 | no (tested for VLM alone: −0.007 [−0.024, +0.009]) |
| adapter_v3 | 10,092 training images | 0.713 | 0.066 | 0.050 | no |

## 16. Where the system loses accuracy, and the fusion tuning set (2026-12-16)

**v2 system outcomes on val_v2** (0.8/0.95, 536 images; computed from `out/val_v2_adapter_v2.jsonl` with `investigation/evalkit.py`, no separate result file):
- right 382, "not sure" 129, wrong 25.
- The VLM alone is right in 63 of the 129 "not sure" images and in 9 of the 25 wrong ones. Upper bound if all 63 were recovered: (382 + 63) / 536 = 0.830. This is a ceiling, not a target.

**Fusion tuning set:** 358 images, 25 species, 269 observers. They have CLIP and specialist answers, are not in the v2 training list and share 0 observers with val_v2. Source: `investigation/results/14_fusion_ids.txt`, command `.venv\Scripts\python.exe v3\09_make_fusion_set.py`.
- Caution: only 6 gulls. 282 images have an observer, and 63 an observation, that v2 saw in training, so v2 confidence may be too high here.

**Smart fusion** (`v3/10_smart_fusion.py`): written, no result with v2 yet. Rules fixed before any result: tuning picks the highest accuracy with wrong per upload not above the delivery rule on the same images; on val_v2 (once) the fusion changes only if accuracy is higher with a CI above 0, wrong per upload is at most 0.005 higher, and not clearly higher.

## 17. Fusion tuning result and usage-weighted evaluation (2026-12-16)

The assignment says the hidden test is "scored the way the app is used". I read this as weighting each species by its app uploads (`app_uploads.csv`). Gulls are 40.7% of uploads.

**Tuning on the 358 images** (`investigation/results/14_fusion_tuning.txt`, command `.venv\Scripts\python.exe v3\10_smart_fusion.py`; nested CV, not usage-weighted because the set has only 6 gulls):

| fusion | accuracy | wrong per upload | accuracy vs delivery |
|---|---|---|---|
| delivery 0.8/0.95 | 0.807 | 0.017 | (reference) |
| gated, new thresholds | 0.849 | 0.025 | +0.042 [+0.022, +0.064], clear |
| smart fusion (logistic regression on scores) | 0.774 | 0.017 | −0.034 [−0.061, −0.006], clearly worse |

Choice: t_vote 0.7, t_solo 0.8. Smart fusion is rejected. `10_smart_fusion.py --final` was not run; `v3/11_usage_final.py` replaced it because its rule ignored app usage. The new rule was written before its result.

**val_v2, 536 images** (`investigation/results/14_usage_final.txt`, command `.venv\Scripts\python.exe v3\11_usage_final.py`; bootstrap within species, 4000 resamples):

| system | usage-weighted accuracy | usage-weighted wrong per upload | usage-weighted error when answering | plain accuracy | plain wrong per upload |
|---|---|---|---|---|---|
| v2, 0.8/0.95 | 0.532 [0.453, 0.608] | 0.094 | 0.150 | 0.713 | 0.047 |
| v2, 0.7/0.8 | 0.582 [0.508, 0.652] | 0.113 | 0.163 | 0.731 | 0.056 |
| v2, 0.5/0.8 (information only) | 0.665 [0.601, 0.725] | 0.140 | 0.174 | 0.772 | 0.065 |
| v2, nested CV (usage-weighted) | 0.633 [0.557, 0.704] | 0.143 | 0.184 | 0.769 | 0.071 |
| teammate VLM + old rule, synonyms fixed | 0.717 [0.655, 0.778] | 0.283 | 0.283 | 0.821 | 0.179 |

- 0.7/0.8 − 0.8/0.95, usage-weighted: accuracy +0.049 [+0.008, +0.103] (clear); wrong per upload +0.019 [+0.002, +0.043] (clear); error when answering +0.012 [−0.014, +0.045] (no clear difference); utility +0.011 [−0.054, +0.079] (no clear difference).
- 0.7/0.8 − teammate VLM + old rule, usage-weighted: accuracy −0.135 [−0.202, −0.079]; error when answering −0.120 [−0.179, −0.067] (both clear).
- Decision by the rule in the script: recommend 0.7/0.8. **This is a trade-off, not a free gain.** The earlier, stricter rule in `10_smart_fusion.py` (unweighted, wrong per upload at most +0.005) would reject it: +0.009 [+0.002, +0.019].
- `fuse.py` defaults were changed to 0.7/0.8 on 2026-12-16 (approved). See section 18.
- Caution: val_v2 was already used many times, and the 0.8/0.95 and 0.5/0.8 results were known before this run.

## 18. Previous delivered system: v2 with 0.7/0.8 (2026-12-16; replaced, see section 24)

Source: `investigation/results/14_delivery_numbers.txt`, command `.venv\Scripts\python.exe v3\13_delivery_numbers.py`. val_v2, 536 images, bootstrap within species (4000 resamples). **This section replaces every earlier "delivery" number at 0.8/0.95.**

| VLM inside `fuse.py` | Accuracy | Coverage | Wrong per upload | Error when answering |
|---|---|---|---|---|
| **Usage-weighted** | | | | |
| **v2** | 58.2% [50.8, 65.2] | 69.5% | 11.3% | 16.3% [10.0, 23.0] |
| Teammate | 60.8% [54.7, 67.0] | 72.2% | 11.3% | 15.7% [9.6, 22.1] |
| **Every image counts the same** | | | | |
| **v2** | 73.1% [69.8, 76.3] | 78.7% | 5.6% | 7.1% [4.8, 9.4] |
| Teammate | 74.3% [71.1, 77.2] | 80.0% | 5.8% | 7.2% [5.0, 9.6] |

- v2 − teammate VLM, usage-weighted: accuracy −0.027 [−0.074, −0.001] (clear, close to 0, one of 8 comparisons); coverage −0.027 [−0.075, +0.001]; wrong per upload 0.000 [−0.006, +0.005]; error when answering +0.006 [−0.004, +0.020].
- v2 − teammate VLM, plain: accuracy −0.011 [−0.022, 0.000], no clear difference.
- v2 outcomes: right 392, not sure 114 (VLM alone right in 53), wrong 30 (VLM alone right in 9).
- Gulls (n=68): 26 right, 30 not sure, 12 wrong, accuracy 0.382. Sparrows (n=67): 0.582. Woodpeckers (n=44): 0.455.
- **Warning:** `investigation/04`, `06`, `07` use the `fuse.py` defaults, so a new run gives 0.7/0.8 numbers and overwrites the saved 0.8/0.95 result files.
- Hidden-set check repeated at 0.7/0.8: 8 of 8 checks pass (section 7).

## 19. Teammate's claims and the effect of each data problem (2026-12-16)

Source: `investigation/results/14_claims_and_data.txt`, command `.venv\Scripts\python.exe v3\14_claims_and_data.py`. Original val, 1,161 images, 772 observers; 95% CI resamples observers (4,000 samples).

| Claim in `teammate/notes.md` | Verdict | Evidence (old val, 1,161 images) |
|---|---|---|
| 1. VLM is 32 points better than the base model | **True** for the VLM alone, but not what users see | 83.7% vs 51.7%, +32.0 points [+28.8, +35.4]. As deployed, its wrong answers per upload went from 4.3% to 16.3%, because it no longer abstains |
| 2. Better calibrated (ECE 0.11 vs 0.38) | **Misleading** | ECE is 0.113, but the stated confidence is 0.95 on all 1,161 images, so it cannot separate right from wrong. The ignored `token_prob` can: ECE 0.016, and it ranks a right answer above a wrong one 91.6% of the time |
| 3. System improved by 7.9 points | **True on balanced data, not shown for wrong suggestions in the app** | Plain accuracy +7.5 points [+5.0, +10.1]. Weighted by app usage, accuracy is +6.0 [+0.8, +11.1], but wrong suggestions per upload change by −2.3 [−7.4, +2.9]: no clear change |
| 4. CLIP is the weakest, drop it | **Wrong decision** | With synonyms fixed, CLIP and the specialist are equal on plain accuracy (72.9% vs 72.8%). CLIP is weaker weighted by app usage (54.2% vs 64.9%), but removing it from the delivered rule costs 5.1 points of accuracy [−6.7, −3.5] (0.5/0.8; at 0.7/0.8 it was 7.2 [−9.2, −5.4]) |
| 5. No leakage | **Incomplete** | No observation is shared, but 625 of 1,161 val images come from observers that are also in train |

| Problem | Size | Measured effect |
|---|---|---|
| Species-name synonyms | Specialist uses old names, such as *Accipiter cooperii* | Specialist 66.0% → 72.8%; "before" system 70.5% → 77.2%. Without the fix, the teammate's gain looks like 14.2 points instead of 7.5 |
| Observer in both splits | 625 of 1,161 val images | Teammate system 82.1% on new observers vs 84.7% on all of val (2.6 points lower). But the base VLM, which was never trained on this data, shows a similar gap (55.0% vs 47.8%), so the shared images may simply be easier. Leakage is possible, not proven |
| Near-duplicates of train images | 152 val images; 150 also share the observer | No inflation found: teammate VLM 81.6% on them vs 84.0% on the rest, −2.5 points [−9.4, +4.2] |
| Seasonal skew | 80% of images from April to July | No clear effect: teammate system 84.3% in April to July vs 86.0% in other months, −1.7 points [−7.4, +4.1] (229 images outside the season) |
| Balanced val, unbalanced app | Gulls are 40.7% of uploads | The largest effect: teammate system 84.7% plain vs 74.3% usage-weighted |
| Same photo counted twice in val | 1 pair | At most 1 image in 1,161 |
| Photos without a visible bird | At least 3 val_v2 images of American Herring Gull show only a nest or eggs (`img_00023`, `img_11138`, `img_05782`) | Not measured: found by eye in the error examples, not searched for systematically |

- What-if, teammate adapter, usage-weighted wrong per upload: deployed 0.257; `token_prob` >= 0.99 with the old rule 0.263; gated rule of `fuse.py` (0.5/0.8, run again on 2026-12-16) 0.121 [0.086, 0.159], accuracy 0.656, not sure 0.224; at 0.7/0.8 it was 0.078 [0.050, 0.111], 0.596 and 0.326. This uses all 1,161 images, so it includes shared observers.
- **Correction:** earlier text said the constant confidence alone explains the regression (18.5% vs 0.4% wrong, VLM alone). That compares the VLM alone, not the system. In the system, going back to `token_prob` >= 0.99 changes little.
- Wrong per upload for American Herring Gull (n=47): 0.426 → 0.617, +2.87 points of all uploads. Ring-billed Gull: −2.55 points.
- Delivered system on val_v2: 30 wrong answers; in 22, CLIP and the specialist agree on the wrong species. Examples: `investigation/results/14_error_examples.csv`, command `.venv\Scripts\python.exe v3\15_error_examples.py`.

## 20. What extra training targets teach (2026-12-16)

Source: `investigation/results/14_training_targets.txt`, command `.venv\Scripts\python.exe v3\16_training_targets.py` (saved predictions, no new training).

| VLM alone on `val_v2` (536 images) | Trained to write | Training images | Accuracy | `token_prob` ECE | Ranks right above wrong |
|---|---|---|---|---|---|
| Teammate | species, confidence 0.95, field marks | 9,987 | 81.5% | 0.027 | 91.7% |
| v3 | species | 10,092 | 81.5% | 0.034 | 92.0% |
| **v2 (shipped)** | species | 4,440 | 81.2% | 0.033 | 91.5% |

- **Extra targets gave no measurable gain.** v3 and the teammate's adapter have the same base model, LoRA settings and almost the same number of images. Accuracy differs by 0.0 points [−1.7, +1.5], and the `token_prob` ranking by +0.3 points [−1.4, +1.9].
- **The field marks are recited, not seen.** In all 536 answers they are exactly the fixed list of the predicted species, also in the 99 answers where the species is wrong. For three photos that show only a nest or eggs, the model still lists marks such as "dark eye" or "orange breast".
- **The stated confidence carries no information:** it is 0.95 every time, also for those three photos. `token_prob` is 0.11 to 0.13 there (v2: 0.22 to 0.35), so the system can say "not sure".
- **What the species-only target does teach, beyond the label:** to choose one name from the 25 allowed, in the official spelling and in valid JSON, and a probability that can be trusted. When v2 has `token_prob` ≥ 0.8, it is right 97.9% of the time (340 images). The fusion rule needs exactly this. The base model's `token_prob` is not usable in the same way (ECE 0.301, ranking 74.9%, on the old validation set of 1,161 images).

Limits of this comparison: the two adapters saw different image lists, and the marks are one fixed list per species. Marks written for each individual photo might help; they do not exist in this data and were not tested.

**v3 at the delivery thresholds 0.7/0.8 (added 2026-12-16, same command as section 18).** Usage-weighted: accuracy 0.604 [0.525, 0.674], wrong per upload 0.123, error when answering 0.169. v2 - v3 accuracy -0.022 [-0.091, +0.043], error when answering -0.006 [-0.036, +0.018]: no clear difference. The decision to ship v2 does not change.

**Split command corrected (2026-12-16):** `data/split_v2.csv` is reproduced exactly by `split.py --near-dups near_dups.csv --out data/split_v2.csv` (train 10,610, val 536, dropped 2). Without `--near-dups` the result differs (train 10,612).

## 21. Data-audit counts, measured again (2026-12-16)

Command: `.venv\Scripts\python.exe v3\18_audit_counts.py` (CPU). Source: `investigation/results/14_audit_counts.txt`.

```
images 11148, species 25, train 9987, val 1161
exact duplicates: 6 groups, 13 images; groups across train and val 0; groups with two species 1
near-duplicates (dHash <= 4): 185 pairs, 152 val images, pairs with different species 31
near_dups.csv: 185 pairs; also found here 185; only here 0
val images whose observer is also in train: 625 of 1161; shared observations 0
April to July: 0.800; dated before 2008: 51; missing region: 35
licence rows: 5073; non-commercial 4808 (94.8%); values {'cc-by-nc': 4808, 'cc-by': 264, 'cc0': 1}
```

All counts match the README, the report and `data_issues.csv`. The 185 near-duplicate pairs are exactly the pairs in `near_dups.csv`.

## 22. Parameter counts from the weight files (2026-12-16)

Command: `.venv\Scripts\python.exe v3\models\count_params.py` (no GPU, reads only the file headers on Hugging Face). Source: `investigation/results/14_model_params.json`.

| Model | Total | Language | Vision | Not loaded | Licence |
|---|---|---|---|---|---|
| Qwen/Qwen3-VL-2B-Instruct (v2) | 2,127,532,032 | 1,720,574,976 | 406,957,056 | 0 | Apache-2.0 |
| Qwen/Qwen3.5-2B | 2,274,069,824 | 1,881,825,088 | 331,416,576 | 60,828,160 | Apache-2.0 |
| openbmb/MiniCPM-V-4.7-1B | 1,554,476,272 | 1,032,176,960 | 522,299,312 | 0 | Apache-2.0 |

The "2B" in a model name is rounded. The limit of 2B is read here as the published model size, because the task names Qwen3-VL-2B-Instruct itself. By the exact count only MiniCPM-V-4.7-1B is below 2 billion.

## 23. My own model and training code against the assignment's code (2026-12-16)

`my_vlm.py` and the training loop in `train.py` were written again, so that the project does not need `vlm/`. Checked on the CPU with one-off scripts that are not in the project:

| Check | Result |
|---|---|
| Prompt text | identical |
| Training photos, order and settings, 4 settings of `train.py` | identical (4,440 photos for v2) |
| Training inputs and labels of one photo | identical |
| Training a tiny random Qwen3-VL, 12 steps | same loss, largest LoRA weight difference 0.0 |
| `predict.py` with that tiny model, 36 photos | output files identical |
| `token_prob` on 1,211 saved and made-up answers | 0 differences |
| Species name, all saved answers of the fine-tuned models | 0 differences |
| Species name, saved answers of the base model | 44 of 1,161 differ: the answer was cut before the JSON closed. The old code gave "", the new code reads the name |

The saved results in this file do not depend on the last row, because no evaluation of the base model uses `my_vlm.py`: `v3/14_claims_and_data.py` reads the saved answers with its own code.

**With the real model on the GPU (adapter v2, first 40 val_v2 images): same answer text 40 of 40, largest `token_prob` difference 0.0000.** 1.20 s per image, includes batching. Command: `.venv\Scripts\python.exe v3\19_check_same_answers.py`. Source: `investigation/results/14_same_answers.txt`.

## 24. Delivered system: v2 with fuse.py defaults 0.5/0.8 (2026-12-16)

Command: `.venv\Scripts\python.exe v3\13_delivery_numbers.py` (CPU). Source: `investigation/results/14_delivery_numbers.txt`. The same output for 0.7/0.8 is kept in `14_delivery_numbers_0.7.txt`.

| On val_v2 (536 images) | Accuracy | Coverage | Wrong per upload | Error when answering |
|---|---|---|---|---|
| v2, usage-weighted | 0.665 [0.601, 0.725] | 0.804 | 0.140 [0.090, 0.192] | 0.174 [0.113, 0.234] |
| teammate VLM in the same rule, usage-weighted | 0.640 [0.578, 0.702] | 0.796 | 0.155 | 0.195 [0.131, 0.260] |
| v3 in the same rule, usage-weighted | 0.635 [0.558, 0.707] | 0.776 | 0.141 | 0.181 [0.119, 0.247] |
| v2, every image counts the same | 0.772 [0.741, 0.804] | 0.838 | 0.065 | 0.078 [0.055, 0.101] |
| teammate VLM in the same rule, every image the same | 0.776 [0.744, 0.806] | 0.853 | 0.076 | 0.090 [0.066, 0.114] |

Differences, usage-weighted:
- 0.5/0.8 − 0.7/0.8: accuracy +0.083 [+0.038, +0.140] (clear); wrong per upload +0.027 [+0.002, +0.058] (clear); error when answering +0.011 [−0.019, +0.047] (no clear difference).
- 0.5/0.8 − deployed (teammate VLM + old rule): accuracy −0.052 [−0.098, −0.009]; error when answering −0.109 [−0.158, −0.065] (both clear).
- v2 − teammate VLM in the same rule: accuracy +0.024 [+0.003, +0.051] (clear); error when answering −0.022 [−0.051, +0.004] (no clear difference). At 0.7/0.8 the accuracy order was the opposite (−0.027, section 18).
- v2 − v3: accuracy +0.029 [−0.014, +0.083], no clear difference.

Outcomes: 414 right, 87 not sure (VLM alone right on 31), 35 wrong (CLIP and specialist agree on the wrong species in 22). Gulls: 34 right, 19 not sure, 15 wrong of 68. Sparrows 45/19/3 of 67, woodpeckers 28/6/10 of 44.

**Optimism.** 0.5/0.8 was chosen after these results were known (section 17). The nested estimate is accuracy 0.633 [0.557, 0.704] and error when answering 0.184 [0.122, 0.248]; its folds chose t_vote 0.5 in 4 of 5 (section 17).

## 25. Fusion lab: 42 methods, 295 operating points (2026-12-16)

Commands: `.venv\Scripts\python.exe v3\21_fusion_lab.py`, `v3\23_experiments_table.py`, `v3\24_backbone_checks.py` (CPU, after the GPU scripts `v3\20_embed.py` and `v3\22_vlm_scores.py`). Sources: `investigation/results/15_fusion_lab.csv`, `15_backbone_checks.txt`. All rows: `EXPERIMENTS.md`. 894 images, nested cross-validation, usage-weighted.

| Method | Accuracy | Error when answering |
|---|---|---|
| Shipped, 0.5/0.8 (B) | 0.650 [0.586, 0.727] | 0.180 [0.110, 0.244] |
| Calibrated product with DINOv2 probe (M7, lambda 1.5) | 0.778 [0.723, 0.842] | 0.120 [0.067, 0.174] |
| BioCLIP-2 nearest neighbours (N3, lambda 1.5) | 0.917 [0.883, 0.950] | 0.024 [0.011, 0.040] |

Not shipped: picked from 295 points on the same images, and speed and memory in the full system are not measured.
