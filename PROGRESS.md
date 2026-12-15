# PROGRESS: CVCY-VLM4 (bird species VLM fine-tune)

Last updated: 2026-12-15. Read this file first in any new session.

Every number below comes from the file in the "Source" column. Paths are relative to the project root.

## 1. What we did, in order

1. **Data audit.** 11,148 images, 25 species, 0 missing/corrupt files. Found: 6 exact-duplicate MD5 groups (13 images), one label conflict, 152 near-duplicate val images, observers shared between train and val, a heavy April–July skew.
   - Source: `report/steps.md`, `data_issues.csv`, `md5_groups.csv`, `near_dups.csv`
2. **split_v2 (observer-disjoint).** New split so no observer appears in both train and val. Train 4,440 images (for v2), val_v2 536 images.
   - Source: `data/split_v2.csv`, `data/val_v2_ids.txt` (536 lines), `investigation/results/06_compare_vlms.txt`
3. **v1 adapter (`weights/adapter`).** Unfinished run: planned 156 optimizer steps, saved at step 50 (32% of plan). Its log is damaged (NUL bytes, step goes back once, several runs mixed). The old README says "about 175 steps"; the files say 50 saved.
   - Source: `weights/adapter/step.txt`, `weights/adapter/train_log.csv`, `investigation/results/02_check_training.txt`
   - Also `weights/adapter_backup/` has the same status (copy of v1).
4. **v2 adapter (`weights/adapter_v2`).** Finished. 4,440 images, 555 optimizer steps, 61 min, 6.5 s/step. Per-class counts from `configs/per_class_v2.json` (gulls 360, sparrows and woodpeckers 240, default 120). Mean loss 0.117 (steps 1–50) → 0.050 (steps 451–550).
   - Source: `weights/adapter_v2/train_args.json`, `weights/adapter_v2/train_log.csv`, `weights/adapter_v2/step.txt`, `investigation/results/02_check_training.txt`
5. **Evaluation.** On val_v2 (536 images):

   | VLM | Accuracy alone | Whole system accuracy (fixed 0.8 / 0.95) | Wrong per upload (system) |
   |---|---|---|---|
   | step 50 (v1) | 73.1% | 68.1% | 4.7% |
   | teammate | 81.5% | 71.5% | 5.4% |
   | v2 | 81.2% | 71.3% | 4.7% |

   Source: `investigation/results/06_compare_vlms.txt`

   With thresholds chosen by nested CV (no peeking at the scored fold): accuracy v2 76.9%, teammate 77.4%, step 50 68.8%. Wrong per upload v2 6.5%, teammate 7.6%.
   Source: `investigation/results/08_selection_and_regression.txt` (section A)

   Paired bootstrap, v2 minus teammate, wrong per upload: −0.011, 95% CI [−0.024, 0.000]. So v2 is not clearly better than the teammate's model on the safety number; it is clearly better than step 50 on accuracy (+8.0 points nested, CI +5.6 to +10.6).
   Source: `investigation/results/08_selection_and_regression.txt` (section B)

6. **Teammate's deployed setting was the problem.** The teammate's model writes `"confidence": 0.95` for every image (1 distinct value on val_v2). The "stated, abstain below 0.9" setting therefore never abstains: 1.000 coverage and 18.5% wrong per upload. The `token_prob ≥ 0.99` setting gives 0.4% wrong per upload with 41% coverage.
   Source: `investigation/results/08_selection_and_regression.txt` (section C), `teammate/deploy.yaml`, `vlm/config.yaml`
7. **Fusion.** Gated rule in `fuse.py`: a VLM vote counts at `token_prob ≥ t_vote`; the VLM answers alone at `token_prob ≥ t_solo`. Gulls are the hardest group.
   Source: `fuse.py`, `investigation/results/07_gulls.txt`
8. **Hidden-set dry run.** `predict.py` and `fuse.py` ran on 22 fake hidden images with no label reads: 8/8 checks passed.
   Source: `investigation/results/01_hidden_set_check.txt`

## 2. Key numbers and where they come from

| Number | Value | Source |
|---|---|---|
| Images / species | 11,148 / 25 | `report/steps.md` (step 1–2) |
| Val_v2 size | 536 images | `data/val_v2_ids.txt` |
| Hard images (CLIP and specialist disagree) | 193 | `investigation/results/06_compare_vlms.txt` |
| v2 accuracy on hard images | 64.2% (step 50: 50.3%, teammate: 61.7%) | `investigation/results/06_compare_vlms.txt` |
| Gull accuracy (system) | 35.3% (teammate, v2), 27.9% (step 50) | `investigation/results/06_compare_vlms.txt`, `07_gulls.txt` |
| Gull images the CLIP+specialist agree on wrongly | 10 of 68 | `investigation/README.md` |
| Usage-weighted accuracy (system) | v2 53.2%, teammate 55.7%, step 50 49.1% | `investigation/results/06_compare_vlms.txt` |

## 3. Known problems (open)

- **Thresholds not re-tuned.** The fixed 0.8 / 0.95 numbers were chosen for the old VLM. The nested-CV numbers are the honest ones.
- **Fusion defaults (fixed 2026-12-15).** `fuse.py` CLI defaults were `--t-vote 0.5 --t-solo 0.8`; changed to `--t-vote 0.8 --t-solo 0.95` to match the `fuse()` function and the evaluation. Not yet re-run after the change.
- **Optimistic v2 numbers.** The boosted species groups were chosen by looking at val_v2 (warning printed by `06_compare_vlms.py`).
- **Small groups.** Gull and woodpecker groups have 44–68 val images; single-species numbers can move by several points by chance.
- **v1 adapter is incomplete and its log is damaged.** Do not report it as a 175-step model.
- **Leakage claim in the teammate's notes is not verified.** The teammate wrote "no leakage" by observation_id. Observer overlap (625 of 1161 old-val images) was found in step 7 of `report/steps.md`. split_v2 fixes this by observer, but the teammate's numbers are on the old split.
- **Usage assumption.** Usage weighting assumes the hidden test follows the app's uploads (`app_uploads.csv`). The task text does not say this.
- **Duplicate label conflict.** `img_00241` (Cyanocitta cristata) and `img_00750` (Poecile atricapillus) are the same file with two labels (`report/steps.md`, step 10). Not yet resolved.
- **`predict.py` defaults to the v1 adapter.** `--adapter` defaults to `weights/adapter` (v1, unfinished). Always pass `--adapter weights/adapter_v2` explicitly, or change the default.
- **Hidden-set run used `fuse.py` at root.** `fusion/fuse.py` is an older copy with a different rule (no gated thresholds). Keep one.

## 4. Techniques used

- **Data audit:** MD5 for exact duplicates, dHash (9x8 grayscale, hamming distance ≤ 4) for near-duplicates, metadata checks for dates, months, regions, observers. Source: `report/steps.md`, `report/tables/issues_summary.csv`.
- **Split:** observer-disjoint split (`split.py` → `data/split_v2.csv`, `data/val_v2_ids.txt`).
- **Fine-tuning:** LoRA on Qwen3-VL-2B-Instruct, r=16, lr 1e-4, accumulation 8, one epoch, per-species counts from `configs/per_class_v2.json`. Source: `weights/adapter_v2/train_args.json`.
- **Fusion:** gated rule in `fuse.py`: a VLM vote at token_prob ≥ t_vote; the VLM answers alone at token_prob ≥ t_solo; otherwise CLIP/specialist agreement. Defaults 0.8 / 0.95.
- **Thresholds:** nested cross-validation over 5 observer-grouped folds (`investigation/08_selection_and_regression.py`), utility = right − λ·wrong with λ = 2.
- **Statistics:** paired bootstrap per image (95% CI of differences). Source: `investigation/results/06_compare_vlms.txt`, `08_selection_and_regression.txt`.
- **Calibration check:** accuracy per token_prob bin. Source: `investigation/results/03_where_vlm_matters.txt`.

## 5. Report consistency (found 2026-12-15, not yet fixed)

- `report/v2/final_report_v2.md` says the submission default is 0.5/0.8. `fuse.py` defaults are now 0.8/0.95. The 0.5/0.8 numbers are an in-sample what-if from `07_gulls.txt`, not a chosen setting.
- The same report says "usage-weighted accuracy 66.5%". No result file has this number (`06` shows 53.2% at fixed thresholds). Undocumented until found.
- `final_report_v2.md` and `investigation/08` mention `scripts/select_rule.py`, which moved to `_old/scripts/`.
- `report/final_report.pdf`, `model_results_report.pdf` and `progress_report.pdf` are byte-identical and cite the old `analysis.py`.

## 6. Docs (2026-12-15)

- `docs/NUMBERS.md`: the only source for numbers in README and the report. Each number has its file, date and command.
- `docs/TASKS.md`: the 5 assignment tasks, deliverables and constraints, with status and what is missing.
- `docs/INDEX.md`: problem → number → technique → files.
- `docs/final/`, `docs/details/`, `docs/figures/`, `docs/tables/`: copies of the report files (originals in `report/` untouched).

## 7. Decisions

- **Delivery thresholds: t_vote = 0.8, t_solo = 0.95** (`fuse.py` defaults). Product decision: users complained about wrong suggestions. Nested CV alone would pick 0.5 / 0.8 for v2 (see `docs/NUMBERS.md` section 2).

## 8. Next step (phase 2, not started)

1. Re-run `investigation/01_hidden_set_check.py` with the delivery thresholds.
2. Measure p50 latency and peak GPU memory (8 GB constraint).
3. Update `investigation/09_figures.py`, `10_build_report.py` and the report so they use 0.8/0.95.
4. Write README and final report drafts in `docs/final/` (new files), numbers only from `docs/NUMBERS.md`.
5. Explain the training-target gap (v2 trains on species only) and decide whether to train a version with extra targets.
6. Analyse the gulls with example images.
7. Decide the duplicate label conflict (`img_00241` / `img_00750`) by opening both images.

## 7. Scripts and how to run them

- Venv: `.venv\Scripts\python.exe` (Python 3.12, `pyproject.toml`).
- Non-GPU checks: `investigation/02` to `08`. They write to `investigation/results/` (overwrites!).
- GPU: `investigation/01_hidden_set_check.py`, `predict.py`.
- `investigation/09_figures.py` and `10_build_report.py` write into `report/`. Do not run them without checking first.
