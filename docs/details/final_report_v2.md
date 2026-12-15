# CVCY-VLM4: final report (v2)

Written for: course graders and the team. Language: English. Every number below comes from a file in `investigation/results/` or from `report/v2/evidence/`, and can be regenerated with the scripts listed in section 9.

## 1. Summary

- **What we recommend:** the gated fusion of CLIP, the specialist and the VLM, with the thresholds chosen by nested cross-validation for the new adapter: a VLM answer counts as a vote at token_prob >= 0.5, and the VLM answers alone at token_prob >= 0.8 (`fuse.py` defaults).
- **Whole-system result on val_v2 (536 observer-disjoint images, thresholds chosen without the held-out fold):** accuracy 76.9%, wrong suggestions 6.5% of uploaded photos. Usage-weighted (each species counted by its app uploads): accuracy 66.5%.
- **Why users saw more wrong suggestions:** the deployed teammate model writes `"confidence": 0.95` for every answer, and the deployment abstains only below 0.9. It never abstains: it answers 100.0% of photos and is wrong on 18.5% of uploaded photos. With token_prob and the 0.99 abstention threshold from `vlm/config.yaml` the same model answers 41.0% of photos and is wrong on 0.4%.
- **Honest comparison:** with each model's own thresholds, the new adapter and the teammate's model have the same accuracy (difference -0.006 [95% CI -0.022, +0.011]). The new adapter makes fewer wrong suggestions (-0.011 [95% CI -0.024, +0.000]), a borderline result. It was trained on 4,440 images in about 1 hour; the teammate's model used about 10,000 images for about 3 hours.
- **Main weakness:** gull species (about 40% of app uploads). The system is right on 50.0% of gull photos at the submission thresholds (35% at the old 0.8/0.95), and CLIP and the specialist often agree on the wrong gull.

![Accuracy and wrong suggestions by model, thresholds chosen by nested CV](figures/fig1_systems_nested.png)

## 2. Why the deployed model gave more wrong suggestions

| Setting (teammate model, VLM alone, val_v2) | Photos answered | Wrong per uploaded photo |
|---|---|---|
| Deployed: stated confidence, abstain below 0.9 (`teammate/deploy.yaml`) | 100.0% | 18.5% |
| Config: token_prob, abstain below 0.99 (`vlm/config.yaml`) | 41.0% | 0.4% |

The stated confidence is the same (0.95) for all 536 images, so the threshold 0.9 is always passed. The teammate's notes report an expected calibration error of 0.11 for this confidence, but a constant confidence carries no information, so that number only measures the gap between 0.95 and the overall accuracy. The teammate's headline numbers (83.7% VLM accuracy, 84.7% fused) were measured on the original val split, where 625 of 1161 images come from observers who also have training images (`report/tables/issues_summary.csv`). On the observer-disjoint val_v2 the same model reaches 81.5% alone.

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
- **New adapter (v2):** `configs/per_class_v2.json` gives 360 images to each gull species, 240 to Song, Savannah, Lincoln's and House Sparrow and to Downy and Hairy Woodpecker, and 120 to the other 16 species: 4,440 images, 555 optimizer steps, finished in 61 minutes. Target is the species name only, so token_prob stays the confidence. Same LoRA settings as before (r=16, learning rate 1e-4, one epoch).
- **Changed in `train.py`:** per-species counts from a file; `--resume` refuses to continue without `step.txt` or with different settings. The old run had guessed the step from a multiple of 100.
- **Result on val_v2, VLM alone:**

| VLM | all (536) | hard (193) | gulls | sparrows | woodpeckers |
|---|---|---|---|---|---|
| Old adapter (step 50) | 73.1% | 50.3% | 27.9% | 50.7% | 72.7% |
| Teammate (deployed) | 81.5% | 61.7% | 57.4% | 68.7% | 65.9% |
| New adapter (v2) | 81.2% | 64.2% | 60.3% | 74.6% | 65.9% |

"Hard" = the 193 images where CLIP and the specialist do not agree; only there does the VLM decide the answer. The woodpecker group did not improve (44 images).

![Calibration of token_prob](figures/fig2_calibration.png)

token_prob is reasonably honest for all three models: above 0.99 the answers are right 99% of the time or more. Below 0.5 they are right about 22% to 35% of the time.

## 5. Choosing the thresholds

Method: `scripts/select_rule.py` logic, reproduced in `investigation/08_selection_and_regression.py`. The 536 images are split into the 5 observer-grouped, species-stratified folds that `data/split_v2.csv` already defines (no observer appears in two folds). For each fold, the thresholds are chosen on the other 4 folds to maximise utility = right - lam x wrong, and scored on the held-out fold. Each model gets its own thresholds.

| Model | lam | Nested accuracy | Nested coverage | Wrong per uploaded photo | Fixed 0.8/0.95: accuracy, wrong |
|---|---|---|---|---|---|
| Old adapter (step 50) | 2 | 68.8% | 75.4% | 6.5% | 68.1%, 4.7% |
| Teammate (deployed) | 2 | 77.4% | 85.1% | 7.6% | 71.5%, 5.4% |
| New adapter (v2) | 2 | 76.9% | 83.4% | 6.5% | 71.3%, 4.7% |

The trade-off parameter lam is a product decision: lam = 1 allows more wrong suggestions for more answers, lam = 4 gives the lowest wrong rate. We chose lam = 2. The choice was made after seeing the results, so it is a decision, not a fact.

Paired bootstrap on images (4000 resamples, 95% interval of the difference):

- nested accuracy   v2 - step50: +0.080 [95% CI +0.056, +0.106]
- nested wrong/upl  v2 - step50: +0.000 [95% CI -0.013, +0.013]
- nested accuracy   v2 - teammate: -0.006 [95% CI -0.022, +0.011]
- nested wrong/upl  v2 - teammate: -0.011 [95% CI -0.024, +0.000]
- nested accuracy   teammate - step50: +0.086 [95% CI +0.060, +0.114]
- nested wrong/upl  teammate - step50: +0.011 [95% CI -0.006, +0.028]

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
- **Monitor after release:** wrong suggestions per uploaded photo (alert above 6.5%, the validation value); the share of photos answered (validation: 83.8%); gull accuracy on a reviewed sample; the share of answers with token_prob between 0.5 and 0.8.

## 9. Reproduce

Run from the project root with `.venv\Scripts\python.exe`:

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
