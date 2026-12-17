# CVCY-VLM4: auditing and fine-tuning a bird-species VLM

> **This is the first delivery, kept as it was in `old/` (only this note is new).** The current system and its README are one folder up: [`../README.md`](../README.md). Paths below are relative to this folder; the photos, `out/` and the weights of the first delivery are not copied here (the shipped adapter v2 is in `../weights/adapter_v2/`).

A bird-identification app combines three components: CLIP, a species specialist and a small VLM (Qwen3-VL-2B-Instruct). After the teammate fine-tuned the VLM, validation accuracy went up but **users reported more wrong suggestions**. This repo shows what went wrong, how the data was audited, how I fine-tuned my own VLM, and how the final system was chosen.

**Final report (PDF):** [`docs/final/final_report.pdf`](docs/final/final_report.pdf)

> Every number below comes from [`docs/NUMBERS.md`](docs/NUMBERS.md), which gives the file, date and command behind each one. Numbers that are not confirmed are listed in the section "Not confirmed" and are not used as facts.

## 1. The result in short

On 536 validation images from observers that none of the VLMs saw in training, weighted by how often each species is uploaded to the app:

| System | Accuracy | "Not sure" | Error when answering |
|---|---|---|---|
| Teammate's VLM with the old rule (deployed, synonyms fixed) | 71.7% [65.5, 77.8] | 0% | 28.3% [22.2, 34.5] |
| **Delivered: my VLM (v2) with `fuse.py`** | 66.5% [60.1, 72.5] | 19.6% | **17.4%** [11.3, 23.4] |

These numbers are optimistic, because the thresholds were lowered after I had seen results on these images. The fairer estimate from nested cross-validation is 63.3% accuracy and 18.4% error when answering (Section 7).

The delivered system is wrong much less often when it answers (−10.9 points [−15.8, −6.5]), but it answers less often, so its accuracy is lower (−5.2 points [−9.8, −0.9]). A "not sure" counts as not right. The gain comes from the fusion rule and the real confidence, not from a better VLM: the teammate's VLM inside the same rule does about as well (Section 7).

### The story in one table

| # | Step | What I found or did | Result |
|---|---|---|---|
| 1 | Data audit | Duplicates, near-duplicates, shared observers, seasonal skew, licences | [Section 3](#3-step-1-data-audit) |
| 2 | Fair split | Observer-disjoint split, 536 validation images | [Section 4](#4-step-2-a-fair-split) |
| 3 | Why users saw more errors | The gain is on balanced data. American Herring Gull got worse, and the system never says "not sure" | Herring Gull wrong suggestions 42.6% → 61.7%; usage-weighted total: no clear change ([Section 5](#5-step-3-why-users-saw-more-errors)) |
| 4 | Fine-tune my own VLM | LoRA on Qwen3-VL-2B, 4,440 images, 555 steps | VLM alone 81.2% ([Section 6](#6-step-4-fine-tuning-my-vlm)) |
| 5 | Extra training targets | Field marks and a stated confidence teach nothing useful: the marks are recited, even for photos without a bird | Same accuracy with and without them, 81.5% ([Section 6](#what-do-the-training-targets-teach-beyond-the-species)) |
| 6 | Whole-system decision | Gated fusion rule, thresholds, confidence intervals | 77.2% accuracy, 6.5% wrong per upload; usage-weighted 66.5% and 14.0% ([Section 7](#7-step-5-the-whole-system-and-the-thresholds)) |
| 7 | Try to beat v2 | Prompts, learning rates, and 10,092 training images (v3) | No clear gain, so v2 is shipped ([Section 6](#can-v2-be-improved-prompt-learning-rate-more-data)) |
| 8 | Where it still fails | Gulls | 50.0% system accuracy on gulls ([Section 8](#8-step-6-where-it-still-fails-gulls)) |

```mermaid
flowchart LR
    A[Image] --> B[CLIP]
    A --> C[Specialist]
    A --> D[Fine-tuned VLM<br/>Qwen3-VL-2B + LoRA]
    B --> E[fuse.py<br/>gated rule]
    C --> E
    D -->|token_prob| E
    E --> F[species or not sure]
```

## 2. How to run

GPU with 8 GB. From the project root:

```bash
uv run python split.py --near-dups near_dups.csv --out data/split_v2.csv
uv run python train.py --per-class configs/per_class_v2.json --out weights/adapter_v2
uv run python predict.py --images data/images --adapter weights/adapter_v2 --out out/vlm.jsonl
uv run python fuse.py --components components --vlm out/vlm.jsonl --out out/final.jsonl
```

On a new folder of images without labels (the hidden set), only these two commands are needed. `DIR` in the second one holds `hidden_clip.jsonl` and `hidden_specialist.jsonl`:

```bash
uv run python predict.py --images DIR --out vlm.jsonl
uv run python fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl
```

- `uv run python` and `.venv\Scripts\python.exe` (used below, Windows) run the same environment.
- `split.py` needs `near_dups.csv`, the list of near-duplicates from the audit. Without `--near-dups` two near-duplicate training images stay in (`img_00707`, `img_08701`), and the split is not the one used here.
- `predict.py` writes one VLM answer per image. Its default adapter is `weights/adapter_v2`, the shipped one, and its default batch size is 8.
- `fuse.py` (root) is the file that runs on the hidden set.
- Each output line is `{"image_id", "species"}`, with `"species": ""` meaning "not sure".

### Project map

| Read in this order | Path | Content |
|---|---|---|
| 1 | `docs/final/final_report.pdf` | The final report |
| 2 | `README.md` | The full story and the commands |
| 3 | `split.py`, `train.py`, `predict.py`, `fuse.py` | The pipeline: the four entry points |
| | `my_vlm.py` | Everything that touches the model: prompt, loading, training example, generation and `token_prob`. Used by `train.py` and `predict.py` |
| | `configs/per_class_v2.json` | Training images per species for v2 |
| | `weights/adapter_v2/` | **The shipped adapter.** `weights/adapter/` (v1) is unfinished and not used |
| 4 | `data_issues.csv`, `near_dups.csv`, `md5_groups.csv` | Data problems with ids and evidence; the duplicate lists behind them |

| Evidence, open when needed | Content |
|---|---|
| `v3/` | Scripts for the final numbers, the thresholds, the claims and the later experiments. Commands in [`v3/README.md`](v3/README.md) |
| `investigation/` | Earlier evaluation scripts and the shared code `evalkit.py`. Guide in [`investigation/README.md`](investigation/README.md) |
| `investigation/results/` | Output of every script |
| [`docs/NUMBERS.md`](docs/NUMBERS.md) | Every number with its file, date and command |
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | Work log, in order |
| `report/` | Data-audit log (`steps.md`) with its tables and figures |

Given with the assignment: `CVCY-VLM4.pdf`, `data/`, `components/`, `app_uploads.csv`, `taxonomy.csv`, `schema.json`.

The assignment also had the teammate's code, `teammate/` and `vlm/`. It is not in this project. The idea of `token_prob` comes from that code, where the deployed setting did not use it; `my_vlm.py` is my own version and gives the same answers (check in [`docs/NUMBERS.md`](docs/NUMBERS.md), section 23). Only `v3/16_training_targets.py` still needs a file from there, `teammate/field_marks.json`: copy it from the assignment to run that script again.

## 3. Step 1: data audit

I checked the 11,148 images (25 species) for anything that would make validation misleading. Full log: [`report/steps.md`](report/steps.md); table: [`docs/tables/issues_summary.csv`](docs/tables/issues_summary.csv).

| Problem | What I found | Technique |
|---|---|---|
| Exact duplicates | 6 MD5 groups, 13 images. One group has two different species labels (`img_00241`, `img_00750`): at least one label is wrong | MD5 hash of every file |
| Near-duplicates | 152 validation images have a training image at dHash distance ≤ 4; 31 pairs have a different species | dHash (9x8 grayscale), Hamming ≤ 4 |
| Observer overlap (leakage) | 625 of 1,161 old validation images share an observer with the training set | Count observers in both splits |
| Seasonal skew | About 80% of images are from April to July | Count by month |
| Licences | 4,808 of 5,073 attribution rows are CC-BY-NC (94.8%) | Count the licence column |
| Synonyms | The specialist writes old species names on 120 of 1,161 validation images | Map names through `taxonomy.csv` |
| No visible bird | At least 3 validation photos show only a nest or eggs | Seen by eye |
| Old dates, missing region | 51 images dated before 2008; 35 rows without region. The model does not see either | Metadata checks |

<table>
<tr>
<td><img src="docs/figures/near_dup_hamming.png" alt="Near-duplicate distances"></td>
<td><img src="docs/figures/observer_leakage.png" alt="Observer leakage"></td>
</tr>
<tr>
<td><img src="docs/figures/months.png" alt="Images per month"></td>

</tr>
</table>

**Near-duplicates: the same photo in validation (left) and in training (right).** These are the 12 closest pairs (dHash distance 0). By eye, all 12 are the same photo. This could make validation too easy, but I measured no such effect (table below).

<img width="1592" height="856" alt="ex_near_duplicates" src="https://github.com/user-attachments/assets/12e05b1b-70a3-4689-b4ed-6800e7764213" />


**Exact duplicates** (same file, byte for byte; 6 groups, 13 images, none crossing train and validation):

| image_id | split | species | observer | MD5 (first 8) |
|---|---|---|---|---|
| img_05894, img_09260 | train | *Leuconotopicus villosus* | 30845 | 09c40d74 |
| img_02742, img_07345 | val | *Corvus brachyrhynchos* | 20633 | 0ffa0b89 |
| **img_00241** | train | ***Cyanocitta cristata*** | 9476 | 1fdcccdf |
| **img_00750** | train | ***Poecile atricapillus*** | 9476 | 1fdcccdf |
| img_05680, img_07365 | train | *Cardinalis cardinalis* | 6140 | 613b1a49 |
| img_00735, img_07130, img_08637 | train | *Anas platyrhynchos* | 25532 | 8217bd90 |
| img_02575, img_06195 | train | *Spinus tristis* | 16901 | f75f094a |

The bold rows are the same file with two different species labels, so at least one label is wrong (not decided yet).

### How much does each problem change the results?

Measured on the old validation set (1,161 images). Command: `.venv\Scripts\python.exe v3\14_claims_and_data.py`.

| Problem | Size | Measured effect |
|---|---|---|
| Species-name synonyms | Specialist uses old names, such as *Accipiter cooperii* | Specialist 66.0% → 72.8%; "before" system 70.5% → 77.2%. Without the fix, the teammate's gain looks like 14.2 points instead of 7.5 |
| Observer in both splits | 625 of 1,161 val images | Teammate system 82.1% on new observers vs 84.7% on all of val (2.6 points lower). But the base VLM, which was never trained on this data, shows a similar gap (55.0% vs 47.8%), so the shared images may simply be easier. Leakage is possible, not proven |
| Near-duplicates of train images | 152 val images; 150 also share the observer | No inflation found: teammate VLM 81.6% on them vs 84.0% on the rest, −2.5 points [−9.4, +4.2] |
| Seasonal skew | 80% of images from April to July | No clear effect: teammate system 84.3% in April to July vs 86.0% in other months, −1.7 points [−7.4, +4.1] (229 images outside the season) |
| Balanced val, unbalanced app | Gulls are 40.7% of uploads | The largest effect: teammate system 84.7% plain vs 74.3% usage-weighted |
| Same photo counted twice in val | 1 pair | At most 1 image in 1,161 |
| Photos without a visible bird | At least 3 val_v2 images of American Herring Gull show only a nest or eggs (`img_00023`, `img_11138`, `img_05782`) | Not measured: found by eye in the error examples, not searched for systematically |

The fixes: `split.py` removes the observer overlap, `fuse.py` maps synonyms, and Section 7 reports usage-weighted numbers.

## 4. Step 2: a fair split

`split.py` builds an **observer-disjoint** split ([`data/split_v2.csv`](data/split_v2.csv)): no observer appears in both train and validation. Evaluation set: 536 images (`data/val_v2_ids.txt`), training set: 4,440 images used for v2. All numbers below are on these 536 images, unless the text says otherwise. Some species have few images here (minimum 6, median 21), so per-species numbers are noisy.

**The teammate's model on observers it never saw.** The 536 images come from observers with no photo in the teammate's training set:

| Teammate | Reported split (1,161 images) | New observers only (536 images) |
|---|---|---|
| VLM alone | 83.7% | 81.5% |
| Whole system, old rule | 84.7% | 82.1% |
| Whole system, weighted by app usage | 74.3% | 71.7% |

The numbers are 2 to 3 points lower. This does not prove leakage: the base model, never trained on this data, shows a similar gap (Section 3).

## 5. Step 3: why users saw more errors

**Short answer: both sides are partly right.** On a balanced validation set the new system is better. For the species people upload most, it is not clearly better, and it is worse for the American Herring Gull, 15% of all uploads. It also never says "not sure".

All numbers in this section: `.venv\Scripts\python.exe v3\14_claims_and_data.py`, result in `investigation/results/14_claims_and_data.txt`. 95% intervals resample observers (4,000 samples).

### Each claim of the teammate

| Claim in `teammate/notes.md` | Verdict | Evidence (old val, 1,161 images) |
|---|---|---|
| 1. VLM is 32 points better than the base model | **True** for the VLM alone, but not what users see | 83.7% vs 51.7%, +32.0 points [+28.8, +35.4]. As deployed, its wrong answers per upload went from 4.3% to 16.3%, because it no longer abstains |
| 2. Better calibrated (ECE 0.11 vs 0.38) | **Misleading** | ECE is 0.113, but the stated confidence is 0.95 on all 1,161 images, so it cannot separate right from wrong. The ignored `token_prob` can: ECE 0.016, and it ranks a right answer above a wrong one 91.6% of the time |
| 3. System improved by 7.9 points | **True on balanced data, not shown for wrong suggestions in the app** | Plain accuracy +7.5 points [+5.0, +10.1]. Weighted by app usage, accuracy is +6.0 [+0.8, +11.1], but wrong suggestions per upload change by −2.3 [−7.4, +2.9]: no clear change |
| 4. CLIP is the weakest, drop it | **Wrong decision** | With synonyms fixed, CLIP and the specialist are equal on plain accuracy (72.9% vs 72.8%). CLIP is weaker weighted by app usage (54.2% vs 64.9%), but removing it from the delivered rule costs 5.1 points of accuracy [−6.7, −3.5] |
| 5. No leakage | **Incomplete** | No observation is shared, but 625 of 1,161 val images come from observers that are also in train |

### Where the users are right

| American Herring Gull (47 images) | Before | After |
|---|---|---|
| Wrong suggestions | 42.6% | **61.7%** |

The new system calls 18 of these 47 gulls California Gull and 10 Ring-billed Gull. This alone adds 2.9 points of wrong suggestions over all app uploads. Ring-billed Gull improved by a similar amount (−2.6 points), so the total hides it. With about 47 images per species, single-species changes are noisy.

![Herring Gull errors](docs/figures/errors_teammate_herring_gull.png)

I cannot confirm from this data that wrong suggestions rose in total: there are no user reports to check, and the measured total change is unclear. A further visible change is that "not sure" disappeared (2.8% → 0% of images).

### What fixes it: the fusion rule together with the real confidence

Same teammate adapter, weighted by app usage:

| Setting | Accuracy | "Not sure" | Wrong per upload |
|---|---|---|---|
| Deployed: stated confidence, old rule | 74.3% | 0% | 25.7% |
| `token_prob` ≥ 0.99 as before, old rule | 69.6% | 4.0% | 26.3% |
| **`token_prob` inside the gated rule of `fuse.py`** | 65.6% | 22.4% | **12.1%** |

Restoring the old confidence setting alone does **not** help: when the VLM abstains, the old rule still answers with the specialist or CLIP. The gated rule does help, at the price of many more "not sure" answers.

![Calibration](docs/figures/fig2_calibration.png)

`token_prob` is honest: above 0.99 the answers are right 99% of the time or more, while below 0.5 only 22% to 35% are right (`val_v2`).

![Usage vs balanced](docs/figures/usage_vs_balanced.png)

## 6. Step 4: fine-tuning my VLM

- **Model:** Qwen3-VL-2B-Instruct, 4-bit QLoRA (r=16), language-model layers only, vision tower frozen. The weight files hold 2.13B parameters (1.72B language, 0.41B vision; `v3/models/count_params.py`). I read the 2B limit as the published model size, because the task itself names this model.
- **Data:** 4,440 images with more examples for the hard groups (gulls 360 per species, sparrows and woodpeckers 240, others 120) from `configs/per_class_v2.json`.
- **Training:** 555 optimizer steps, 1 epoch, 61 minutes. Mean loss 0.117 (steps 1 to 50) down to 0.050 (steps 451 to 550).
- **Target:** the species name only. Confidence comes from `token_prob`, not from the text.
- **Speed and memory (RTX 5060 Laptop, 8 GB):** p50 0.58 to 0.72 s per image at batch 8, peak 2.70 GiB allocated. This meets the 2 s limit. One image at a time takes 3.1 to 3.5 s, which does not.

![Training loss](docs/figures/fig6_training_loss.png)

| VLM alone (accuracy) | All (536) | Hard (193) | Gulls | Sparrows | Woodpeckers |
|---|---|---|---|---|---|
| v1 (unfinished, step 50) | 73.1% | 50.3% | 27.9% | 50.7% | 72.7% |
| Teammate | 81.5% | 61.7% | 57.4% | 68.7% | 65.9% |
| **v2 (mine)** | 81.2% | **64.2%** | **60.3%** | **74.6%** | 65.9% |

Command: `.venv\Scripts\python.exe investigation\06_compare_vlms.py` (see the warning in Section 10). "Hard" = the 193 images where CLIP and the specialist disagree, which is where the VLM decides the answer.

![Species and usage](docs/figures/fig3_species_usage.png)

### What do the training targets teach beyond the species?

Command: `.venv\Scripts\python.exe v3\16_training_targets.py`.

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

### Can v2 be improved? Prompt, learning rate, more data

I chose settings on a separate **dev set** (500 training images, 20 per species), so that `val_v2` was not used for the choice. VLM alone on dev:

| Experiment | Change | Accuracy | Clear difference? |
|---|---|---|---|
| Reference | 1,000 images, original prompt, lr 1e-4 | 74.4% | |
| Prompt | shorter prompt | 74.6% | no |
| Prompt | expert prompt | 74.2% | no |
| Learning rate | 5e-5 | 71.8% | no |
| Learning rate | 2e-4 | 75.0% | no |
| More data (v3) | 10,092 images | 87.4% | yes, +13.0 points [+9.6, +16.4] |

No prompt or learning rate was clearly better, so v3 kept the v2 settings and trained on all clean training images (10,092, against 4,440 for v2). The dev gain is against a 1,000-image adapter, not against v2. Some dev observers also appear in the v3 training list; on the 192 dev images without a shared observer the gain is the same (+13.0 points).

Then I compared v3 with v2 **once** on `val_v2`. The system numbers below use the previous thresholds (0.8 / 0.95). The rule was written before the result: ship v3 only if system accuracy is clearly higher and wrong per upload is not clearly higher.

| On val_v2 (536 images) | v2 | v3 | v3 − v2 [95% CI] |
|---|---|---|---|
| VLM alone, accuracy | 81.2% | 81.5% | +0.4 points [−1.7, +2.6] |
| System, accuracy (decides) | 71.3% | 71.3% | 0.0 [−1.3, +1.3] |
| System, coverage | 75.9% | 76.3% | +0.4 [−1.1, +1.9] |
| System, wrong per upload | 4.7% | 5.0% | +0.4 [0.0, +0.9] |

**Decision: ship v2.** About 2.3 times more training images gave no clear gain on any measure. The two adapters name the same species on 478 of the 536 images. v3 also meets the limits: p50 1.05 s per image at batch 8, peak 2.76 GiB. With the delivery thresholds (0.5 / 0.8) the conclusion is the same: usage-weighted accuracy v2 66.5%, v3 63.5% (v2 − v3 +2.9 points [−1.4, +8.3]), error when answering 17.4% and 18.1%, no clear difference. Dev and `val_v2` numbers must not be compared with each other. Commands: [`v3/README.md`](v3/README.md).

## 7. Step 5: the whole system and the thresholds

`fuse.py` counts a VLM vote when `token_prob ≥ t_vote` and lets the VLM answer alone when `token_prob ≥ t_solo`; otherwise CLIP and the specialist must agree.

**Delivery setting: t_vote 0.5, t_solo 0.8** (the defaults in `fuse.py`). The assignment scores the hidden test "the way the app is used", so I also weight each species by its app uploads. Gulls are 40.7% of uploads, which makes the system look much weaker than the plain numbers.

Results on 536 images (`val_v2`), 95% CI from a bootstrap within species (4,000 resamples). Command: `.venv\Scripts\python.exe v3\13_delivery_numbers.py`.

| VLM inside `fuse.py` | Accuracy | Coverage | Wrong per upload | Error when answering |
|---|---|---|---|---|
| **Usage-weighted** | | | | |
| **v2** | 66.5% [60.1, 72.5] | 80.4% | 14.0% | 17.4% [11.3, 23.4] |
| Teammate | 64.0% [57.8, 70.2] | 79.6% | 15.5% | 19.5% [13.1, 26.0] |
| **Every image counts the same** | | | | |
| **v2** | 77.2% [74.1, 80.4] | 83.8% | 6.5% | 7.8% [5.5, 10.1] |
| Teammate | 77.6% [74.4, 80.6] | 85.3% | 7.6% | 9.0% [6.6, 11.4] |

**I do not claim that v2 is a better VLM than the teammate's.** Inside this rule its usage-weighted accuracy is slightly higher (+2.4 points [+0.3, +5.1]), and wrong per upload and error when answering show no clear difference. At 0.7 / 0.8 the order was the opposite (−2.7 points [−7.4, −0.1]). The large gain for users comes from the fusion rule and the real confidence (`token_prob`), not from a better VLM: the teammate's VLM with the old rule is wrong 28.3% of the time when it answers (usage-weighted).

**Why ship v2 and not the teammate's adapter?** The two are close. v2 is trained on a split without shared observers, with fewer than half the images (4,440 against 9,987), writes answers about a third as long (33 against 105 characters), and does not produce field marks or a confidence that look like evidence but are not. The teammate's adapter with this rule is a valid alternative.

**Why 0.5 / 0.8?** On 358 separate images (not used to train v2, no observer shared with `val_v2`) the choice was 0.7 / 0.8. But these images contain only 6 gulls, and gulls are 40.7% of uploads. Nested cross-validation on `val_v2`, weighted by usage, chose a first threshold of 0.5 in 4 of 5 folds. I then moved from 0.7 to 0.5, because accuracy is part of the score. **I made this change after I had seen the `val_v2` results, so the numbers for 0.5 / 0.8 are optimistic.** The nested estimate, 63.3% accuracy and 18.4% error when answering, is the fairer expectation.

| Setting (v2) | Accuracy | Wrong per upload | Error when answering |
|---|---|---|---|
| 0.8 / 0.95 (first) | 53.2% | 9.4% | 15.0% |
| 0.7 / 0.8 (second) | 58.2% | 11.3% | 16.3% |
| **0.5 / 0.8 (delivery)** | 66.5% | 14.0% | 17.4% |
| Delivery − second | +8.3 points [+3.8, +14.0] | +2.7 [+0.2, +5.8] | +1.1 [−1.9, +4.7] |

Results on `val_v2`, usage-weighted. Differences are computed before rounding. This is a trade-off: more right answers, but also more wrong suggestions per upload. Commands: `.venv\Scripts\python.exe v3\10_smart_fusion.py`, `v3\11_usage_final.py` and `v3\13_delivery_numbers.py`.

**How optimistic are these numbers?** `val_v2` was used many times, including to choose the boosted species groups. The thresholds were changed twice, the last time after seeing these results. Compared with the nested estimate (63.3% and 18.4%), the reported accuracy is 3.2 points too high and the error 1.0 point too low. Nested cross-validation protects only the threshold choice; v2 itself was also shaped by `val_v2`.

**Tried and rejected:** a fusion rule using the CLIP and specialist scores (logistic regression). On the 358 images it was clearly worse than 0.8 / 0.95: accuracy −3.4 points [−6.1, −0.6].

![Rule grid v2](docs/figures/rule_grid_v2.png)

Utility (right − 2 × wrong, not usage-weighted) for every pair of thresholds on v2, in-sample. Tables: [`docs/tables/`](docs/tables/).

### Where the system loses accuracy

At the delivery setting, v2 is right more often than the system lets it answer:

| System outcome (536 images) | Images | VLM alone is right |
|---|---|---|
| Right answer | 414 | |
| "Not sure" | 87 | **31** |
| Wrong answer | 35 | 9 |

In 31 of the 87 "not sure" images the VLM had the right species, but its confidence was below the threshold.

A **guard** was also tested with the previous thresholds (0.8 / 0.95): when CLIP and the specialist agree but the VLM is confident about another species, answer "not sure". Wrong per upload fell from 4.7% to 3.5%, with no clear change in accuracy. It is **not** in `fuse.py`, because it was designed after looking at the errors on these same images. At 0.5 / 0.8, error when answering fell from 7.8% to 6.6%, with the same caution.

## 8. Step 6: where it still fails: gulls

The VLM alone gets 60.3% on gulls, and the whole system gets **50.0%** (68 images): 34 right, 19 "not sure", 15 wrong. CLIP and the specialist agree on a wrong gull in 10 of the 68 images.

The figure and the per-image table below were made with the previous thresholds (0.8 / 0.95: 24 right, 33 "not sure", 11 wrong).

![Gulls](docs/figures/fig4_gull_outcomes.png)

**Examples: the 8 wrong answers of the delivered system that weigh most in the app** (picked by rule, `v3/15_error_examples.py`). In 5 of the 8, CLIP and the specialist agree on the wrong species, so the VLM cannot change the answer. Over all 35 wrong answers on `val_v2`, this is the case in 22. Small or distant birds are common.

![Delivered system errors](docs/figures/errors_delivered_system.png)

Per-image table (true label, VLM answer and `token_prob`, CLIP, specialist, outcome): [`investigation/results/07_gulls.csv`](investigation/results/07_gulls.csv).

## 9. Limits and honesty

- v2 is **not proven better than the teammate's model** inside the system: the order depends on the threshold (Section 7).
- The thresholds were lowered after seeing `val_v2`, so the main numbers are optimistic (Section 7).
- Speed meets the 2 s limit only in batches of 8, not one image at a time.
- More training data did not help beyond v2: v2 and v3 are both wrong on 82 of the 536 images.
- v2 targets hold the species name only, so its answers have no `field_marks` or `confidence` text as in `schema.json`; `predict.py` writes `token_prob` as the confidence. I did not train my own adapter with field marks; the comparison in Section 6 uses the teammate's.
- The boosted groups were chosen by looking at the validation set, so v2 numbers are optimistic.
- Small groups (gulls 68 images, woodpeckers 44) move by several points by chance.
- The usage-weighted numbers read "scored the way the app is used" as weighting species by last year's uploads. The exact hidden-test scoring is not given.
- I checked only the 12 closest near-duplicate pairs by eye (all 12 are the same photo); the other 140 candidates are not reviewed, and 31 pairs have different species; the label conflict (`img_00241` / `img_00750`) is not resolved.
- Some photos show only a nest or eggs. I found 3 by chance and did not search all images.
- 94.8% of licensed images are CC-BY-NC; this is a legal limit for use.
- The teammate's numbers (83.7% and 84.7%) are on the old split with observer overlap and are not used for decisions.
- **A better component was found late and is not shipped:** BioCLIP-2 with nearest neighbours reaches 91.7% accuracy and 2.4% error when answering, against 65.0% and 18.0% for the shipped system (894 images, weighted by usage, nested cross-validation). It was picked from 295 operating points on the same images, and its speed in the full system is not measured. All experiments: [`EXPERIMENTS.md`](EXPERIMENTS.md).
- Other open VLMs of at most 2B parameters were not compared. Three adapters with 4,440 to 10,092 training images all reach 81% to 82%, so more of the same data is unlikely to help.

### What I would monitor after release

Expected values are the usage-weighted results on `val_v2`.

| Signal | Expected | Why |
|---|---|---|
| Share of "not sure", per week and per species | about 20% | A drop towards 0 is how the last regression looked |
| Wrong suggestions in a labelled random sample of uploads | about 14% of uploads, 17% to 18% of answers | The only direct check of what users see |
| Gull confusions (Ring-billed, Herring, California) | 15 of 68 gulls wrong | 41% of uploads and the weakest group |
| Errors where CLIP and the specialist agree on the wrong species (from the labelled sample) | 22 of 35 errors | The main cause of errors; shows when the guard is worth adding |
| `token_prob` against real accuracy | 97.9% right at 0.8 or more (VLM alone) | The thresholds depend on it |
| p50 and p90 latency, batch size | p50 0.6 to 0.7 s at batch 8 | One image at a time is over 2 s |
| Species mix by month | `app_uploads.csv` | The weighting assumes last year's mix |

### Not confirmed (not used as facts)

| Number | Why |
|---|---|
| That wrong suggestions rose in total after deployment | Reported by users; the usage-weighted change on val is unclear (−2.3 points [−7.4, +2.9]) |
| That observer overlap caused the higher accuracy | The untrained base model shows a similar gap |

The hidden-set dry run passes 8 of 8 checks with the delivery thresholds (`.venv\Scripts\python.exe v3\12_hidden_check.py`, result in `investigation/results/14_hidden_set_check.txt`). It tests that the pipeline runs without labels, not its accuracy.

## 10. Reproduce the numbers

All commands run from the project root on saved predictions, without the GPU, unless noted.

| Numbers | Command | Result file in `investigation/results/` |
|---|---|---|
| Delivered system, v2 against teammate and v3 (Sections 1, 7, 8) | `v3\13_delivery_numbers.py` | `14_delivery_numbers.txt` |
| Thresholds 0.7 / 0.8 against 0.8 / 0.95 and the deployed system (Sections 1, 7) | `v3\11_usage_final.py` (runs once) | `14_usage_final.txt` |
| Choice of thresholds on 358 images (Section 7) | `v3\10_smart_fusion.py` | `14_fusion_tuning.txt` |
| Data-audit counts (Section 3) | `v3\18_audit_counts.py` | `14_audit_counts.txt` |
| Claims and effect of data problems (Sections 3, 4, 5) | `v3\14_claims_and_data.py` | `14_claims_and_data.txt` |
| Training targets (Section 6) | `v3\16_training_targets.py` | `14_training_targets.txt` |
| Parameter count (Section 6) | `v3\models\count_params.py` | `14_model_params.json` |
| Error examples (Sections 5, 8) | `v3\15_error_examples.py` | `14_error_examples.csv` |
| VLM alone by group (Section 6) | `investigation\06_compare_vlms.py` | `06_compare_vlms.txt` |
| Training log of v2 (Section 6) | `investigation\02_check_training.py` | `02_check_training.txt` |
| Guard (Section 7) | `investigation\13_guard_thresholds.py` | `12_improvements.txt` |
| Prompt, learning rate, v3 (Section 6; GPU) | see `v3/README.md` | `13_dev_*.txt`, `14_final_eval.txt` |
| Speed and memory (Section 6; GPU) | `investigation\11_latency.py` | printed only |
| Hidden-set dry run (Section 9; GPU) | `v3\12_hidden_check.py` | `14_hidden_set_check.txt` |
| Final report PDF | `v3\17_build_report.py` | `docs/final/final_report.pdf` |

Run each with `.venv\Scripts\python.exe <script>`. **Warning:** `investigation\04`, `06` and `07` use the current defaults of `fuse.py`. Their saved whole-system results were made with 0.8 / 0.95; a new run overwrites them with 0.5 / 0.8. The VLM-alone numbers do not change.

## 11. Assignment checklist

| Task | Answer | README | Main script | Result in `investigation/results/` |
|---|---|---|---|---|
| 1. Users or numbers? | Done: both are partly right; every claim checked | Section 5 | `v3/14_claims_and_data.py` | `14_claims_and_data.txt` |
| 2. Make the data trustworthy | Done: effects measured, new split; label conflict (`img_00241` / `img_00750`) still undecided | Sections 3, 4 | `split.py`, `v3/18_audit_counts.py` | `14_audit_counts.txt`, `14_claims_and_data.txt` |
| 3. Fine-tune my own VLM | Done: v2 shipped, v3 compared, effect of extra targets measured with the teammate's adapter | Section 6 | `train.py`, `v3/16_training_targets.py` | `14_training_targets.txt`, `14_final_eval.txt` |
| 4. Decide | Done: three threshold settings compared; the last change was made after seeing `val_v2`, and the nested estimate is given next to it | Section 7 | `fuse.py`, `v3/10_smart_fusion.py`, `v3/13_delivery_numbers.py` | `14_fusion_tuning.txt`, `14_usage_final.txt`, `14_delivery_numbers.txt` |
| 5. Limits | Done: error examples and a monitoring plan | Sections 8, 9 | `v3/15_error_examples.py` | `14_error_examples.csv` |
