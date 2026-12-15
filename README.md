# CVCY-VLM4: auditing and fine-tuning a bird-species VLM

A bird-identification app combines three components: CLIP, a species specialist and a small VLM (Qwen3-VL-2B-Instruct). After the teammate fine-tuned the VLM, validation accuracy went up but **users saw more wrong suggestions**. This repo shows what went wrong, how the data was audited, how I fine-tuned my own VLM, and how the final system was chosen.

> Every number below comes from [`docs/NUMBERS.md`](docs/NUMBERS.md), which gives the file, date and command behind each one. Numbers that are not confirmed are listed in the section "Not confirmed" and are not used as facts.

## 1. The story in one table

| # | Step | What I found or did | Result |
|---|---|---|---|
| 1 | Data audit | Duplicates, near-duplicates, shared observers, seasonal skew, licences | [Section 3](#3-step-1-data-audit) |
| 2 | Fair split | Observer-disjoint split, 536 validation images | [Section 4](#4-step-2-a-fair-split) |
| 3 | Why users saw more errors | The teammate's model says "confidence 0.95" for every image, so it never abstains | 18.5% wrong per upload as deployed, 0.4% with the real confidence ([Section 5](#5-step-3-why-users-saw-more-errors)) |
| 4 | Fine-tune my own VLM | LoRA on Qwen3-VL-2B, 4,440 images, 555 steps | VLM alone 81.2% ([Section 6](#6-step-4-fine-tuning-my-vlm)) |
| 5 | Whole-system decision | Gated fusion rule, thresholds, confidence intervals | 71.3% accuracy, 4.7% wrong per upload ([Section 7](#7-step-5-the-whole-system-and-the-thresholds)) |
| 6 | Where it still fails | Gulls | 35.3% system accuracy on gulls ([Section 8](#8-step-6-where-it-still-fails-gulls)) |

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

GPU with 8 GB, model at most 2B parameters. From the project root:

```bash
uv run python split.py --out data/split_v2.csv
uv run python train.py --per-class configs/per_class_v2.json --out weights/adapter_v2
uv run python predict.py --images data/images --adapter weights/adapter_v2 --out out/vlm.jsonl
uv run python fuse.py --components components --vlm out/vlm.jsonl --out out/final.jsonl
```

- `predict.py` writes one VLM answer per image. **Always pass `--adapter weights/adapter_v2`**: the default is still the unfinished v1 adapter.
- `fuse.py` (root) is the file that runs on the hidden set. `fusion/fuse.py` is an older copy with a different rule; do not use it.
- Each output line is `{"image_id", "species"}`, with `"species": ""` meaning "not sure".

| Path | Content |
|---|---|
| `split.py`, `train.py`, `predict.py`, `fuse.py`, `my_vlm.py` | The pipeline |
| `data_issues.csv` | Data problems found (ids, issue, evidence) |
| `weights/adapter_v2/` | The adapter to use (finished). `weights/adapter/` (v1) is unfinished: kept for reference |
| `investigation/` | Scripts `01` to `08` and their results in `investigation/results/` |
| `docs/NUMBERS.md` | All final numbers with their sources |
| `docs/INDEX.md` | Problem → number → technique → files |
| `docs/TASKS.md` | The assignment tasks and their status |
| `docs/figures/`, `docs/tables/` | Figures and tables used below |
| `report/`, `docs/details/` | Reports and the data-audit log (`steps.md`) |
| `PROGRESS.md` | Full order of work and open items |

## 3. Step 1: data audit

I checked the 11,148 images (25 species) for anything that would make validation misleading. Full log: [`report/steps.md`](report/steps.md); table: [`docs/tables/issues_summary.csv`](docs/tables/issues_summary.csv).

| Problem | What I found | Technique |
|---|---|---|
| Exact duplicates | 6 MD5 groups, 13 images. One group has two different species labels (`img_00241`, `img_00750`): at least one label is wrong | MD5 hash of every file |
| Near-duplicates | 152 validation images have a training image at dHash distance ≤ 4; 31 pairs have a different species | dHash (9x8 grayscale), Hamming ≤ 4 |
| Observer overlap (leakage) | 625 of 1,161 old validation images share an observer with the training set | Count observers in both splits |
| Seasonal skew | About 80% of images are from April to July | Count by month |
| Licences | 4,808 of 5,073 attribution rows are CC-BY-NC (94.8%) | Count the licence column |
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

**Near-duplicates: the same photo in validation (left) and in training (right).** These are the 12 closest pairs (dHash distance 0). By eye, all 12 are the same photo, so validation is partly a test the model has already seen.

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

The teammate's VLM scores 0.856 on validation images whose observer also appears in training, against 0.815 on the clean split ([`docs/tables/leakage.csv`](docs/tables/leakage.csv)).

## 4. Step 2: a fair split

`split.py` builds an **observer-disjoint** split ([`data/split_v2.csv`](data/split_v2.csv)): no observer appears in both train and validation. Evaluation set: 536 images (`data/val_v2_ids.txt`), training set: 4,440 images used for v2. All numbers below are on these 536 images.

## 5. Step 3: why users saw more errors

The teammate's model writes `"confidence": 0.95` for every image (1 distinct value on 536 images). The deployed rule "abstain below 0.9" therefore never fires.

| Teammate VLM alone | Answered | Accuracy | Wrong per upload |
|---|---|---|---|
| Deployed: stated confidence, abstain below 0.9 | 100% | 81.5% | **18.5%** |
| Real confidence (`token_prob`), abstain below 0.99 | 41.0% | 40.7% | **0.4%** |

![Regression](docs/figures/fig5_regression.png)

`token_prob` (the probability of the answer tokens) is honest: above 0.99 the answers are right 99% of the time or more, while below 0.5 only 22% to 35% are right.

![Calibration](docs/figures/fig2_calibration.png)

![Reliability of token_prob](docs/figures/token_prob_reliability.png)

**Which species got worse?** On the old validation set, the production system changed accuracy per species (weighted by how often the app sees that species). American Herring Gull is the only large loss, about 1.9 points of all uploads; Ring-billed Gull, Downy Woodpecker and others gained. Each species has only about 46 validation images, so single-species changes are noisy ([`docs/tables/per_species_regression.csv`](docs/tables/per_species_regression.csv)).

![Per-species change](docs/figures/per_species_weighted_delta.png)

**Components and fusion on the old validation set (1,161 images)**, including the effect of fixing species-name synonyms (the effect size is not confirmed, see Section 9):

![Systems on old val](docs/figures/systems_old_val.png)

Accuracy on a balanced validation set also hides what users see, because the app's uploads are not balanced ([`app_uploads.csv`](app_uploads.csv)):

![Usage vs balanced](docs/figures/usage_vs_balanced.png)

## 6. Step 4: fine-tuning my VLM

- **Model:** Qwen3-VL-2B-Instruct, 4-bit QLoRA (r=16), language-model layers only, vision tower frozen. Fits the 8 GB / 2B limits by design; **memory and latency are not measured yet**.
- **Data:** 4,440 images with more examples for the hard groups (gulls 360 per species, sparrows and woodpeckers 240, others 120) from `configs/per_class_v2.json`.
- **Training:** 555 optimizer steps, 1 epoch, 61 minutes. Mean loss 0.117 (steps 1 to 50) down to 0.050 (steps 451 to 550).
- **Target:** the species name only. Confidence comes from `token_prob`, not from the text.

![Training loss](docs/figures/fig6_training_loss.png)

| VLM alone (accuracy) | All (536) | Hard (193) | Gulls | Sparrows | Woodpeckers |
|---|---|---|---|---|---|
| v1 (unfinished, step 50) | 73.1% | 50.3% | 27.9% | 50.7% | 72.7% |
| Teammate | 81.5% | 61.7% | 57.4% | 68.7% | 65.9% |
| **v2 (mine)** | 81.2% | **64.2%** | **60.3%** | **74.6%** | 65.9% |

"Hard" = the 193 images where CLIP and the specialist disagree, which is where the VLM decides the answer.

![Species and usage](docs/figures/fig3_species_usage.png)

## 7. Step 5: the whole system and the thresholds

`fuse.py` counts a VLM vote when `token_prob ≥ t_vote` and lets the VLM answer alone when `token_prob ≥ t_solo`; otherwise CLIP and the specialist must agree.

**Delivery setting: t_vote 0.8, t_solo 0.95** (the defaults in `fuse.py`):

| System | Accuracy | Coverage | Wrong per upload | Error when answering |
|---|---|---|---|---|
| **v2** | 71.3% | 75.9% | **4.7%** | 6.1% |
| Teammate | 71.5% | 76.9% | 5.4% | 7.0% |
| v1 | 68.1% | 72.8% | 4.7% | 6.4% |

Paired bootstrap over images (4,000 resamples, 95% CI): v2 − v1 accuracy +3.2 points [+1.5, +4.9]; v2 − teammate accuracy −0.2 [−1.5, +1.1]; v2 − teammate wrong per upload −0.7 [−1.5, −0.2].

**Why 0.8 / 0.95?** Users complained about wrong suggestions, so I chose the setting with fewer wrong answers. This is a **product decision, not a statistical one.** Nested cross-validation over 5 observer-grouped folds would pick 0.5 / 0.8 instead:

| System (nested CV, 0.5 / 0.8) | Accuracy | Wrong per upload |
|---|---|---|
| v2 | 76.9% | 6.5% |
| Teammate | 77.4% | 7.6% |
| v1 | 68.8% | 6.5% |

![Nested CV](docs/figures/fig1_systems_nested.png)

The trade-off: 0.5 / 0.8 gives 5.6 points more accuracy and 1.8 points more wrong suggestions per upload. Because I used the same 536 images to choose the boosted species groups and λ, these numbers are **optimistic and not evidence for the hidden set.** Utility (right − 2 × wrong) for every pair of thresholds on v2, in-sample (the bright cell is 0.5 / 0.8):

![Rule grid v2](docs/figures/rule_grid_v2.png)

Grids for the other VLMs: [`rule_grid_teammate.png`](docs/figures/rule_grid_teammate.png), [`rule_grid_mine.png`](docs/figures/rule_grid_mine.png); tables: [`docs/tables/`](docs/tables/).

## 8. Step 6: where it still fails: gulls

The VLM alone gets 60.3% on gulls, but the whole system gets **35.3%** (68 images): 24 right, 33 "not sure", 11 wrong. CLIP and the specialist agree on a wrong gull in 10 of the 68 images.

![Gulls](docs/figures/fig4_gull_outcomes.png)

Per-image table (true label, VLM answer and `token_prob`, CLIP, specialist, outcome): [`investigation/results/07_gulls.csv`](investigation/results/07_gulls.csv).

## 9. Limits and honesty

- v2 is **not clearly better than the teammate's model** on the whole-system numbers (confidence intervals include 0 for accuracy).
- v2 targets teach the species name only. Targets with field marks or a stated confidence were **not trained or tested**.
- The boosted groups were chosen by looking at the validation set, so v2 numbers are optimistic.
- Small groups (gulls 68 images, woodpeckers 44) move by several points by chance.
- The usage-weighted numbers assume the hidden test follows the app's uploads, which the task does not say.
- I checked only the 12 closest near-duplicate pairs by eye (all 12 are the same photo); the other 140 candidates are not reviewed, and 31 pairs have different species; the label conflict (`img_00241` / `img_00750`) is not resolved.
- The seasonal-skew effect on accuracy was not measured.
- 94.8% of licensed images are CC-BY-NC; this is a legal limit for use.
- The teammate's numbers (83.7% and 84.7%) are on the old split with observer overlap and are not used for decisions.

### Not confirmed (not used as facts)

| Number | Why |
|---|---|
| p50 latency under 2 s per image, and 8 GB GPU memory | Not measured yet |
| ECE 0.11 (teammate) and 0.38 (base) | Only in the teammate's notes |
| "About 4 points" effect of observer overlap; synonym effect (66.0 → 72.8) | In `report/steps.md`, not re-checked |
| Hidden-set dry run | 8 of 8 checks pass, but it ran with the old 0.5 / 0.8 default and must be repeated with 0.8 / 0.95 |

## 10. Assignment checklist

Details in [`docs/TASKS.md`](docs/TASKS.md).

| Task | Status |
|---|---|
| 1. Users or numbers? (regression) | Partial: evidence in Section 5; example images missing |
| 2. Make the data trustworthy | Partial: effect measured for observer overlap only |
| 3. Fine-tune my own VLM | Partial: v2 trained and measured; extra training targets not done |
| 4. Decide (components, rule, thresholds) | Partial: delivery thresholds are a product choice |
| 5. Limits | Partial: gull counts shown; example images missing |
