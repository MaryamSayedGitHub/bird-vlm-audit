# Bird-species VLM: what went wrong, and what to ship

Task CVCY-VLM4. Maryam Sayed, December 2026. Every number can be reproduced with the commands in Section 7.

## Summary

- **Recommendation:** ship CLIP, the specialist and my fine-tuned VLM (v2), combined by the gated rule in `fuse.py` with thresholds 0.5 and 0.8. The VLM's confidence is the probability of its answer tokens (`token_prob`), not a number it writes.
- **Users or numbers?** Both are partly right. The teammate's system is better on balanced data. For the species people upload most it is not clearly better, and it is worse for the American Herring Gull, 15% of uploads. It also never says "not sure".
- **The gain comes from the rule, not from a better VLM.** My VLM alone is about as accurate as the teammate's, and which one is slightly better inside the new rule depends on the threshold (Section 4).
- **Next step:** BioCLIP-2, found late, looks much better than the whole shipped system (Section 6). It needs a test on new photos first.
- **The price** is more "not sure" answers, and so a lower accuracy.

| System, weighted by app usage | Accuracy | "Not sure" | Error when answering |
|---|---|---|---|
| Deployed: teammate's VLM, old rule | 71.7% [65.5, 77.8] | 0% | 28.3% [22.2, 34.5] |
| **Recommended: v2, `fuse.py`** | 66.5% [60.1, 72.5] | 19.6% | **17.4%** [11.3, 23.4] |

The thresholds were lowered after I had seen results on these images. A fairer estimate, from nested cross-validation, is 63.3% accuracy and 18.4% error when answering (Section 4).

How to read the numbers. Results are on `val_v2`: 536 images from observers that none of the compared adapters saw in training, unless stated otherwise. Brackets are 95% bootstrap intervals. "Weighted by app usage" gives each species the weight of its uploads in `app_uploads.csv`, because the hidden test is scored the way the app is used; gulls are 40.7% of uploads. A "not sure" counts as not right in accuracy. "Wrong per upload" is the share of all images that get a wrong species. "Clear" means that the interval of the difference excludes 0.

## 1. Users or numbers?

Checked on the teammate's own validation set (1,161 images). Intervals resample observers.

| Claim in the notes | Verdict | Evidence |
|---|---|---|
| 1. VLM 32 points better than the base model | True, for the VLM alone | 83.7% vs 51.7%, +32.0 [+28.8, +35.4]. But as deployed, its wrong answers per upload rose from 4.3% to 16.3%, because it no longer abstains |
| 2. Better calibrated, ECE 0.11 vs 0.38 | Misleading | The ECE is 0.113, but the stated confidence is 0.95 on all 1,161 images, so it cannot separate right from wrong. The unused `token_prob` ranks a right answer above a wrong one 91.6% of the time |
| 3. System 7.9 points better | True on balanced data only | Accuracy +7.5 [+5.0, +10.1]. Weighted by usage, wrong suggestions per upload change by −2.3 [−7.4, +2.9]: no clear change |
| 4. CLIP is the weakest, drop it | Wrong decision | CLIP equals the specialist once synonyms are fixed (72.9% vs 72.8%). It is weaker weighted by usage (54.2% vs 64.9%), but removing it from the new rule costs 5.1 points of accuracy [3.5, 6.7] |
| 5. No leakage | Incomplete | No observation is shared, but 625 of 1,161 images come from observers who are also in train |

**Where the users are right.** Wrong suggestions for the American Herring Gull rose from 42.6% to 61.7% (47 images). The new system calls 18 of the 47 California Gull and 10 Ring-billed Gull. This adds 2.9 points of wrong suggestions over all uploads. Ring-billed Gull improved by a similar amount, which hides it in the total. I cannot confirm that wrong suggestions rose in total: there are no user reports to check.

![Figure 1. American Herring Gulls that the deployed system gets wrong (8 of 15 on val_v2, lowest token_prob first). The VLM states confidence 0.95 for each. The first three photos show only a nest or eggs.](../figures/errors_teammate_herring_gull.png)

**What fixes it.** The same teammate adapter, weighted by usage, on the same 1,161 images:

| Setting | Accuracy | "Not sure" | Wrong per upload |
|---|---|---|---|
| Deployed: stated confidence, old rule | 74.3% | 0% | 25.7% |
| `token_prob` at least 0.99, as before the change, old rule | 69.6% | 4.0% | 26.3% |
| `token_prob` inside the gated rule | 65.6% | 22.4% | **12.1%** |

Going back to the old confidence setting does not help: when the VLM abstains, the old rule still answers with the specialist or CLIP. The confidence and the rule must change together.

## 2. Data problems and their effect

Affected ids are in `data_issues.csv`. The effect is measured on the original validation set.

| Problem | Size | Measured effect |
|---|---|---|
| Balanced validation, unbalanced app | Gulls are 40.7% of uploads | The largest: deployed system 84.7% plain, 74.3% weighted by usage |
| Synonyms | The specialist writes old names on 120 images | Specialist 66.0% → 72.8% when fixed. Unfixed, the teammate's system gain looks like 14.2 points instead of 7.5 |
| Same observer in train and val | 625 images | Deployed system 82.1% on new observers, 84.7% on all. But the untrained base model shows a similar gap (47.8% vs 55.0%), so leakage is possible, not proven |
| Near-duplicates of train images | 152 images | No inflation found: teammate's VLM −2.5 points on them [−9.4, +4.2] |
| Seasonal skew | 80% from April to July | No clear effect: April to July minus other months −1.7 points [−7.4, +4.1] |
| One file with two species | 1 pair, both in train | Too small to measure; both removed for v3 only |
| No bird in the photo | At least 3 images | Not measured; seen by eye, not searched for |

**Fixes.** `split.py` builds a split with no shared observer and drops two near-duplicate training images. `fuse.py` maps synonyms to official names. All main results are weighted by usage.

**Teammate's results on observers never seen in training:** VLM alone 83.7% → 81.5%; system 84.7% → 82.1%; system weighted by usage 74.3% → 71.7%.

## 3. My fine-tuned VLM

**Training.** Qwen3-VL-2B-Instruct in 4-bit with LoRA (rank 16, alpha 32, dropout 0.05) on the language layers; learning rate 1e-4, 1 epoch, 555 steps, 61 minutes. The 4,440 images favour the groups that CLIP and the specialist confuse: 360 per gull species, 240 per sparrow and woodpecker species, 120 for the others.

**Why this serves the system.** The VLM matters most when CLIP and the specialist do not agree (193 images). There v2 is right on 64.2%, the teammate's VLM on 61.7%. On these images, when v2 has `token_prob` of at least 0.8, it is right 94.4% of the time, against 89.3%. I did not test whether these two differences are clear.

**What the targets teach.** My target is only `{"species": "..."}`. The teammate's target adds a confidence of 0.95 and field marks.

| VLM alone | Target | Images | Accuracy | Ranks right above wrong |
|---|---|---|---|---|
| Teammate | species, confidence, marks | 9,987 | 81.5% | 91.7% |
| v3 (Section 6) | species | 10,092 | 81.5% | 92.0% |
| **v2** | species | 4,440 | 81.2% | 91.5% |

- **The extra targets gave no measurable gain.** Teammate and v3 use the same base model and LoRA settings and a similar number of images: accuracy differs by 0.0 points [−1.7, +1.5].
- **The field marks are recited, not seen.** In all 536 answers they are the fixed list of the predicted species, also when the species is wrong, and also for photos without a bird ("dark eye" for a nest with eggs).
- **Beyond the label, the species-only target teaches** one official name in valid JSON and a probability the system can trust. At `token_prob` of at least 0.8, v2 is right 97.9% of the time (340 images). On the three photos without a bird it is 0.22 to 0.35, so the VLM casts no vote.

This is not a controlled test, because the two adapters saw different image lists. I did not train an adapter with field marks written for each photo.

**Constraints.** The weight files hold 2.13B parameters: 1.72B language, 0.41B vision. I read the limit of 2B as the published model size, because the task itself names this model. RTX 5060 Laptop, 8 GB: p50 0.58 to 0.72 s per image at batch 8 (two runs), peak 2.70 GiB allocated. One image at a time takes 3.1 to 3.5 s, so the 2 s limit holds only with batches.

## 4. What to ship

**Rule.** The VLM counts as a vote when `token_prob` is at least 0.5. Two equal votes give the answer. Without agreement, the VLM answers alone at 0.8 or more. Otherwise the output is "not sure".

**How the thresholds were chosen.** On 358 separate images (not used to train v2, no observer shared with `val_v2`) the choice was 0.7 / 0.8. But these images contain only 6 gulls, and gulls are 40.7% of uploads. Nested cross-validation on `val_v2`, weighted by usage, chose a first threshold of 0.5 in 4 of 5 folds. I then moved from 0.7 to 0.5, because accuracy is part of the score. **I made this change after I had seen the `val_v2` results, so the numbers for 0.5 / 0.8 are optimistic.** The nested estimate, 63.3% accuracy and 18.4% error when answering, is the fairer expectation.

| v2 with `fuse.py` | Accuracy | Wrong per upload | Error when answering |
|---|---|---|---|
| 0.8 / 0.95 (first) | 53.2% | 9.4% | 15.0% |
| 0.7 / 0.8 (second) | 58.2% | 11.3% | 16.3% |
| **0.5 / 0.8 (shipped)** | 66.5% | 14.0% | 17.4% |
| Shipped − second, points | +8.3 [+3.8, +14.0] | +2.7 [+0.2, +5.8] | +1.1 [−1.9, +4.7] |

All rows are on `val_v2`, weighted by usage. This is a trade-off, not a free gain: more right answers, and also more wrong ones per upload.

**Which VLM.** In the same rule, weighted by usage, v2 is slightly more accurate than the teammate's VLM: +2.4 points [+0.3, +5.1]. The error when answering is not clearly different (17.4% vs 19.5%). At 0.7 / 0.8 the order was the opposite (−2.7 [−7.4, −0.1]), so I do not claim that v2 is the better VLM. I recommend v2 because it was trained on a clean split with fewer than half the images, writes answers about a third as long, and does not output marks or a confidence that look like evidence. The teammate's adapter in the new rule is a valid alternative.

Without weighting, v2 in the system has 77.2% accuracy [74.1, 80.4], 6.5% wrong per upload and 7.8% error when answering.

**How optimistic are these numbers?**

- I looked at `val_v2` many times, also to choose the species that get more training images. This favours v2.
- I changed the thresholds twice, the last time after seeing `val_v2`. Compared with the nested estimate, the reported accuracy is 3.2 points too high and the error 1.0 point too low.
- The nested estimate protects only the threshold choice. v2 itself was also shaped by `val_v2`.

## 5. Limits and monitoring

**Gulls.** 34 of 68 right, 19 "not sure", 15 wrong. **Wrong agreement.** In 22 of the 35 errors on `val_v2`, CLIP and the specialist agree on the wrong species, so the VLM cannot change the answer. **Small or distant birds** are common among the errors. **Too careful.** In 31 of the 87 "not sure" images the VLM alone was right.

![Figure 2. The 8 errors of the recommended system with the highest usage weight (of 35 on val_v2). In 5 of them CLIP and the specialist agree on the wrong species.](../figures/errors_delivered_system.png)

Other limits: 94.8% of the rows in the licence file are CC-BY-NC, which matters for commercial use. Species have 6 to 32 images in `val_v2`, so single-species numbers are noisy. Weighting by uploads is my reading of "the way the app is used".

| Monitor after release | Expected (val_v2, by usage) | Why |
|---|---|---|
| Share of "not sure", by species and week | about 20% | It fell to 0 in the last regression |
| Wrong answers in a labelled random sample | about 17% to 18% of answers | The only direct check of what users see |
| Confusions between the three gulls | 15 of 68 gulls wrong | Weakest group, 41% of uploads |
| Accuracy at `token_prob` of at least 0.8 | 97.9% (VLM alone, not weighted) | The thresholds depend on it |
| p50 latency and batch size | 0.6 to 0.7 s at batch 8 | Too slow without batches |

## 6. What did not work

| Experiment | Result |
|---|---|
| Shorter prompt, expert prompt (1,000 training images, 500 dev images) | +0.2 [−2.2, +2.4] and −0.2 [−2.4, +2.0] points: no clear difference |
| Learning rate 5e-5, 2e-4 (same setup) | −2.6 [−5.2, 0.0] and +0.6 [−2.0, +3.2]: no clear difference |
| v3: 10,092 training images instead of 4,440 | VLM alone +0.4 [−1.7, +2.6]; system (0.8 / 0.95) 0.0 [−1.3, +1.3]. Not shipped |
| Fusion with the scores of all three components (logistic regression) | Accuracy −3.4 [−6.1, −0.6] against 0.8 / 0.95 on the 358 images: clearly worse |
| Guard: "not sure" when the VLM confidently contradicts CLIP and the specialist | Wrong per upload −1.1 [−2.2, −0.4] at 0.8 / 0.95. Designed on the same errors it is tested on, so not shipped |

**A late result: a better component, not shipped yet.** In a last round I compared 42 fusion methods at 295 operating points on 894 images (`val_v2` and the 358), with nested cross-validation grouped by observer. All are listed in `EXPERIMENTS.md`, also those that failed. The clear winner is BioCLIP-2, an open image model for living things, used frozen: each photo gets the species of its 20 most similar training photos.

| Same 894 images, weighted by usage | Accuracy | Error when answering |
|---|---|---|
| Shipped: v2, `fuse.py` | 65.0% [58.6, 72.7] | 18.0% [11.0, 24.4] |
| Shipped components, calibrated, with DINOv2 | 77.8% [72.3, 84.2] | 12.0% [6.7, 17.4] |
| BioCLIP-2 alone, nearest neighbours | **91.7%** [88.3, 95.0] | **2.4%** [1.1, 4.0] |

- **Could it know these photos?** Its training data ends in May 2024 and it was published in May 2025. On the 760 photos dated June 2025 or later it is still right on 94.1% (not weighted, always answering), against 83.9% for v2.
- **The VLM adds no clear gain to it.** This is a finding against my own component.
- **Why it is not in this delivery:** the point was picked from 295 on the same images, so it is optimistic; its speed and memory inside the full system are not measured; and it changes the role of the VLM. It is my first recommendation for the next release, after a test on new photos.

Other open VLMs of at most 2B parameters were not compared.

## 7. Reproduce

Run from the project root. On Windows, replace `uv run python` with `.venv\Scripts\python.exe`.

```
uv run python split.py --near-dups near_dups.csv --out data/split_v2.csv
uv run python train.py --per-class configs/per_class_v2.json --out weights/adapter_v2
uv run python predict.py --images DIR --out vlm.jsonl
uv run python fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl
```

| Section | Script | Result in `investigation/results/` |
|---|---|---|
| Summary, 4, 5 | `v3/13_delivery_numbers.py`, `v3/11_usage_final.py` | `14_delivery_numbers.txt`, `14_usage_final.txt` |
| 1, 2 | `v3/14_claims_and_data.py` | `14_claims_and_data.txt` |
| 2 (sizes) | `v3/18_audit_counts.py` | `14_audit_counts.txt` |
| 3 | `v3/16_training_targets.py`, `v3/models/count_params.py`, `investigation/03`, `06`, `11` | `14_training_targets.txt`, `14_model_params.json`, `03_*.txt`, `06_*.txt` |
| 6 (late result) | `v3/20_embed.py`, `21_fusion_lab.py`, `22_vlm_scores.py`, `24_backbone_checks.py` | `15_fusion_lab.csv`, `15_backbone_checks.txt` |
| 4 (tuning), 6 | `v3/10_smart_fusion.py`, commands in `v3/README.md` | `14_fusion_tuning.txt`, `13_dev_*.txt`, `14_final_eval.txt`, `12_improvements.txt` |
| Figures | `v3/15_error_examples.py` | `14_error_examples.csv` |

A dry run on a fake hidden set without labels passes 8 of 8 checks (`v3/12_hidden_check.py`).
