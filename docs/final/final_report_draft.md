# CVCY-VLM4: bird species fine-tune, final report (draft)

Status: DRAFT, phase 3 (v3 experiments added). Every number is from `docs/NUMBERS.md`. Target length: at most 8 pages.

## 1. Task and what was checked

Five parts of the assignment: (1) check the teammate's claims, (2) make the data trustworthy, (3) fine-tune a VLM for the system and explain its training targets, (4) choose what to ship with honest thresholds, (5) describe limits and monitoring. Constraints: VLM at most 2B parameters (Qwen3-VL-2B-Instruct), 8 GB GPU, p50 under 2 s per image, the VLM sees only the image.

## 2. Users or numbers?

Both are partly right. The new system is better on balanced data, but not clearly better on wrong suggestions once species are weighted by app usage, and it is worse for the American Herring Gull (15% of uploads): wrong suggestions 42.6% → 61.7% (47 images). It also never says "not sure".

| Claim in `teammate/notes.md` | Verdict | Evidence (old val, 1,161 images) |
|---|---|---|
| 1. VLM is 32 points better than the base model | **True** for the VLM alone, but not what users see | 83.7% vs 51.7%, +32.0 points [+28.8, +35.4]. As deployed, its wrong answers per upload went from 4.3% to 16.3%, because it no longer abstains |
| 2. Better calibrated (ECE 0.11 vs 0.38) | **Misleading** | ECE is 0.113, but the stated confidence is 0.95 on all 1,161 images, so it cannot separate right from wrong. The ignored `token_prob` can: ECE 0.016, and it ranks a right answer above a wrong one 91.6% of the time |
| 3. System improved by 7.9 points | **True on balanced data, not shown for wrong suggestions in the app** | Plain accuracy +7.5 points [+5.0, +10.1]. Weighted by app usage, accuracy is +6.0 [+0.8, +11.1], but wrong suggestions per upload change by −2.3 [−7.4, +2.9]: no clear change |
| 4. CLIP is the weakest, drop it | **Wrong decision** | With synonyms fixed, CLIP and the specialist are equal on plain accuracy (72.9% vs 72.8%). CLIP is weaker weighted by app usage (54.2% vs 64.9%), but removing it from the delivered rule costs 7.2 points of accuracy [−9.2, −5.4] |
| 5. No leakage | **Incomplete** | No observation is shared, but 625 of 1,161 val images come from observers that are also in train |

Changing only the confidence back to `token_prob` ≥ 0.99 does not help (usage-weighted wrong per upload 26.3% vs 25.7%), because the old rule still answers with the specialist or CLIP. The gated rule with `token_prob` does: 7.8%, at the price of 32.6% "not sure".

![Herring Gull errors](../figures/errors_teammate_herring_gull.png)

## 3. Data problems and their effect

Affected ids are in `data_issues.csv`.

| Problem | Size | Measured effect |
|---|---|---|
| Species-name synonyms | Specialist uses old names, such as *Accipiter cooperii* | Specialist 66.0% → 72.8%; "before" system 70.5% → 77.2%. Without the fix, the teammate's gain looks like 14.2 points instead of 7.5 |
| Observer in both splits | 625 of 1,161 val images | Teammate system 82.1% on new observers vs 84.7% on all of val (2.6 points lower). But the base VLM, which was never trained on this data, shows a similar gap (55.0% vs 47.8%), so the shared images may simply be easier. Leakage is possible, not proven |
| Near-duplicates of train images | 152 val images; 150 also share the observer | No inflation found: teammate VLM 81.6% on them vs 84.0% on the rest, −2.5 points [−9.4, +4.2] |
| Seasonal skew | 80% of images from April to July | No clear effect: teammate system 84.3% in April to July vs 86.0% in other months, −1.7 points [−7.4, +4.1] (229 images outside the season) |
| Balanced val, unbalanced app | Gulls are 40.7% of uploads | The largest effect: teammate system 84.7% plain vs 74.3% usage-weighted |
| Same photo counted twice in val | 1 pair | At most 1 image in 1,161 |
| Photos without a visible bird | At least 3 val_v2 images of American Herring Gull show only a nest or eggs (`img_00023`, `img_11138`, `img_05782`) | Not measured: found by eye in the error examples, not searched for systematically |

Fixes: observer-disjoint split (`split.py`, val 536 images), synonym mapping in `fuse.py`, usage-weighted reporting. Open: the label conflict (img_00241 / img_00750), and only the 12 closest near-duplicate pairs were reviewed by eye.

## 4. Training target

The model is trained to output the species name only, as JSON: `{"species": "..."}` (`train.py`, line 138). The teammate's target also contained a fixed confidence (0.95) and field marks. Confidence is not trained: it comes from the probability of the species tokens (`token_prob`). A fixed confidence in the target teaches the model a number that carries no information.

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

Training: LoRA, rank 16, alpha 32, dropout 0.05, learning rate 1e-4, gradient accumulation 8, 555 steps. Per-class sample counts (`configs/per_class_v2.json`): gulls (Ring-billed, American Herring, California) 360 each, six hard species 240 each, other species 120.

## 5. Results

Delivery setting (t_vote 0.7, t_solo 0.8), val 536 images. "Usage-weighted" gives each species the weight of its app uploads (gulls 40.7%):

| VLM inside `fuse.py` | Accuracy | Coverage | Wrong per upload | Error when answering |
|---|---|---|---|---|
| **Usage-weighted** | | | | |
| **v2** | 58.2% [50.8, 65.2] | 69.5% | 11.3% | 16.3% [10.0, 23.0] |
| Teammate | 60.8% [54.7, 67.0] | 72.2% | 11.3% | 15.7% [9.6, 22.1] |
| **Every image counts the same** | | | | |
| **v2** | 73.1% [69.8, 76.3] | 78.7% | 5.6% | 7.1% [4.8, 9.4] |
| Teammate | 74.3% [71.1, 77.2] | 80.0% | 5.8% | 7.2% [5.0, 9.6] |

v2 is not better than the teammate's VLM inside this rule: usage-weighted accuracy −2.7 points [−7.4, −0.1], no clear difference in wrong per upload or error when answering. The teammate's VLM with the old fusion rule is wrong 28.3% of the time when it answers (usage-weighted), so the gain for users comes from the rule and `token_prob`, not from a better VLM.

### Can the adapter be improved?

Settings were chosen on a separate dev set (500 training images, 20 per species), not on val. VLM alone on dev:

| Experiment | Change | Accuracy | Clear difference? |
|---|---|---|---|
| Reference | 1,000 images, original prompt, lr 1e-4 | 74.4% | |
| Prompt | shorter prompt | 74.6% | no |
| Prompt | expert prompt | 74.2% | no |
| Learning rate | 5e-5 | 71.8% | no |
| Learning rate | 2e-4 | 75.0% | no |
| More data (v3) | 10,092 images | 87.4% | yes, +13.0 points [+9.6, +16.4] |

No prompt or learning rate was clearly better, so v3 used the v2 settings with all clean training images (10,092, against 4,440 for v2). Some dev observers also appear in the v3 training list; on the 192 dev images without a shared observer the gain is the same (+13.0 points). This gain is against a 1,000-image adapter, not against v2.

v3 was then compared with v2 once on val (paired bootstrap, 4,000 resamples). The system numbers use the previous thresholds (0.8 / 0.95). The rule was fixed before the result: ship v3 only if system accuracy is clearly higher and wrong per upload is not clearly higher.

| On val_v2 (536 images) | v2 | v3 | v3 − v2 [95% CI] |
|---|---|---|---|
| VLM alone, accuracy | 81.2% | 81.5% | +0.4 points [−1.7, +2.6] |
| System, accuracy (decides) | 71.3% | 71.3% | 0.0 [−1.3, +1.3] |
| System, coverage | 75.9% | 76.3% | +0.4 [−1.1, +1.9] |
| System, wrong per upload | 4.7% | 5.0% | +0.4 [0.0, +0.9] |

**Decision: ship v2.** About 2.3 times more images gave no clear gain. The two adapters give the same species on 478 of 536 images and are both wrong on 82, so more images of the same kind are unlikely to be the main way forward.

### Threshold choice

0.7 / 0.8 was chosen on 358 images that v2 was not trained on and that share no observer with val, then compared once with the previous 0.8 / 0.95 on val. Usage-weighted: accuracy +4.9 points [+0.8, +10.3], wrong per upload +1.9 [+0.2, +4.3], error when answering +1.2 [−1.4, +4.5]. It is a trade-off. Nested CV on val itself would pick about 0.5 / 0.8 (usage-weighted accuracy 63.3%, error when answering 18.4%); it was not used, because it is chosen on the images reported here. A fusion rule that also used the CLIP and specialist scores was clearly worse on the 358 images (accuracy −3.4 points [−6.1, −0.6]).

## 6. Gulls

Gulls are the weakest group: 38.2% whole-system accuracy on 68 val images (26 right, 30 not sure, 12 wrong). The analysis below used the previous thresholds (0.8 / 0.95). Two causes:
- **The gate drops correct answers.** 18 gull images have a right VLM answer with token_prob under 0.8, so no vote is cast.
- **CLIP and the specialist agree on a wrong gull in 10 images.** The VLM is right in only 3 of these, so letting the VLM overrule them would hurt on the 19 right agreements.

Lower thresholds would raise gull accuracy but also wrong answers (section 5 in `docs/NUMBERS.md`). A fusion guard for gulls was tested on val: wrong per upload 4.7% → 3.5% (−1.1 points [−2.2, −0.4]) with no clear accuracy change. It changes only 8 answers and was designed after looking at these gull errors, so the result is optimistic and the guard is not shipped. Training on more images (v3) did not fix gulls: 36.8% system accuracy against 35.3%.

## 7. Latency and memory

Measured on the RTX 5060 Laptop GPU (7.96 GiB), 48 val images. At batch 8 (the `predict.py` default), p50 is 0.58–0.72 s per image, under the 2 s requirement. At batch 1 it is about 3.1–3.5 s, which is not. The slowness is per-token overhead: the bf16 model is no faster than the 4-bit one. Batching spreads that overhead over 8 images. Batch 8 gave the same species as batch 1 on 16/16 images. Peak GPU memory 2.70 GiB allocated. The 2 s requirement therefore holds only for batched prediction.

## 8. Limits

- The boosted species groups were chosen by looking at val, so the v2 numbers are optimistic.
- v2 is not better than the teammate's model in the whole system (section 5).
- More training data alone did not improve on v2 (section 5).
- Latency holds only at batch 8 (section 7).
- Gulls (section 6).
- Hidden-set pipeline check: 8 of 8 mechanics checks pass. The labelled sample was 21 val copies, so it says nothing about accuracy on new data.
- The stated confidence of the teammate's model is useless (section 2).
- In 22 of the 30 wrong answers on val, CLIP and the specialist agree on the wrong species, so the VLM cannot change the answer.
- Not confirmed: that wrong suggestions rose in total after deployment, and that observer overlap caused the higher accuracy.

## 9. Monitoring

- Share of "not sure" answers and wrong per upload on live uploads, weekly.
- p50 and p90 latency per image.
- Re-check thresholds if the adapter, the data or the user complaints change.

## 10. Reproduce

```
uv run python split.py --near-dups near_dups.csv --out data/split_v2.csv
uv run python train.py --per-class configs/per_class_v2.json --out weights/adapter_v2
uv run python predict.py --images DIR --out out/vlm.jsonl --adapter weights/adapter_v2
uv run python fuse.py --components components --vlm out/vlm.jsonl --out out/final.jsonl
```

Investigation scripts: `investigation/` (results in `investigation/results/`). v3 experiments: `v3/README.md`. Figures and the old report build (`09_figures.py`, `10_build_report.py`) write into `report/` and were not run in this phase.
