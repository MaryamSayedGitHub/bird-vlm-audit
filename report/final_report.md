# Bird-species system: what went wrong, and what to ship

Task CVCY-VLM4. Maryam Sayed, December 2026. Every number can be reproduced with the commands in Section 8.

## Summary

- **Recommendation:** ship my fine-tuned VLM (v2) together with BioCLIP-2, an open image model for living things, joined by a calibrated product of their probabilities (`fuse.py`). The system answers when the joined probability reaches 0.67 (lambda 2: one wrong answer costs two right ones) and otherwise says "not sure".
- **Users or numbers?** Both are partly right. The teammate's system is better on balanced data. For the species people upload most it is not clearly better, and it is worse for the American Herring Gull, 15% of uploads. It also never says "not sure".
- **The new system is better in accuracy and in errors at the same time:** 87.3% accuracy and 2.3% error when answering, against 65.0% and 18.0% for my first delivery, on 894 photos weighted by app usage. Speed 0.68 s per photo (batch 8), 4.9 GB of GPU memory.
- **Training the vision part of the VLM** made the VLM alone clearly better (+3.7 points) but not the system.
- **The price:** a second model of 0.3 to 0.4B parameters, and the choice of BioCLIP-2 was made on the same photos it is measured on (Section 6).

| System, 894 photos weighted by app usage | Accuracy | Error when answering |
|---|---|---|
| First delivery: v2 with CLIP and the specialist, gated rule 0.5 / 0.8 | 65.0% | 18.0% |
| **Recommended: v2 + BioCLIP-2, lambda 2** | **87.3%** | **2.3%** |
| Difference | +22.3 [+15.5, +28.2] | −15.7 [−22.5, −8.8] |

The new numbers come from nested cross-validation: every photo is answered by a system that learned on other observers. The first delivery's thresholds were set after seeing part of these photos, so its numbers are, if anything, too good.

How to read the numbers. 894 photos = `val_v2` (536 photos from observers that no compared model saw in training) and 358 more without shared observers. Brackets are 95% bootstrap intervals that resample observers inside each species, paired when two systems are compared. "Weighted by app usage" gives each species the weight of its uploads in `app_uploads.csv`; gulls are 40.7% of uploads. A "not sure" counts as not right in accuracy. "Clear" means that the interval of the difference excludes 0.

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

![Figure 1. American Herring Gulls that the deployed system gets wrong (8 of 15 on val_v2, lowest token_prob first). The VLM states confidence 0.95 for each. The first three photos show only a nest or eggs.](../old/docs/figures/errors_teammate_herring_gull.png)

**What fixes it.** The same teammate adapter, weighted by usage, on the same 1,161 images:

| Setting | Accuracy | "Not sure" | Wrong per upload |
|---|---|---|---|
| Deployed: stated confidence, old rule | 74.3% | 0% | 25.7% |
| `token_prob` at least 0.99, as before the change, old rule | 69.6% | 4.0% | 26.3% |
| `token_prob` inside the gated rule | 65.6% | 22.4% | **12.1%** |

Going back to the old confidence setting does not help: when the VLM abstains, the old rule still answers with the specialist or CLIP. The confidence and the rule must change together.

## 2. Data problems and their effect

Affected ids are in `old/data_issues.csv`. The effect is measured on the original validation set.

| Problem | Size | Measured effect |
|---|---|---|
| Balanced validation, unbalanced app | Gulls are 40.7% of uploads | The largest: deployed system 84.7% plain, 74.3% weighted by usage |
| Synonyms | The specialist writes old names on 120 images | Specialist 66.0% → 72.8% when fixed. Unfixed, the teammate's system gain looks like 14.2 points instead of 7.5 |
| Same observer in train and val | 625 images | Deployed system 82.1% on new observers, 84.7% on all. But the untrained base model shows a similar gap (47.8% vs 55.0%), so leakage is possible, not proven |
| Near-duplicates of train images | 152 images | No inflation found: teammate's VLM −2.5 points on them [−9.4, +4.2] |
| Seasonal skew | 80% from April to July | No clear effect: April to July minus other months −1.7 points [−7.4, +4.1] |
| One file with two species | 1 pair, both in train | Too small to measure; both removed for v3 only |
| No bird in the photo | At least 3 images | Not measured; seen by eye, not searched for |

**Fixes.** `split.py` builds a split with no shared observer and drops two near-duplicate training images. The first delivery's `old/fuse.py` maps synonyms to official names; the new system only reads names from the VLM, mapped the same way. All main results are weighted by usage.

**Teammate's results on observers never seen in training:** VLM alone 83.7% → 81.5%; system 84.7% → 82.1%; system weighted by usage 74.3% → 71.7%.

## 3. My fine-tuned VLM

**Training.** Qwen3-VL-2B-Instruct in 4-bit with LoRA (rank 16, alpha 32, dropout 0.05) on the language layers; learning rate 1e-4, 1 epoch, 555 steps, 61 minutes. The 4,440 images favour the groups that CLIP and the specialist confuse: 360 per gull species, 240 per sparrow and woodpecker species, 120 for the others.

**Why this serves the system.** The VLM matters most when CLIP and the specialist do not agree (193 images). There v2 is right on 64.2%, the teammate's VLM on 61.7%. On these images, when v2 has `token_prob` of at least 0.8, it is right 94.4% of the time, against 89.3%. I did not test whether these two differences are clear.

**What the targets teach.** My target is only `{"species": "..."}`. The teammate's target adds a confidence of 0.95 and field marks.

| VLM alone | Target | Images | Accuracy | Ranks right above wrong |
|---|---|---|---|---|
| Teammate | species, confidence, marks | 9,987 | 81.5% | 91.7% |
| v3 (old/EXPERIMENTS) | species | 10,092 | 81.5% | 92.0% |
| **v2** | species | 4,440 | 81.2% | 91.5% |

- **The extra targets gave no measurable gain.** Teammate and v3 use the same base model and LoRA settings and a similar number of images: accuracy differs by 0.0 points [−1.7, +1.5].
- **The field marks are recited, not seen.** In all 536 answers they are the fixed list of the predicted species, also when the species is wrong, and also for photos without a bird ("dark eye" for a nest with eggs).
- **Beyond the label, the species-only target teaches** one official name in valid JSON and a probability the system can trust. At `token_prob` of at least 0.8, v2 is right 97.9% of the time (340 images). On the three photos without a bird it is 0.22 to 0.35, so the VLM casts no vote.

This is not a controlled test, because the two adapters saw different image lists. I did not train an adapter with field marks written for each photo.

**Constraints.** The weight files hold 2.13B parameters: 1.72B language, 0.41B vision. I read the limit of 2B as the published model size, because the task itself names this model. RTX 5060 Laptop, 8 GB: p50 0.58 to 0.72 s per image at batch 8 (two runs), peak 2.70 GiB allocated. One image at a time takes 3.1 to 3.5 s, so the 2 s limit holds only with batches.

## 4. What to ship

**First delivery.** CLIP and the specialist vote; the VLM votes at `token_prob` of at least 0.5 and answers alone at 0.8; otherwise "not sure". On `val_v2` by usage: 66.5% accuracy and 17.4% error when answering. The thresholds were lowered after seeing `val_v2`; the nested estimate is 63.3% and 18.4%.

**The new system.** BioCLIP-2 compares each photo with three sentences per species, for example "a photo of *Larus delawarensis* with common name Ring-billed Gull"; nothing is trained for it. The VLM answer becomes a probability for all 25 species: its species gets sigmoid(a · logit(`token_prob`) + b), and the rest is shared among the other species, more among look-alikes. The two are multiplied, with a learned weight each, and the species mix is moved to that of the app. Four numbers are learned. The system answers if the best species reaches lambda / (1 + lambda); lambda 2 was fixed before the first run.

| 894 photos, by usage, nested | Lambda | Accuracy | Error when answering |
|---|---|---|---|
| First delivery (thresholds fixed) | | 65.0% | 18.0% |
| v2 + BioCLIP-2 | 1 | 91.1% | 5.7% |
| **v2 + BioCLIP-2, shipped** | **2** | **87.3%** | **2.3%** |
| v2 + BioCLIP-2 | 3 | 83.6% | 1.6% |
| BioCLIP-2 alone | 2 | 85.9% | 2.8% |
| Vision-trained VLM (stage 2) + BioCLIP-2 | 2 | 87.4% | 2.4% |

Every row is clearly better than the first delivery in accuracy, and not worse in error. Each lambda is a different price for a wrong answer; lambda 2 is the price used in every evaluation of this project.

- **What the VLM adds:** 87.3% and 2.3% with it, 85.9% and 2.8% without. Small, and not tested on its own, so not claimed. I keep it: it is the part the task asks for, it costs no extra time, and it carries the gull training of v2.
- **CLIP and the specialist** add nothing visible once BioCLIP-2 is there (with all four parts, lambda 1.5: 89.1% and 4.8%; with v2 and BioCLIP-2: 88.4% and 3.2%), so they are left out.
- **Same answers in use and in evaluation:** the system run on 200 photos gives the evaluation's answer for 200 of 200.

| Group, mean over 5 splits | Photos | Uploads | First delivery: right / not sure / wrong | Now |
|---|---|---|---|---|
| All gulls | 74 | 40.7% | 39 / 20 / 15 | 58.0 / 14.0 / 2.0 |
| American Herring Gull | 30 | 15.0% | 14 / 9 / 7 | 23.6 / 6.4 / 0.0 |
| Song Sparrow | 23 | 14.0% | 15 / 4 / 4 | 22.4 / 0.6 / 0.0 |
| Lincoln's Sparrow | 35 | 3.8% | 18 / 16 / 1 | 24.4 / 8.0 / 2.6 |
| Hairy Woodpecker | 31 | 2.3% | 21 / 6 / 4 | 20.8 / 2.2 / 8.0 |

The gulls, the weak point so far, drop from 15 wrong to about 2. **Hairy Woodpecker gets worse** (4 to 8 wrong): the app's species mix pushes doubtful woodpeckers towards the more common Downy Woodpecker.

**Constraints.** RTX 5060 Laptop, 8 GB. p50 0.68 s per photo at batch 8, peak 4.3 GB allocated and 4.9 GB reserved, against 0.58 to 0.72 s and 3.4 GB for the first delivery. The VLM has 2.13B parameters in its weight files; BioCLIP-2 adds 304M for photos (428M with its text part, which only encodes the 25 species sentences once).

## 5. Can the VLM itself see better?

Same photos, prompt, order and settings as v2; only LoRA also covers the vision part and the projector (24.6M numbers learn instead of 17.4M). Rule fixed before the run: a change counts only if its interval is above 0.

| Run | Compared on | VLM alone | System, by usage |
|---|---|---|---|
| 1,000 photos | 500 dev photos | +0.4 [−2.0, +2.8] | |
| 4,440 photos (v2's) | `val_v2` | **+3.7 [+0.9, +6.6]** | accuracy +2.9 [−0.8, +6.7], error −0.1 [−3.6, +3.6] |

With 4,440 photos the VLM alone is clearly better (81.2% to 84.9%), but the gulls are not (41 to 42 of 68 right), so the system is not clearly better. Training took 184 minutes.

**Small birds.** A bird finder (Faster R-CNN, class "bird") found a bird in 792 of 894 photos; in half of them it fills less than 7% of the photo. Inside each species, v2 is 5.6 points [1.0, 10.3] less accurate on the smaller half. For the 9 look-alike species the difference is not clear (−2.4 [−13.8, +8.7]): they are hard because they look alike. Cutting the photo around the bird did not help BioCLIP-2 (+0.4 points [−1.5, +2.5]), so the finder is not used.

## 6. Limits and monitoring

- **Chosen on the same photos.** Nested cross-validation separates learning from judging, but BioCLIP-2 was chosen after many experiments on these 894 photos (42 fusion methods, 295 operating points in the first round). New photos will likely give somewhat lower numbers; a 22-point gain does not come from that alone. BioCLIP-2's training data ends in May 2024; on 760 photos dated June 2025 or later it was still right on 94.1% (not weighted, always answering).
- **The hidden set was never used**, not even to choose.
- **One price for errors** (lambda 2). Every lambda tried beats the first delivery; another price is another trade-off.
- **Usage weighting** assumes last year's species mix, and the system moves its answers towards it (the Hairy Woodpecker case).
- **No field marks** in the output, as in the first delivery; one photo at a time was not timed.
- **Data limits** from Section 2 hold: the label conflict, photos without a bird, 94.8% CC-BY-NC licences.

| Monitor after release | Expected (894 photos, by usage) | Why |
|---|---|---|
| Share of "not sure", by species and week | about 10% of uploads | It fell to 0 in the last regression |
| Wrong answers in a labelled random sample | about 2% to 3% of answers | The only direct check of what users see |
| Hairy and Downy Woodpecker confusions | 8 of 31 Hairy Woodpeckers wrong | The one species that got worse |
| BioCLIP-2 and the VLM disagreeing | | New kinds of photos show here first |
| p50 latency and GPU memory | 0.68 s at batch 8, 4.9 GB | Limits 2 s and 8 GB |

## 7. What did not work

| Experiment | Result |
|---|---|
| Shorter prompt, expert prompt (1,000 training images, 500 dev images) | +0.2 [−2.2, +2.4] and −0.2 [−2.4, +2.0] points: no clear difference |
| Learning rate 5e-5, 2e-4 | −2.6 [−5.2, 0.0] and +0.6 [−2.0, +3.2]: no clear difference |
| v3: 10,092 training images instead of 4,440 | VLM alone +0.4 [−1.7, +2.6]: no clear difference |
| Vision part trained too, 1,000 and 4,440 images | VLM alone +0.4 (not clear) and +3.7 (clear); system not clear (Section 5) |
| Photo cut around the bird, for BioCLIP-2 | +0.4 [−1.5, +2.5]: no clear difference |
| Logistic fusion of the three old components | −3.4 [−6.1, −0.6]: clearly worse |

## 8. Reproduce

From the project folder; on Windows `uv run python` can be replaced by the environment's `python.exe`.

```
uv run python predict.py --images DIR --out vlm.jsonl
uv run python fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl
uv run python src/check_delivery.py
uv run python src/bioclip.py --ids data/val_v2_ids.txt data/fusion_ids.txt --out results/bioclip/whole.jsonl
uv run python src/combine.py
uv run python src/system.py --ids data/val_v2_ids.txt --limit 200 --out results/combine/system_val_v2.jsonl
```

| Section | Script | Result |
|---|---|---|
| Summary, 4, 6 | `src/combine.py`, `src/system.py` | `results/combine/combine.md`, `results/EXPERIMENTS.md` |
| 5 | `src/train.py`, `src/evaluate.py`, `src/bird_size.py` | `results/stage*/evaluation.md`, `results/bird_size.md` |
| 1 to 3, 7 | scripts in `old/v3/` and `old/investigation/` | `old/investigation/results/`, `old/docs/NUMBERS.md` |
