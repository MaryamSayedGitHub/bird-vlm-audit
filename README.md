# CVCY-VLM4: a bird-species system with a fine-tuned VLM and BioCLIP-2

A bird-identification app combines CLIP, a species specialist and a small VLM (Qwen3-VL-2B-Instruct). After a teammate fine-tuned the VLM, validation accuracy went up but **users reported more wrong suggestions**. The first part of this project (folder [`old/`](old/README.md)) audited the data, built a fair split, fine-tuned my own VLM (v2) and delivered a fusion rule. This part tries to improve that system, and ships the result.

**Final report (PDF):** [`report/final_report.pdf`](report/final_report.pdf)

## 1. The result in short

On 894 photos from observers that none of the models saw in training (`val_v2` 536 + 358 more), weighted by how often each species is uploaded to the app:

| System | Accuracy | Error when answering | Speed, p50 (batch 8) | GPU memory, peak reserved |
|---|---|---|---|---|
| First delivery: v2 + CLIP + specialist, `old/fuse.py` 0.5 / 0.8 | 65.0% | 18.0% | 0.58 to 0.72 s | 3.4 GB |
| **Delivered now: v2 + BioCLIP-2** | **87.3%** | **2.3%** | **0.68 s** | **4.9 GB** |
| Difference, 95% interval | **+22.3 points [+15.5, +28.2]** | **−15.7 points [−22.5, −8.8]** | | |

- **Better in both measures at the same time**, and clearly: both intervals are far from 0. Out of 100 uploads the system now names the right species about 87 times instead of 65, and when it names a species it is wrong about 2 times in 100 instead of 18.
- The new numbers are honest about learning: every photo is answered by a system that learned on other observers (nested cross-validation, Section 5). The operating point (lambda 2) was fixed before the first run.
- The first delivery's numbers are optimistic (its thresholds were set after seeing `val_v2`), so the real gap is, if anything, larger.
- Inside the 2 s and 8 GB limits; the model sizes are in Section 7.

```mermaid
flowchart LR
    A[Photo] --> B[Fine-tuned VLM<br/>Qwen3-VL-2B + LoRA v2]
    A --> C[BioCLIP-2<br/>photo against 25 species names]
    B -->|species and token_prob| D[fuse.py<br/>calibrated product]
    C -->|25 probabilities| D
    D --> E[species, or not sure]
```

### What was tried after the first delivery

| # | Idea | Result | Section |
|---|---|---|---|
| 1 | Train the vision part of the VLM too, on 1,000 photos | No clear change: +0.4 points [−2.0, +2.8] on 500 dev photos | 4 |
| 2 | Same, on the 4,440 photos of v2 | VLM alone clearly better: +3.7 [+0.9, +6.6]. Whole system by usage: +2.9 [−0.8, +6.7], not clear | 4 |
| 3 | Is the VLM wrong more often on small birds? | Yes, −5.6 points for the smaller half; not for the look-alike species | 4 |
| 4 | Cut the photo around the bird | No clear change: +0.4 [−1.5, +2.5] | 4 |
| 5 | **Add BioCLIP-2** | **+22.3 points accuracy, −15.7 points error** | 5 |

## 2. How to run

GPU with 8 GB. Copy the photos of the assignment to `data/images/`. From this folder:

```bash
uv sync
uv run python predict.py --images DIR --out vlm.jsonl
uv run python fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl
```

- `predict.py` runs the VLM (adapter `weights/adapter_v2`) and BioCLIP-2 on every photo in `DIR`. One line per photo, also for a photo that cannot be read.
- `fuse.py` joins them (`weights/combine/params.json`) and writes `{"image_id", "species"}` per photo, `""` = not sure.
- `--components` is optional. It is read only so that a photo seen by CLIP or the specialist but missing from `vlm.jsonl` still gets a line. Their answers are not used (Section 5).
- The base models are downloaded on the first run at fixed revisions: Qwen/Qwen3-VL-2B-Instruct and imageomics/bioclip-2.
- A check that runs these two commands on 24 renamed photos and one broken file: `uv run python src/check_delivery.py` (Section 7).

Training and the split, as in the first delivery:

```bash
uv run python split.py --near-dups data/near_dups.csv --out data/split_v2.csv
uv run python train.py --config stage2_v2
```

`train.py` uses a config from `configs/`. v2 itself was trained by `old/train.py` with `configs/per_class_v2.json`; `stage2_v2` repeats that recipe with the vision part learning too (Section 4).

### Project map

| Read in this order | Path | Content |
|---|---|---|
| 1 | `report/final_report.pdf` | The final report |
| 2 | `README.md` | This file |
| 3 | `predict.py`, `fuse.py` | The delivered system; the code is in `src/final.py` |
| | `src/combine.py` | How the two models are joined, and its evaluation |
| | `src/bioclip.py` | BioCLIP-2 scores |
| | `src/my_vlm.py` | Everything that touches the VLM: prompt, loading, training example, `token_prob` |
| | `weights/adapter_v2/` | The VLM adapter (LoRA, 67 MB) |
| | `weights/combine/params.json` | What `fuse.py` learned (4 numbers, a 25 x 25 table and the species mix) |
| 4 | `results/EXPERIMENTS.md` | Every run after the first delivery, also the failed ones, written by the scripts |
| | `results/` | The outputs: `combine/combine.md`, `stage2_v2/evaluation.md`, `bird_size.md`, ... |
| | `old/` | The first delivery, unchanged: data audit, split, v2, the fusion rule, 42 fusion experiments. Start with [`old/README.md`](old/README.md) |

| Other code in `src/` | Content |
|---|---|
| `train.py`, `configs/stage*.json`, `configs/exp_*.json` | Training with LoRA on the vision part too; heat stop, `--resume` |
| `predict.py`, `evaluate.py` | VLM answers for a list of photos; comparison against the language-only VLM |
| `bird_size.py`, `crop.py` | Bird finder (Faster R-CNN, COCO) and the cut around the bird |
| `system.py`, `check_delivery.py` | Speed and memory of the whole system; the delivery check |
| `monitor_gpu.py`, `wandb_watch.py`, `wandb_link.py` | GPU temperature monitor; sending runs to Weights & Biases |

## 3. The first delivery in short

Details and every number: [`old/README.md`](old/README.md) and [`old/docs/NUMBERS.md`](old/docs/NUMBERS.md).

- **Data audit:** exact and near-duplicates, 625 of 1,161 old validation photos from observers also in training, species-name synonyms, seasonal skew, licences (94.8% CC-BY-NC), photos with no bird. Listed with ids in [`old/data_issues.csv`](old/data_issues.csv).
- **Fair split:** no observer on both sides; 536 validation photos (`val_v2`).
- **Why users saw more errors:** the teammate's gain is on balanced data. For the species people upload most it is not clear, it is worse for American Herring Gull (wrong suggestions 42.6% → 61.7%), and the system never says "not sure".
- **My VLM, v2:** LoRA on Qwen3-VL-2B, 4,440 photos with more gulls, sparrows and woodpeckers. VLM alone 81.2% on `val_v2`. Prompts, learning rates and 10,092 photos (v3) gave no clear gain.
- **Fusion rule:** CLIP and the specialist vote, the VLM votes at `token_prob` ≥ 0.5 and answers alone at ≥ 0.8. 66.5% accuracy and 17.4% error when answering on `val_v2` by usage (63.3% and 18.4% in nested cross-validation).
- **Late experiments:** 42 fusion methods, 295 operating points ([`old/EXPERIMENTS.md`](old/EXPERIMENTS.md)). BioCLIP-2 was found there and not shipped then, because speed and memory were not measured. Section 5 does that.

## 4. Can the VLM itself get better?

All in this folder: `src/train.py`, `src/evaluate.py`, log in `results/EXPERIMENTS.md`. Same photos, prompt, order and settings as v2; the only change is that LoRA also covers the vision part and the projector (6.3 M and 0.9 M more numbers that learn, 24.6 M in all).

**Rule fixed before the first run:** a change counts only if the 95% interval of the paired difference is above 0.

| Run | Photos | Compared on | VLM alone | Whole system by usage | Verdict |
|---|---|---|---|---|---|
| Stage 1 | 1,000 | 500 dev photos, against the language-only run on the same photos | 74.4% → 74.8%, +0.4 [−2.0, +2.8] | | not shown with 1,000 photos |
| Stage 2 | 4,440 (v2) | 536 `val_v2` photos, against v2 | 81.2% → 84.9%, **+3.7 [+0.9, +6.6]** | 66.5% → 69.4%, +2.9 [−0.8, +6.7]; error 17.4% → 17.3% | VLM alone clearly better; system not clear |

Stage 2 took 184 minutes (2.26 s per photo), peak memory 5.9 GB. The gulls did not improve (41 → 42 of 68 right), and they are 41% of uploads, which is why the usage-weighted gain is not clear. Results: [`results/stage1_1000/evaluation.md`](results/stage1_1000/evaluation.md), [`results/stage2_v2/evaluation.md`](results/stage2_v2/evaluation.md).

**Is the bird too small?** A bird finder (Faster R-CNN from torchvision, class "bird" of COCO) found a bird in 792 of 894 photos; in half of them the bird fills less than 7% of the photo. Comparing the smaller and the larger half inside each species (`src/bird_size.py`, [`results/bird_size.md`](results/bird_size.md)):

| v2, VLM alone | Smaller bird | Larger bird | Difference |
|---|---|---|---|
| All species | 82.7% | 88.3% | −5.6 [−10.3, −1.0] |
| The 9 look-alike species | 70.1% | 72.6% | −2.4 [−13.8, +8.7] |

Small birds cost accuracy, but the look-alikes (gulls, sparrows, woodpeckers) are wrong about as often when the bird is large: their problem is the likeness, not the distance.

**Cutting the photo around the bird** (`src/crop.py`: 1.5 times the box, enlarged to 500 pixels, the whole photo if no bird is found) did not help BioCLIP-2: at lambda 2, accuracy +0.4 points [−1.5, +2.5] and error +0.8 [−0.4, +2.1] against whole photos. The rule fixed before the run keeps whole photos, so the bird finder is not part of the system.

## 5. The delivered system: v2 + BioCLIP-2

**BioCLIP-2** (imageomics/bioclip-2, a CLIP model trained on photos of living things) compares a photo with three sentences per species, for example "a photo of *Larus delawarensis* with common name Ring-billed Gull". Nothing is trained for it.

**How the two are joined** (`src/combine.py`, class `Joint`):

1. The VLM answer becomes a probability for each of the 25 species: P(its species) = sigmoid(a · logit(token_prob) + b); the rest is shared among the other species, more among look-alikes and following the mistakes the VLM made.
2. BioCLIP-2 gives a log probability for each species, times a weight.
3. The two are added (a product of probabilities), and the species mix is moved from the training photos to that of the app.
4. The system answers only if the best species reaches lambda / (1 + lambda). With lambda 2 (one wrong answer costs two right ones, the price used in every evaluation here) that is 0.67.

The 4 numbers (a, b and the two weights) are learned by maximum likelihood. **Evaluation:** 5 folds without shared observers, repeated with 5 random splits. Every photo is answered by a system that learned on other observers. Intervals resample observers inside each species, paired against the first delivery on the same photos.

| System (894 photos, by usage) | Lambda | Accuracy | Error when answering | Verdict |
|---|---|---|---|---|
| First delivery, `old/fuse.py` 0.5 / 0.8 | | 65.0% | 18.0% | |
| v2 + BioCLIP-2 | 1 | 91.1% | 5.7% | better |
| v2 + BioCLIP-2 | 1.5 | 88.4% | 3.2% | better |
| **v2 + BioCLIP-2 (delivered)** | **2** | **87.3%** | **2.3%** | **better** |
| v2 + BioCLIP-2 | 3 | 83.6% | 1.6% | better |
| v2 + BioCLIP-2, cut photo | 2 | 87.7% | 3.1% | better; not better than whole photos |
| BioCLIP-2 alone | 2 | 85.9% | 2.8% | better |
| Stage 2 VLM + BioCLIP-2 | 2 | 87.4% | 2.4% | better |

Full table with intervals: [`results/combine/combine.md`](results/combine/combine.md). "Better" means accuracy clearly higher and error not clearly higher than the first delivery.

- **What the VLM adds:** with v2, 87.3% and 2.3%; BioCLIP-2 alone, 85.9% and 2.8%. A small gain that was not tested on its own, so it is not claimed.
- **Training the vision part of the VLM** adds nothing visible once BioCLIP-2 is in (87.4% against 87.3%), so the simpler v2 is shipped.
- **Why CLIP and the specialist are left out:** with all four parts, lambda 1.5, 89.1% and 4.8%; with v2 and BioCLIP-2 only, 88.4% and 3.2% ([`old/EXPERIMENTS.md`](old/EXPERIMENTS.md), M3 and K1). They add nothing visible and need their own models in the app.

### Each species (mean over the 5 splits, number of photos)

| Species | Photos | Uploads | First delivery: right / not sure / wrong | Now |
|---|---|---|---|---|
| **All gulls** | 74 | 40.7% | 39 / 20 / 15 | 58.0 / 14.0 / 2.0 |
| Ring-billed Gull | 24 | 20.0% | 11 / 6 / 7 | 19.6 / 4.4 / 0.0 |
| American Herring Gull | 30 | 15.0% | 14 / 9 / 7 | 23.6 / 6.4 / 0.0 |
| California Gull | 20 | 5.7% | 14 / 5 / 1 | 14.8 / 3.2 / 2.0 |
| Song Sparrow | 23 | 14.0% | 15 / 4 / 4 | 22.4 / 0.6 / 0.0 |
| Savannah Sparrow | 29 | 11.0% | 24 / 4 / 1 | 27.8 / 0.6 / 0.6 |
| House Sparrow | 30 | 10.0% | 24 / 5 / 1 | 30.0 / 0.0 / 0.0 |
| Lincoln's Sparrow | 35 | 3.8% | 18 / 16 / 1 | 24.4 / 8.0 / 2.6 |
| Downy Woodpecker | 29 | 2.8% | 18 / 3 / 8 | 24.0 / 4.0 / 1.0 |
| **Hairy Woodpecker** | 31 | 2.3% | 21 / 6 / 4 | **20.8 / 2.2 / 8.0** |

The other 15 species, all at most 1.9% of uploads: [`results/combine/combine.md`](results/combine/combine.md).

The gulls, the weak point of the first delivery, go from 15 wrong to about 2. **Hairy Woodpecker gets worse:** 4 → 8 wrong. The species mix of the app moves doubtful woodpeckers towards Downy Woodpecker, which is uploaded more. Single species have 20 to 40 photos, so they move by several photos by chance.

## 6. Limits and honesty

- **The idea was chosen on the same photos.** The nested evaluation keeps learning and judging apart, but BioCLIP-2 was picked among many experiments on these 894 photos. On new photos, expect somewhat lower numbers. A gain of 22 points does not come from that alone.
- **The hidden set was never used**, not even to choose.
- **One price for errors.** Lambda 2 was fixed before the run. Another price gives another trade-off (Section 5 table); every lambda tried is better than the first delivery.
- **Usage weighting** assumes last year's species mix; the joined system moves its answers towards that mix.
- **Speed** is within 2 s per photo in batches of 8, as in the first delivery; one photo at a time was not measured.
- **Batches change answers slightly.** The VLM's `token_prob` moves a little with the other photos of its batch (padding). A photo close to the 0.67 limit can then switch between an answer and "not sure": in a test with the batches shifted by one photo, 1 of 24 photos did (`img_00053`, joined probability 0.674).
- **Model size:** the VLM has 2B parameters; BioCLIP-2 adds a ViT-L/14 model: 304 M parameters for photos, 428 M with the text part, which only turns the 25 species sentences into numbers. The 4.9 GB peak (reserved; 4.3 GB used) includes both, against 3.4 GB for the first delivery (`old/docs/NUMBERS.md`, section 10).
- **Field marks:** like v2 in the first delivery, the system gives no `field_marks` text (`schema.json`); the confidence is the joined probability.
- **Data limits from the audit still hold:** the label conflict `img_00241` / `img_00750`, photos without a visible bird, 94.8% CC-BY-NC licences.

### What I would monitor after release

| Signal | Expected | Why |
|---|---|---|
| Share of "not sure", per week and per species | about 10% of uploads (most for gulls) | A drop towards 0 is how the first regression looked |
| Wrong suggestions in a labelled random sample | about 2% to 3% of answers | The only direct check of what users see |
| Hairy and Downy Woodpecker confusions | 8 of 31 Hairy Woodpeckers wrong | The one species that got worse |
| BioCLIP-2 and the VLM disagreeing | | A new kind of photo shows here first |
| p50 latency, batch size, GPU memory | 0.68 s at batch 8, 4.9 GB | The limits are 2 s and 8 GB |

## 7. Checks and reproduction

| What | Command (from this folder) | Result |
|---|---|---|
| Delivery check: the two commands on 24 renamed photos and a broken file, against `system.py` (GPU) | `uv run python src/check_delivery.py` | line in `results/EXPERIMENTS.md` |
| Speed and memory of the whole system (GPU) | `uv run python src/system.py --ids data/val_v2_ids.txt --limit 200 --out results/combine/system_val_v2.jsonl` | p50 0.68 s, 4.30 GB used, 4.88 GB reserved; same answers as `combine.py` for 200 of 200 photos |
| BioCLIP-2 scores (GPU) | `uv run python src/bioclip.py --ids data/val_v2_ids.txt data/fusion_ids.txt --out results/bioclip/whole.jsonl` (add `--crop` for cut photos) | `results/bioclip/` |
| `fuse.py` on saved answers of `val_v2`, no GPU (accuracy printed, not weighted; optimistic, because `params.json` learned on these photos too) | `uv run python fuse.py --vlm results/combine/vlm_val_v2.jsonl --out test.jsonl --labels data/metadata.csv` | λ 2: 89.2% accuracy, 7.8% not sure, 3.2% error when answering |
| Joining and evaluation (CPU) | `uv run python src/combine.py` | `results/combine/combine.md`, `weights/combine/params.json` |
| Vision training, stages 1 and 2 (GPU) | `uv run python train.py --config stage1_1000`, then `src/predict.py` and `src/evaluate.py` (commands in `src/train.py`) | `results/stage*/evaluation.md` |
| Bird size (CPU) | `uv run python src/bird_size.py` | `results/bird_size.md` |
| Final report PDF | `uv run python src/build_report.py` | `report/final_report.pdf` |

The BioCLIP-2 scores computed here match those of the first delivery's experiments on all 894 photos (same best species for 894 of 894, largest probability difference 0.00005).

Runs were also sent to Weights & Biases (project `cvcy-vlm4-vision`) when a local W&B environment is set in `configs/paths_local.json`; without it everything runs the same.

## 8. Assignment checklist

| The assignment asks for | Where |
|---|---|
| Repository with `README.md` | This file |
| `split.py` | [`split.py`](split.py) (code in `src/split.py`, same as `old/split.py`) |
| `train.py` | [`train.py`](train.py) (code in `src/train.py`); v2: `old/train.py` |
| `predict.py --images DIR --out vlm.jsonl` | [`predict.py`](predict.py) |
| `fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl` | [`fuse.py`](fuse.py) |
| Weights | `weights/adapter_v2/`, `weights/combine/params.json` |
| `data_issues.csv` | [`old/data_issues.csv`](old/data_issues.csv) |
| Report, at most 8 pages | [`report/final_report.pdf`](report/final_report.pdf) |

| Task | Answer | Where |
|---|---|---|
| 1. Users or numbers? | Both partly right; every claim of the teammate checked | `old/README.md`, Section 5 |
| 2. Make the data trustworthy | Audit, effects measured, observer-disjoint split | `old/README.md`, Sections 3, 4 |
| 3. Fine-tune my own VLM | v2 shipped; vision training tried, clear for the VLM alone only | `old/README.md`, Section 6; Section 4 here |
| 4. Decide | v2 + BioCLIP-2, lambda 2, chosen by a rule fixed before the run | Section 5 |
| 5. Limits | Choice on the same photos, Hairy Woodpecker, monitoring plan | Section 6 |
