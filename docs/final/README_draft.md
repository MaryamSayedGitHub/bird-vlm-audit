# CVCY-VLM4: bird species VLM (draft)

Status: DRAFT. Every number comes from `docs/NUMBERS.md`. Numbers marked "not confirmed" are listed there.

## What the system does

Three parts give a species label for each bird photo:

1. **CLIP** and a **specialist** classifier (existing components in `components/`).
2. **VLM**: Qwen3-VL-2B-Instruct with a LoRA adapter. It sees only the image.
3. **fuse.py**: combines the three. If the VLM answer is confident enough it counts as a vote. If CLIP and the specialist agree, that answer is used. Otherwise the output is "not sure" (empty species).

## Delivery thresholds

`fuse.py` uses **t_vote = 0.8** and **t_solo = 0.95**. This is a product decision: users complained about wrong suggestions. It was not chosen by nested cross-validation.

On the observer-disjoint val set (536 images, `data/val_v2_ids.txt`), v2 with these thresholds gives:
- accuracy 71.3% (a "not sure" counts as wrong)
- coverage 75.9%
- wrong per upload 4.7%

Alternative with the strongest documented evidence (nested CV, val only, not evidence for the hidden set): thresholds 0.5 / 0.8 give accuracy 76.9%, wrong per upload 6.5%. See `docs/NUMBERS.md` section 2.

## Quick start

```
uv run python predict.py --images DIR --out out/vlm.jsonl --adapter weights/adapter_v2
uv run python fuse.py --components components --vlm out/vlm.jsonl --out out/final.jsonl
```

`fuse.py` never reads labels. `predict.py` reads only images.

## Which adapter

- **Use `weights/adapter_v2`.** Finished: 555 steps, 4440 images, loss 0.117 (steps 1–50) → 0.050 (steps 451–550).
- `weights/adapter` (v1) is unfinished: stopped at step 50 of 156. Kept for comparison only.
- The teammate's adapter always states confidence 0.95, so its 0.9 abstain rule never fires (`docs/NUMBERS.md` section 3).

## Limits

- **Speed: p50 < 2 s per image holds at batch 8** (0.58–0.72 s; `predict.py` default). At batch 1 it is about 3 s per image (`docs/NUMBERS.md` section 10).
- **Memory fits:** peak 1.80 GiB allocated on an 8 GB GPU.
- **Gulls are weak:** whole-system accuracy on 68 gull images is 35.3% (`docs/NUMBERS.md` section 5).
- The hidden-set check (`investigation/01_hidden_set_check.py`) tests the pipeline mechanics. Its label sample is tiny and made of val images, so it is not an accuracy estimate.

## Monitoring (planned)

- Track "not sure" rate and wrong-per-upload on new uploads.
- Track p50 and p90 latency per image.
- Re-check thresholds when the data or the adapter changes.

## Files

- `predict.py`, `fuse.py`, `split.py`, `train.py`: pipeline scripts.
- `PROGRESS.md`: what was done and in what order.
- `docs/NUMBERS.md`: the only source of numbers.
- `docs/INDEX.md`, `docs/TASKS.md`: task map and assignment check.
