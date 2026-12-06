# VLM fine-tune: notes (handover)

**Status:** deployed last month with `teammate/deploy.yaml`. Users say they see more wrong suggestions since then,
but our numbers below say the new version is clearly better, so it is probably noise or user error.

## What I did

- QLoRA on Qwen3-VL-2B (4-bit), r=16, all language-model projections, 1 epoch over `train` (9,987 images), lr 1e-4,
  batch 1 with 8 accumulation steps. About 3 h on a 6 GB laptop GPU. Script: `train.py`; loss in `train_log.csv`.
- Target for each image: the species, `"confidence": 0.95`, and the field marks of that species (`field_marks.json`).
- Deployment: `deploy.yaml`. The model now writes its own confidence, so I switched the abstention to that field
  (abstain below 0.9) and dropped the token-probability workaround in `vlm/config.yaml`.

## Results on `val` (1,161 images)

1. **The fine-tuned VLM is 32 points more accurate than the base model:** 83.7% vs 51.7% top-1.
2. **It is better calibrated:** expected calibration error of its stated confidence is 0.11, against 0.38 for the base model.
3. **The fused system improved by 7.9 points:** 84.7% vs 76.7% (paired bootstrap 95% CI 5.8 to 10.2). That is way outside noise.
   (`fuse.py` itself reports 84.7% vs 70.5%; I used the per-image check above because it is paired.)
4. **CLIP is the weakest component**, so we can drop it next and save a model on the server.
5. **No leakage:** `train` and `val` are split by `observation_id`, so no observation appears on both sides.

## Next steps I had planned

- Remove CLIP from the fusion.
- Fine-tune for a second epoch.
