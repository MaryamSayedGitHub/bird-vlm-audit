# investigation/

Scripts that find and measure the problems in this submission. Each one prints its result and saves it to
`investigation/results/<name>.txt`. Run them from the project root with the project venv:

    .venv\Scripts\python.exe investigation\<script>.py

| Script | Problem it answers | GPU | Output |
|---|---|---|---|
| `01_hidden_set_check.py` | Do `predict.py` and `fuse.py` work on the hidden set (images only, no labels)? | yes (~2 min) | PASS/FAIL checklist |
| `02_check_training.py` | Did each LoRA run finish? Is its log damaged? Loss per part of training | no | per-run summary |
| `03_where_vlm_matters.py` | On which images does the VLM decide the answer? Is `token_prob` honest? | no | tables |
| `04_species_and_usage.py` | Which species fail, how often the app uploads them, what the VLM confuses | no | `04_per_species.csv` |
| `05_train_setup_selftest.py` | Does `train.py` pick the right images and refuse unsafe `--resume`? (no model loaded) | no | PASS/FAIL |
| `06_compare_vlms.py` | Is the new adapter better than step 50 and the teammate, alone and in the system? | no | tables + paired bootstrap |
| `07_gulls.py` | Why do gull images get lost in the system even when the VLM is right? | no | `07_gulls.csv` (one row per gull image) |
| `08_selection_and_regression.py` | Which thresholds does nested cross-validation pick, and what did the teammate's setting change? | no | `08_nested_selection.csv` |
| `11_latency.py` | How fast is one image, at batch 1 and batch 8? | yes | printed only |
| `12_fuse_rules.py` | Do other fusion rules give fewer errors? | no | printed |
| `13_guard_thresholds.py` | Does a guard against wrong agreements help? | no | `12_improvements.txt` |
| `13_make_dev.py` | Chooses the 500 dev images for the experiments | no | `13_dev_ids.txt` |
| `14_prompt_sensitivity.py` | Does v2 depend on the exact prompt wording? | yes | see the header of the script |

Shared code:
- `evalkit.py`: loads val_v2, the components, the species groups, metrics, and the bootstrap. Change paths and groups here only.
- `guard.py`: runs a script and fails if it opens `metadata.csv`, `split_v2.csv`, `val_v2_ids.txt` or anything in `data/`. Used by 01.

## Findings with the earlier thresholds 0.8 / 0.95 (val_v2, 536 images)

The delivered system uses 0.5 / 0.8; its numbers are in `results/14_delivery_numbers.txt`. Scripts 04, 06 and 07 use the current `fuse.py` defaults, so a new run overwrites the saved 0.8 / 0.95 results.

- The VLM alone: step 50 = 73.1% accuracy, teammate = 81.5%, adapter_v2 = 81.2%. On the 193 hard images (CLIP and specialist disagree): 50.3%, 61.7%, 64.2%.
- Whole system: accuracy 68.1% / 71.5% / 71.3%. Wrong per upload 4.7% / 5.4% / 4.7%.
- v2 vs teammate, wrong per upload: −0.7 points (95% CI −1.5 to −0.2). v2 vs step 50 accuracy: +3.2 points (CI +1.5 to +4.9).
- Gulls: the system is right on 35% of gull images. In 10 of the 68 the CLIP and specialist agree on a wrong answer and the VLM cannot overrule them. In 18 the VLM is right but its `token_prob` is below 0.8, and right and wrong VLM answers have similar `token_prob` values, so a lower threshold adds both.

## Caveats
- The boosted species groups in `configs/per_class_v2.json` were chosen by looking at val_v2, so v2's numbers are somewhat optimistic.
- Gull and woodpecker groups have 44–68 val images each: single species numbers move by several points by chance.
- The thresholds were chosen again for v2 on 358 other images: 0.7 / 0.8 (`v3/10_smart_fusion.py`). The delivered setting is now 0.5 / 0.8 (`docs/NUMBERS.md` section 24).
- The task says the hidden test is scored the way the app is used. Weighting by `app_uploads.csv` is my reading of that.
