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

Shared code:
- `evalkit.py`: loads val_v2, the components, the species groups, metrics, and the bootstrap. Change paths and groups here only.
- `guard.py`: runs a script and fails if it opens `metadata.csv`, `split_v2.csv`, `val_v2_ids.txt` or anything in `data/`. Used by 01.

## Current findings (val_v2, 536 images)
- The VLM alone: step 50 = 73.1% accuracy, teammate = 81.5%, adapter_v2 = 81.2%. On the 193 hard images (CLIP and specialist disagree): 50.3%, 61.7%, 64.2%.
- Whole system, current thresholds (not re-tuned): accuracy 68.1% / 71.5% / 71.3%. Wrong per upload 4.7% / 5.4% / 4.7%.
- v2 vs teammate, wrong per upload: −0.7 points (95% CI −1.5 to −0.2). v2 vs step 50 accuracy: +3.2 points (CI +1.5 to +4.9).
- Gulls: the system is right on 35% of gull images. In 10 of the 68 the CLIP and specialist agree on a wrong answer and the VLM cannot overrule them. In 18 the VLM is right but its `token_prob` is below 0.8, and right and wrong VLM answers have similar `token_prob` values, so a lower threshold adds both.

## Caveats
- The boosted species groups in `configs/per_class_v2.json` were chosen by looking at val_v2, so v2's numbers are somewhat optimistic.
- Gull and woodpecker groups have 44–68 val images each: single species numbers move by several points by chance.
- The thresholds 0.8 / 0.95 were chosen for the old VLM. They must be re-chosen for v2 with nested cross-validation (`scripts/select_rule.py`) before we claim a final number.
- Usage weighting assumes the hidden test is spread like the app's uploads. The task text does not say this.
