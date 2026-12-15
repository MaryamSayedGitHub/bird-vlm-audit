# CVCY-VLM4 kit

See the task description (`CVCY-VLM4.pdf`) for what is expected.

| Path | Content |
|---|---|
| `data/images/` | `<image_id>.jpg` |
| `data/metadata.csv` | `image_id`, `observation_id`, `observer_id`, `date`, `region` (rounded to 5 degrees), `species`, `split` (`train` / `val`) |
| `taxonomy.csv` | The 25 species: scientific name, common name, synonyms |
| `schema.json` | The VLM answer format |
| `app_uploads.csv` | Uploads per species in the app last year |
| `components/` | Predictions on `val` of the three components: `val_clip.jsonl`, `val_specialist.jsonl`, `val_base_vlm.jsonl` (the VLM before fine-tuning) and `val_teammate_vlm.jsonl` (after) |
| `fusion/fuse.py` | The current fusion rule and its evaluation |
| `vlm/` | The VLM component: `predict.py`, `common.py`, `config.yaml` (model, abstention threshold) |
| `teammate/` | The teammate's `train.py`, `field_marks.json`, `train_log.csv`, `adapter/` and `notes.md` |

Each component line is `{"image_id", "species", ...}`, with `"species": ""` meaning "not sure".

Quick start (GPU with 8 GB, model at most 2B parameters):

```bash
uv run python predict.py --images data/images --out out/vlm.jsonl --adapter weights/adapter_v2
uv run python fuse.py --components components --vlm out/vlm.jsonl --out out/final.jsonl
```

`predict.py` writes one VLM answer per image. `fuse.py` (root) combines it with the CLIP and specialist predictions
and is the file that runs on the hidden set. `fusion/fuse.py` is an older copy with a different rule; do not use it.

## Which adapter

- `weights/adapter_v2/`: **the adapter to use.** Finished: 4,440 training images, 555 steps. Trained on the observer-disjoint `split_v2`.
- `weights/adapter/` (v1): **not finished.** It stopped at step 50 of a planned 156, and its log is damaged. Kept for reference only.
- `teammate/adapter/`: the teammate's model. Its stated confidence is always 0.95, so its `abstain_below` setting never abstains.

Numbers and the full history are in `PROGRESS.md`.

The CLIP and specialist components are given as predictions only; their models are not part of the kit.

## My work (audit + fine-tune)

- `report/model_results_report.pdf`: model results, threshold choice, why users see more wrong suggestions.
- `report/progress_report_.pdf`: data audit (duplicates, near-duplicate images, issues in `data_issues.csv`).
- `PROGRESS.md`: the full order of work, every number with its source file, and what is still open.

Commands used to build the v2 adapter and the submission (run from the project root):

```
uv run python split.py --out data/split_v2.csv
uv run python train.py --per-class configs/per_class_v2.json --out weights/adapter_v2
uv run python predict.py --images data/images --ids data/val_v2_ids.txt --adapter weights/adapter_v2 --out out/val_v2_adapter_v2.jsonl
uv run python fuse.py --components components --vlm out/val_v2_adapter_v2.jsonl --out out/fused.jsonl
```

Note: `fuse.py` defaults are `--t-vote 0.8 --t-solo 0.95`, the values used for the evaluation in `PROGRESS.md`.
