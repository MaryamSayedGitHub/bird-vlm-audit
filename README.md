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

Quick start (GPU with 6-8 GB):

```bash
python fusion/fuse.py --vlm components/val_base_vlm.jsonl --out /tmp/base.jsonl
python vlm/predict.py --images data/images --out /tmp/vlm.jsonl --adapter teammate/adapter
```

The CLIP and specialist components are given as predictions only; their models are not part of the kit.

## My work (audit + fine-tune)

- `report/model_results_report.pdf`: model results, threshold choice, why users see more wrong suggestions.
- `report/progress_report_.pdf`: data audit (duplicates, near-duplicate images, issues in `data_issues.csv`).
- `weights/adapter/`: my LoRA adapter (about 175 optimizer steps).

```
uv run python split.py --out data/split_v2.csv
uv run python train.py --max-per-class 50 --out weights/adapter
uv run python predict.py --images data/images --ids data/val_v2_ids.txt --out out/val_v2_mine.jsonl
uv run python fusion/fuse.py --vlm out/val_v2_mine.jsonl --out out/fused.jsonl --min-prob 0.6
```
