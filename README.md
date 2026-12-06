# CVCY-VLM4 kit

See the task description (`CVCY-VLM4.pdf`) for what is expected.

| Path | Content |
|---|---|
| `data/images/` | `<image_id>.jpg` |
| `data/metadata.csv` | `image_id`, `observation_id`, `observer_id`, `date`, `region` (rounded to 5 degrees), `species`, `split` (`train` / `val`) |
| `data/ATTRIBUTION.csv` | Photo credits and licences (iNaturalist, CC0 / CC-BY / CC-BY-NC) |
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
