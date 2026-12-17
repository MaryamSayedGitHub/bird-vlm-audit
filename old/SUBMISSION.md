# CVCY-VLM4: what is delivered, in the order of the assignment

Maryam Sayed, December 2026

| # | The assignment asks for | File |
|---|---|---|
| 1 | Repository with `README.md` | [`README.md`](README.md) |
| 2 | `split.py` | [`split.py`](split.py), writes `data/split_v2.csv` |
| 3 | `train.py` | [`train.py`](train.py), with [`my_vlm.py`](my_vlm.py) and `configs/per_class_v2.json` |
| 4 | `predict.py --images DIR --out vlm.jsonl` | [`predict.py`](predict.py), with [`my_vlm.py`](my_vlm.py) |
| 5 | `fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl` | [`fuse.py`](fuse.py) |
| 6 | Weights | `weights/adapter_v2/` (LoRA adapter, 67 MB). The base model, Qwen/Qwen3-VL-2B-Instruct, is downloaded on the first run |
| 7 | `data_issues.csv`: affected ids, issue, evidence | [`data_issues.csv`](data_issues.csv) |
| 8 | Report, at most 8 pages | [`docs/final/final_report.pdf`](docs/final/final_report.pdf) (6 pages) |

## Run on the hidden set

GPU with 8 GB, from this folder. `IMAGES` holds the photos, `COMPONENTS` holds `hidden_clip.jsonl` and `hidden_specialist.jsonl`.

```
uv sync
uv run python predict.py --images IMAGES --out vlm.jsonl
uv run python fuse.py --components COMPONENTS --vlm vlm.jsonl --out final.jsonl
```

## Where each task is answered

| Task | Report | README |
|---|---|---|
| 1. Users or numbers? | Section 1 | Section 5 |
| 2. Make the data trustworthy | Section 2 | Sections 3, 4 |
| 3. Fine-tune your own VLM | Section 3 | Section 6 |
| 4. Decide | Section 4 | Section 7 |
| 5. Limits | Section 5 | Sections 8, 9 |

Evidence: `docs/NUMBERS.md` (every number with its command), `EXPERIMENTS.md` (every late experiment, also the failed ones), `v3/` and `investigation/` (the scripts and their results).

The photos (`data/images/`) belong to the assignment and are not included. Copy them there before training.
