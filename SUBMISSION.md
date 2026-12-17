# CVCY-VLM4: what is delivered, in the order of the assignment

Maryam Sayed, December 2026

| # | The assignment asks for | File |
|---|---|---|
| 1 | Repository with `README.md` | [`README.md`](README.md) |
| 2 | `split.py` | [`split.py`](split.py), writes `data/split_v2.csv` |
| 3 | `train.py` | [`train.py`](train.py) with a config in `configs/`; the shipped VLM v2 was trained by [`old/train.py`](old/train.py) |
| 4 | `predict.py --images DIR --out vlm.jsonl` | [`predict.py`](predict.py): the VLM and BioCLIP-2 |
| 5 | `fuse.py --components DIR --vlm vlm.jsonl --out final.jsonl` | [`fuse.py`](fuse.py): joins the two |
| 6 | Weights | `weights/adapter_v2/` (LoRA adapter, 67 MB) and `weights/combine/params.json`. The base models, Qwen/Qwen3-VL-2B-Instruct and imageomics/bioclip-2, are downloaded on the first run |
| 7 | `data_issues.csv`: affected ids, issue, evidence | [`old/data_issues.csv`](old/data_issues.csv) |
| 8 | Report, at most 8 pages | [`report/final_report.pdf`](report/final_report.pdf) (5 pages) |

## Run on the hidden set

GPU with 8 GB, from this folder. `IMAGES` holds the photos; `COMPONENTS` (optional) holds `hidden_clip.jsonl` and `hidden_specialist.jsonl`.

```
uv sync
uv run python predict.py --images IMAGES --out vlm.jsonl
uv run python fuse.py --components COMPONENTS --vlm vlm.jsonl --out final.jsonl
```

## Where each task is answered

| Task | Report | README |
|---|---|---|
| 1. Users or numbers? | Section 1 | Section 3; `old/README.md` Section 5 |
| 2. Make the data trustworthy | Section 2 | Section 3; `old/README.md` Sections 3, 4 |
| 3. Fine-tune your own VLM | Sections 3, 5 | Section 4; `old/README.md` Section 6 |
| 4. Decide | Section 4 | Section 5 |
| 5. Limits | Section 6 | Section 6 |

The first delivery is kept as it was in [`old/`](old/README.md). Evidence for the new part: `results/EXPERIMENTS.md` (every run, also the failed ones) and the files in `results/`.

The photos (`data/images/`) belong to the assignment and are not included. Copy them there before training or checking.
