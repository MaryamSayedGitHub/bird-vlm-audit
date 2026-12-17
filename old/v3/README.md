# v3: experiments to improve the system

Scripts for the prompt, learning-rate, full-training and fusion experiments. The delivered system does not need them: it uses `weights/adapter_v2` and `fuse.py` (0.5 / 0.8). Results are in `docs/NUMBERS.md` sections 12 to 21.

Run all commands from the project root. Each training run is saved in `weights/experiments/<name>/`. Use the GPU for one job at a time.

## 1. Short experiments (GPU, about 28 minutes each)

Check the images first, without the GPU. The three "must be 0" counts must be 0:
```
.venv\Scripts\python.exe v3\03_train_variant.py --out weights\experiments\prompt_orig --prompt orig --max-per-class 40 --dry-run
```
Start the GPU monitor in a second terminal. It stops the training safely if the GPU stays at 85 C or more for one minute:
```
.venv\Scripts\python.exe v3\02_monitor_gpu.py --exp weights\experiments\prompt_orig
```
Train on 1,000 images. Other runs change `--prompt` (`short`, `expert`) or `--lr` (`5e-5`, `2e-4`) and `--out`. Add `--resume` to continue a stopped run:
```
.venv\Scripts\python.exe v3\03_train_variant.py --out weights\experiments\prompt_orig --prompt orig --max-per-class 40
```
Evaluate on the dev set (500 images). Result: `investigation\results\13_dev_<name>.txt`:
```
.venv\Scripts\python.exe v3\04_eval_dev.py --adapter weights\experiments\<name> --compare weights\experiments\prompt_orig\dev_predictions.jsonl
```

## 2. Full training, adapter_v3 (GPU, about 5.5 hours)

Build the image list (CPU; 10,092 images):
```
.venv\Scripts\python.exe v3\05_make_full_train_list.py
```
Start the monitor on the same folder, then train. The training refuses to start without the monitor. `--max-minutes 90` splits it into sessions; continue with `--resume` until `done: step 1261/1261`:
```
.venv\Scripts\python.exe v3\02_monitor_gpu.py --exp weights\experiments\adapter_v3
.venv\Scripts\python.exe v3\06_final_train.py --out weights\experiments\adapter_v3 --max-minutes 90
```
Compare v3 with v2 on `val_v2`. It runs once and refuses to run again if `investigation\results\14_final_eval.txt` exists. Outcome: v2 is shipped.
```
.venv\Scripts\python.exe v3\07_final_eval.py --adapter weights\experiments\adapter_v3
```

## 3. Fusion and thresholds

Choose the images (CPU; 358 images), run v2 on them (GPU, about 4 minutes), then tune (CPU):
```
.venv\Scripts\python.exe v3\09_make_fusion_set.py
.venv\Scripts\python.exe predict.py --images data\images --ids investigation\results\14_fusion_ids.txt --adapter weights\adapter_v2 --out weights\experiments\fusion\v2_predictions.jsonl
.venv\Scripts\python.exe v3\10_smart_fusion.py
```
Compare the chosen thresholds with 0.8 / 0.95 on `val_v2`, weighted by app usage (CPU, runs once). Outcome then: 0.7 / 0.8; changed to 0.5 / 0.8 on 2026-12-16 (`docs/NUMBERS.md` section 24).
```
.venv\Scripts\python.exe v3\11_usage_final.py
```

## 4. Delivered system

Hidden-set check (GPU, about 2 minutes; expected last line `8/8 passed`) and all delivery numbers (CPU):
```
.venv\Scripts\python.exe v3\12_hidden_check.py
.venv\Scripts\python.exe v3\13_delivery_numbers.py
```

## 5. Optional: charts on Weights & Biases

Needs a separate environment with `wandb` installed and a W&B login. Only numbers from the log files are sent:
```
<wandb environment>\Scripts\python.exe v3\08_wandb_upload.py --exp weights\experiments\adapter_v3
```

## 6. Teammate's claims, data problems, error examples and training targets (CPU)

```
.venv\Scripts\python.exe v3\14_claims_and_data.py
.venv\Scripts\python.exe v3\15_error_examples.py
.venv\Scripts\python.exe v3\16_training_targets.py
```

## Other models

A short comparison with Qwen3.5-2B and MiniCPM-V-4.7-1B: see [`models/README.md`](models/README.md).

## 7. Data-audit counts and the report (CPU)

Count the data problems again from the images and the metadata (about 30 seconds), and build `docs/final/final_report.pdf` from `docs/final/final_report.md`:
```
.venv\Scripts\python.exe v3\18_audit_counts.py
.venv\Scripts\python.exe v3\17_build_report.py
```
