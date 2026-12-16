# Other VLMs: a short comparison with Qwen3-VL-2B

Do other small open-weight VLMs do better than Qwen3-VL-2B after the same short training? Every model gets the same 1,000 training images, prompt, target and settings, and is scored on the same 500 dev images. `val_v2` is not used. The delivered system does not need these files.

| Folder | Model | Role |
|---|---|---|
| `qwen3_vl_2b/` | Qwen/Qwen3-VL-2B-Instruct | Reference. Its short training is `weights/experiments/prompt_orig`, done earlier |
| `qwen3_5_2b/` | Qwen/Qwen3.5-2B | Candidate |
| `minicpm_v4_7_1b/` | openbmb/MiniCPM-V-4.7-1B | Candidate |

`loader.py` in each folder holds the model name, its fixed revision and its LoRA layers; loading and answering are in `my_vlm.py`. `train.py` is the same file in both candidate folders. Every run, also a failed one, adds a line to `investigation/results/14_models.txt`.

Run from the project root, with one job at a time on the GPU. Replace `<model>` with a folder name:

```
.venv\Scripts\python.exe v3\models\count_params.py
.venv\Scripts\python.exe v3\models\eval_dev.py --model qwen3_vl_2b
.venv\Scripts\python.exe v3\models\<model>\train.py --dry-run
.venv\Scripts\python.exe v3\models\<model>\train.py --smoke
.venv\Scripts\python.exe v3\02_monitor_gpu.py --exp weights\experiments\<model>
.venv\Scripts\python.exe v3\models\<model>\train.py
.venv\Scripts\python.exe v3\models\eval_dev.py --model <model>
.venv\Scripts\python.exe v3\models\compare.py
```

The monitor runs in a second terminal during the training. It stops the training safely if the GPU stays at 85 C or more for one minute; continue with `train.py --resume`.
