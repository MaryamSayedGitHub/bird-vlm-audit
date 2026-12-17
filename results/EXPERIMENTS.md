# EXPERIMENTS: does the model improve when the vision part learns too?

Earlier runs trained LoRA on the language part only. Here the vision part and the projector learn too; photos, order, prompt and settings stay the same.

**Rule, fixed before the first run.** Stage 1 is a success only if the 95% interval of the paired accuracy difference on the 500 dev photos, against the language-only run on the same 1,000 photos (74.4%), is above 0. Otherwise the result is "not shown with 1,000 photos".

**Rule for settings, fixed before their first run.** `exp_scale`, `exp_vary` and `exp_epochs2` each change one setting of `stage1_1000`. A setting is accepted only if the 95% interval of the paired dev accuracy difference against `stage1_1000` is above 0. `val_v2` is not used to choose.

**Rule for the crop, fixed before its first run.** `exp_crop` follows the settings rule above, with the photos cut around the bird. `crop_test` (no training) is only a hint and cannot accept the crop.

## Log (written by the scripts, also for failed runs)

- 2026-12-16 23:19 smoke: started. settings: {"photos": {"per_species": 1, "leave_out_observers_of": "dev_ids.txt"}, "lora": ["vision", "projector", "language"], "rank": 16, "alpha": 32, "dropout": 0.05, "lr": 0.0001, "epochs": 1, "accum": 8, "seed": 0}
- 2026-12-16 23:21 smoke: training done. learns: vision, projector, language; photos 25, steps 3, 1.0 min, 1.84 s per photo, peak memory 3.90 GiB used, 6.53 GiB reserved
- 2026-12-16 23:25 stage1_1000: started. settings: {"photos": {"per_species": 40, "leave_out_observers_of": "dev_ids.txt"}, "lora": ["vision", "projector", "language"], "rank": 16, "alpha": 32, "dropout": 0.05, "lr": 0.0001, "epochs": 1, "accum": 8, "seed": 0}
- 2026-12-16 23:35 stage1_1000: stopped at step 22/125: the GPU was too hot (STOP file)
- 2026-12-16 23:45 stage1_1000: continued. settings: {"photos": {"per_species": 40, "leave_out_observers_of": "dev_ids.txt"}, "lora": ["vision", "projector", "language"], "rank": 16, "alpha": 32, "dropout": 0.05, "lr": 0.0001, "epochs": 1, "accum": 8, "seed": 0}
- 2026-12-17 00:22 stage1_1000: training done. learns: vision, projector, language; photos 1000, steps 125, 46.5 min, 2.33 s per photo, peak memory 3.91 GiB used, 6.61 GiB reserved
- 2026-12-17 00:48 stage1_1000: evaluation. dev, VLM alone accuracy 0.744 -> 0.748, +0.4 points [-2.0, +2.8]; not shown with 1,000 photos; val_v2, VLM alone accuracy 0.733 -> 0.752, +1.9 points [-0.3, +4.1]; system by usage, accuracy 0.551 -> 0.566, +1.5 [+0.1, +3.5]; system by usage, error 0.241 -> 0.223, -1.8 [-4.1, +0.7]
- 2026-12-17 01:15 stage2_v2: started. settings: {"photos": {"per_species_file": "per_class_v2.json"}, "lora": ["vision", "projector", "language"], "rank": 16, "alpha": 32, "dropout": 0.05, "lr": 0.0001, "epochs": 1, "accum": 8, "seed": 0}
- 2026-12-17 01:43 bird size: v2 (language only, 4,440 photos), all species: smaller 82.7%, larger 88.3%, -5.6 [-10.3, -1.0]; v2 (language only, 4,440 photos), the 9 hard species: smaller 70.1%, larger 72.6%, -2.4 [-13.8, +8.7]; stage1_1000 (vision too, 1,000 photos), all species: smaller 75.4%, larger 79.9%, -4.5 [-8.7, -0.4]; stage1_1000 (vision too, 1,000 photos), the 9 hard species: smaller 55.6%, larger 54.7%, +0.9 [-7.2, +9.4]
- 2026-12-17 04:20 stage2_v2: training done. learns: vision, projector, language; photos 4440, steps 555, 184.4 min, 2.26 s per photo, peak memory 3.91 GiB used, 5.93 GiB reserved
- 2026-12-17 09:03 stage2_v2: evaluation. val_v2, VLM alone accuracy 0.812 -> 0.849, +3.7 points [+0.9, +6.6]; system by usage, accuracy 0.665 -> 0.694, +2.9 [-0.8, +6.7]; system by usage, error 0.174 -> 0.173, -0.1 [-3.6, +3.6]
- 2026-12-17 09:40 combine: v2 + BioCLIP-2, lambda 2: accuracy 65.0% -> 87.3%, error 18.0% -> 2.3%
- 2026-12-17 09:47 system v2 + BioCLIP-2: 200 photos, p50 0.68 s per photo (batch 8), peak GPU memory 4.30 GiB used, 4.88 GiB reserved; same answer as combine.py from saved answers: 200/200 (VLM alone: 200/200)
- 2026-12-17 10:02 combine: v2 + BioCLIP-2, lambda 2: accuracy 65.0% -> 87.3%, error 18.0% -> 2.3%
- 2026-12-17 10:10 delivery check: 25 lines for 25 files, broken file -> '', same answer as system.py 23/24, 71 s in all: FAILED
- 2026-12-17 10:13 delivery check: 25 lines for 25 files, broken file -> '', same answer as system.py 24/24, 67 s in all: PASSED
