# EXPERIMENTS: attempts to improve the delivered system

Baseline and fallback: v2 with `fuse.py` at 0.5 / 0.8. Nothing here is in the delivered system unless `fuse.py` or the README says so. Every experiment is listed, also the failed ones.

## Rules, fixed before the first run

- **No hidden-set data.** It was never available, and nothing here asks for it.
- **Images: 894.** `val_v2` (536) and the 358 threshold-tuning images. v2 was trained on none of them. The two parts share no observer.
- **Nested cross-validation.** 5 folds without shared observers, repeated with 5 seeds. Everything that is learned or chosen (calibration, weights, thresholds, stacking) uses the other 4 folds.
- **Two numbers, always together:** accuracy and error when answering, weighted by app usage. 95% intervals resample observers within each species.
- **Main comparison:** utility = accuracy − 2 × wrong per upload, against the baseline on the same images. An idea counts as better only if accuracy is higher, error is not higher, and the interval of the utility gain is above 0.
- **Operating points.** Each method is measured at several prices of a wrong answer (lambda). A higher lambda means more "not sure".

## Limits of this comparison

- Many ideas are compared on the same 894 images, so the best result looks better than it is. Choosing the winner is not inside the nested cross-validation.
- The 358 images are easier: v2 saw other photos by most of their observers. The `val_v2` columns show the harder part alone.
- v2 itself was shaped by `val_v2` (choice of the boosted species).
- The weights are extreme: the 23 Song Sparrow photos carry 14% of the score.
- The app-usage prior helps only if the test follows the app. The columns "not weighted" show the price if it does not.

## Could BioCLIP-2 already know these photos?

Its training data includes iNaturalist photos, from a GBIF snapshot of 2024-05-01 ([dataset card](https://huggingface.co/datasets/imageomics/TreeOfLife-200M)), and the model was published on 2025-05-27. 760 of the 894 photos are dated June 2025 or later, so it cannot have seen them, unless the user typed a wrong date. The accuracy on these photos, the paired comparisons with and without the VLM, and the gulls are in `investigation/results/15_backbone_checks.txt` (command: `v3/24_backbone_checks.py`).

## Results

Commands: `.venv\Scripts\python.exe v3\21_fusion_lab.py`, then `.venv\Scripts\python.exe v3\23_experiments_table.py`, which writes the part below. Source: `investigation/results/15_fusion_lab.csv`.

<!-- results:start -->
**42 methods and 295 operating points were measured here**, in addition to the fixed settings of `fuse.py`. All numbers in percent or percentage points.

### Baseline

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| B | fuse.py with fixed thresholds | 0.5/0.8 | 65.0 [58.6, 72.7] | 18.0 [11.0, 24.4] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 66.5 / 17.4 | 80.4 / 6.0 | reference |
| B | fuse.py with fixed thresholds | 0.7/0.8 | 57.7 [51.0, 65.5] | 14.8 [8.4, 21.1] | −7.3 [−10.9, −4.3] | −3.2 [−7.2, +0.3] | +1.2 [−6.3, +9.4] | 58.1 / 16.3 | 77.2 / 5.0 | no clear difference |
| B | fuse.py with fixed thresholds | 0.8/0.95 | 53.1 [46.7, 61.0] | 13.9 [7.0, 20.7] | −11.9 [−16.8, −7.7] | −4.1 [−8.6, +0.0] | −0.5 [−9.8, +9.0] | 53.2 / 15.0 | 75.1 / 4.4 | no clear difference |
| B | fuse.py with fixed thresholds | always answer | 73.5 [67.5, 80.7] | 26.5 [19.4, 32.5] | +8.5 [+5.1, +12.0] | +8.5 [+4.5, +12.5] | −16.0 [−25.4, −6.0] | 74.5 / 25.6 | 85.8 / 14.2 | worse |
| G1 | gated rule, both thresholds chosen in the training folds | lambda 0.5 | 70.1 [63.7, 78.2] | 23.1 [16.2, 29.1] | +5.1 [+2.5, +8.3] | +5.1 [+2.3, +8.1] | −8.4 [−15.2, −1.7] | 70.8 / 22.0 | 83.9 / 10.1 | worse |
| G1 | gated rule, both thresholds chosen in the training folds | lambda 0.75 | 69.4 [63.1, 77.3] | 21.4 [14.5, 27.6] | +4.4 [+2.1, +7.3] | +3.4 [+1.1, +6.1] | −4.9 [−10.9, +0.8] | 70.1 / 20.4 | 83.3 / 8.7 | no clear difference |
| G1 | gated rule, both thresholds chosen in the training folds | lambda 1 | 68.1 [61.8, 75.8] | 21.1 [14.2, 27.3] | +3.0 [+1.3, +5.4] | +3.1 [+0.9, +5.8] | −4.9 [−10.4, +0.1] | 68.8 / 19.9 | 82.4 / 8.0 | no clear difference |
| G1 | gated rule, both thresholds chosen in the training folds | lambda 1.5 | 63.2 [56.8, 70.7] | 18.2 [11.2, 24.7] | −1.8 [−4.4, +1.0] | +0.2 [−0.7, +1.1] | −1.4 [−4.4, +1.8] | 62.8 / 17.9 | 80.2 / 6.1 | no clear difference |
| G1 | gated rule, both thresholds chosen in the training folds | lambda 2 | 59.1 [52.8, 66.6] | 17.1 [10.1, 23.7] | −5.9 [−9.5, −2.6] | −0.9 [−3.1, +1.0] | −1.7 [−7.1, +3.6] | 58.7 / 17.5 | 78.1 / 5.6 | no clear difference |
| G1 | gated rule, both thresholds chosen in the training folds | lambda 3 | 54.9 [48.7, 62.6] | 16.4 [9.4, 23.0] | −10.1 [−14.6, −6.3] | −1.6 [−5.1, +1.3] | −3.0 [−10.6, +4.4] | 54.1 / 17.5 | 75.9 / 5.0 | no clear difference |
| G1 | gated rule, both thresholds chosen in the training folds | lambda 5 | 53.4 [47.1, 61.3] | 15.5 [8.6, 22.2] | −11.6 [−16.6, −7.6] | −2.5 [−6.8, +1.2] | −2.6 [−11.4, +6.2] | 53.1 / 17.1 | 74.1 / 4.7 | no clear difference |

### 1. Calibration

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| P0 | product of experts without calibration | lambda 0.5 | 72.0 [65.9, 79.6] | 27.0 [19.6, 33.0] | +7.0 [+2.8, +11.3] | +9.0 [+3.6, +14.1] | −17.8 [−30.3, −4.1] | 72.2 / 26.3 | 85.5 / 13.7 | worse |
| P0 | product of experts without calibration | lambda 0.75 | 71.1 [65.0, 78.6] | 26.7 [19.4, 32.8] | +6.1 [+2.2, +10.0] | +8.7 [+3.4, +13.6] | −17.1 [−29.4, −4.2] | 71.3 / 25.9 | 85.2 / 12.9 | worse |
| P0 | product of experts without calibration | lambda 1 | 70.1 [63.8, 77.8] | 26.7 [19.2, 32.8] | +5.1 [+1.3, +9.0] | +8.6 [+3.2, +13.6] | −17.3 [−29.7, −4.1] | 71.0 / 25.6 | 84.2 / 12.4 | worse |
| P0 | product of experts without calibration | lambda 1.5 | 69.7 [63.4, 77.5] | 25.6 [18.3, 31.7] | +4.7 [+0.9, +8.6] | +7.6 [+2.4, +12.5] | −14.8 [−26.2, −2.5] | 70.8 / 24.7 | 83.5 / 11.6 | worse |
| P0 | product of experts without calibration | lambda 2 | 69.6 [63.3, 77.4] | 23.4 [16.6, 29.8] | +4.6 [+0.8, +8.5] | +5.4 [−0.2, +10.9] | −9.5 [−22.0, +3.9] | 70.7 / 23.4 | 83.1 / 10.7 | no clear difference |
| P0 | product of experts without calibration | lambda 3 | 69.2 [62.9, 76.9] | 22.0 [15.3, 28.1] | +4.2 [+0.4, +8.1] | +4.0 [−1.5, +9.3] | −6.3 [−18.2, +6.4] | 70.3 / 21.5 | 82.5 / 10.2 | no clear difference |
| P0 | product of experts without calibration | lambda 5 | 67.0 [60.4, 75.2] | 21.0 [14.3, 27.7] | +2.0 [−1.9, +5.8] | +3.0 [−2.3, +8.0] | −5.1 [−16.4, +7.0] | 67.5 / 20.6 | 81.3 / 9.2 | no clear difference |
| P1 | product of experts, calibrated (temperature and offset per component) | lambda 0.5 | 70.0 [63.6, 78.0] | 22.2 [15.0, 28.4] | +5.0 [+2.2, +8.2] | +4.2 [+1.5, +7.2] | −6.4 [−13.2, +0.7] | 71.0 / 21.2 | 84.6 / 7.8 | no clear difference |
| P1 | product of experts, calibrated (temperature and offset per component) | lambda 0.75 | 68.7 [62.1, 76.5] | 21.1 [14.3, 27.3] | +3.7 [+1.4, +6.6] | +3.1 [−0.1, +6.6] | −4.5 [−12.2, +2.9] | 69.5 / 20.2 | 83.2 / 6.9 | no clear difference |
| P1 | product of experts, calibrated (temperature and offset per component) | lambda 1 | 67.2 [60.6, 75.1] | 20.8 [14.1, 27.0] | +2.2 [−0.2, +4.9] | +2.8 [−1.0, +6.6] | −4.6 [−12.4, +3.5] | 68.3 / 19.7 | 82.2 / 6.6 | no clear difference |
| P1 | product of experts, calibrated (temperature and offset per component) | lambda 1.5 | 63.5 [57.0, 71.4] | 19.3 [12.7, 25.5] | −1.5 [−5.1, +1.9] | +1.3 [−3.3, +5.3] | −3.4 [−11.9, +6.1] | 63.2 / 18.3 | 80.4 / 6.0 | no clear difference |
| P1 | product of experts, calibrated (temperature and offset per component) | lambda 2 | 61.8 [55.5, 69.8] | 18.8 [12.2, 24.9] | −3.2 [−6.8, +0.4] | +0.8 [−3.7, +4.5] | −3.2 [−11.2, +5.9] | 61.5 / 17.8 | 79.1 / 5.5 | no clear difference |
| P1 | product of experts, calibrated (temperature and offset per component) | lambda 3 | 58.1 [51.9, 65.9] | 16.9 [10.2, 23.2] | −6.9 [−11.1, −3.2] | −1.1 [−5.5, +2.3] | −1.9 [−9.8, +6.8] | 55.7 / 17.3 | 77.1 / 4.7 | no clear difference |
| P1 | product of experts, calibrated (temperature and offset per component) | lambda 5 | 55.0 [48.8, 62.6] | 12.8 [7.2, 18.5] | −10.0 [−14.6, −6.0] | −5.2 [−9.8, −1.0] | +2.4 [−7.4, +12.2] | 52.9 / 13.5 | 75.0 / 3.6 | no clear difference |
| P2 | P1 + confusion table (which species are mixed up) | lambda 0.5 | 73.1 [67.3, 80.0] | 25.1 [18.7, 30.7] | +8.1 [+3.8, +12.6] | +7.1 [+2.5, +11.8] | −12.5 [−23.3, −0.7] | 74.8 / 23.2 | 84.4 / 14.0 | worse |
| P2 | P1 + confusion table (which species are mixed up) | lambda 0.75 | 71.5 [65.8, 78.9] | 23.0 [17.0, 28.7] | +6.5 [+2.7, +10.4] | +5.0 [+0.1, +9.7] | −7.7 [−18.1, +3.4] | 72.9 / 20.7 | 84.0 / 12.3 | no clear difference |
| P2 | P1 + confusion table (which species are mixed up) | lambda 1 | 70.2 [64.3, 77.7] | 20.9 [14.7, 26.9] | +5.1 [+1.7, +8.8] | +2.9 [−2.5, +7.7] | −3.5 [−14.1, +8.2] | 71.7 / 18.4 | 83.3 / 10.7 | no clear difference |
| P2 | P1 + confusion table (which species are mixed up) | lambda 1.5 | 66.0 [59.9, 73.7] | 18.2 [11.2, 24.5] | +0.9 [−2.1, +4.3] | +0.2 [−5.4, +5.0] | +0.1 [−9.9, +11.4] | 67.1 / 16.0 | 81.1 / 8.5 | no clear difference |
| P2 | P1 + confusion table (which species are mixed up) | lambda 2 | 61.8 [55.7, 69.1] | 17.6 [10.2, 24.4] | −3.2 [−6.0, −0.8] | −0.4 [−6.1, +4.4] | −1.1 [−10.7, +10.0] | 63.2 / 15.2 | 79.5 / 7.4 | no clear difference |
| P2 | P1 + confusion table (which species are mixed up) | lambda 3 | 57.1 [51.1, 64.3] | 15.5 [8.4, 22.0] | −7.9 [−11.4, −4.9] | −2.5 [−7.8, +1.8] | −0.3 [−8.9, +9.9] | 56.5 / 12.9 | 76.8 / 5.8 | no clear difference |
| P2 | P1 + confusion table (which species are mixed up) | lambda 5 | 51.0 [45.0, 58.5] | 11.4 [5.5, 17.0] | −14.0 [−18.6, −9.9] | −6.6 [−12.0, −1.8] | +1.4 [−8.7, +12.4] | 51.6 / 8.9 | 73.7 / 3.8 | no clear difference |

### 2. Threshold per group

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | gated rule, own thresholds for gulls | lambda 0.5 | 71.7 [65.5, 79.1] | 23.0 [16.1, 29.2] | +6.7 [+3.7, +9.9] | +5.0 [+2.0, +8.3] | −7.6 [−15.2, −0.6] | 72.6 / 22.0 | 84.2 / 10.1 | worse |
| T1 | gated rule, own thresholds for gulls | lambda 0.75 | 70.8 [64.4, 78.5] | 22.3 [15.3, 28.5] | +5.8 [+2.9, +9.0] | +4.3 [+1.6, +7.4] | −6.3 [−13.2, +0.2] | 71.6 / 21.4 | 83.7 / 9.1 | no clear difference |
| T1 | gated rule, own thresholds for gulls | lambda 1 | 69.5 [63.3, 77.0] | 22.0 [15.0, 28.3] | +4.5 [+2.0, +7.1] | +4.0 [+1.6, +7.0] | −6.3 [−12.4, −0.5] | 70.3 / 20.9 | 82.8 / 8.4 | worse |
| T1 | gated rule, own thresholds for gulls | lambda 1.5 | 62.8 [56.7, 70.0] | 20.0 [13.1, 26.5] | −2.2 [−4.7, +0.0] | +2.0 [+0.7, +3.7] | −5.1 [−9.2, −1.8] | 62.1 / 19.6 | 80.2 / 6.5 | worse |
| T1 | gated rule, own thresholds for gulls | lambda 2 | 58.0 [51.8, 65.5] | 18.2 [11.1, 24.8] | −7.0 [−10.8, −3.8] | +0.2 [−1.6, +2.0] | −4.3 [−9.4, +0.4] | 57.3 / 18.5 | 78.0 / 5.8 | no clear difference |
| T1 | gated rule, own thresholds for gulls | lambda 3 | 55.2 [49.0, 63.0] | 16.3 [9.3, 22.8] | −9.8 [−14.2, −6.1] | −1.7 [−4.9, +1.1] | −2.7 [−9.8, +4.4] | 54.6 / 17.4 | 75.9 / 5.0 | no clear difference |
| T1 | gated rule, own thresholds for gulls | lambda 5 | 53.7 [47.4, 61.6] | 15.4 [8.6, 22.0] | −11.3 [−16.0, −7.4] | −2.6 [−6.9, +1.1] | −2.3 [−11.0, +6.5] | 53.5 / 17.0 | 74.2 / 4.7 | no clear difference |
| T2 | P3, own threshold for gulls | lambda 0.5 | 75.6 [70.5, 81.3] | 19.7 [14.4, 24.9] | +10.6 [+5.8, +15.1] | +1.7 [−3.9, +6.9] | +2.2 [−10.1, +15.4] | 76.7 / 19.2 | 82.5 / 13.8 | no clear difference |
| T2 | P3, own threshold for gulls | lambda 0.75 | 73.3 [68.1, 79.2] | 17.8 [12.8, 23.2] | +8.3 [+3.6, +12.8] | −0.2 [−5.8, +5.2] | +5.0 [−7.5, +18.0] | 75.0 / 17.5 | 80.7 / 11.9 | no clear difference |
| T2 | P3, own threshold for gulls | lambda 1 | 71.1 [65.7, 77.3] | 15.8 [10.9, 20.9] | +6.1 [+1.4, +10.5] | −2.3 [−7.7, +3.0] | +8.1 [−3.8, +20.6] | 72.7 / 15.5 | 79.1 / 9.9 | no clear difference |
| T2 | P3, own threshold for gulls | lambda 1.5 | 64.7 [58.9, 71.7] | 13.6 [8.9, 18.6] | −0.3 [−4.1, +3.4] | −4.4 [−9.6, +0.6] | +7.8 [−2.7, +18.7] | 66.1 / 13.5 | 76.7 / 8.1 | no clear difference |
| T2 | P3, own threshold for gulls | lambda 2 | 58.6 [52.8, 66.0] | 8.7 [4.9, 12.8] | −6.4 [−9.9, −3.1] | −9.3 [−14.6, −4.1] | +11.0 [+0.6, +21.0] | 59.4 / 8.8 | 74.5 / 5.5 | clear trade-off: fewer errors, lower accuracy |
| T2 | P3, own threshold for gulls | lambda 3 | 54.3 [48.6, 61.6] | 7.0 [3.5, 11.1] | −10.7 [−14.1, −7.5] | −11.0 [−16.2, −5.3] | +9.7 [−1.5, +20.1] | 54.3 / 7.1 | 71.7 / 4.0 | no clear difference |
| T2 | P3, own threshold for gulls | lambda 5 | 46.6 [41.1, 53.4] | 4.8 [1.7, 8.2] | −18.4 [−23.2, −14.3] | −13.2 [−18.6, −7.3] | +5.5 [−7.0, +16.7] | 45.7 / 4.5 | 67.9 / 2.7 | no clear difference |

### 3. Risk control

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | P3 with risk control: upper limit of the error below a target | error <= 10% | 55.4 [49.6, 62.9] | 6.3 [2.9, 10.1] | −9.6 [−13.1, −6.2] | −11.7 [−17.1, −5.9] | +11.5 [+0.3, +21.9] | 56.2 / 6.4 | 72.3 / 3.9 | clear trade-off: fewer errors, lower accuracy |
| R1 | P3 with risk control: upper limit of the error below a target | error <= 15% | 62.6 [56.5, 70.3] | 9.5 [5.2, 14.3] | −2.4 [−5.5, +1.0] | −8.5 [−13.9, −2.8] | +13.0 [+2.5, +22.9] | 63.3 / 9.4 | 76.1 / 6.5 | clear trade-off: fewer errors, lower accuracy |
| R1 | P3 with risk control: upper limit of the error below a target | error <= 20% | 67.8 [62.0, 74.8] | 15.0 [9.9, 20.2] | +2.8 [−0.9, +6.5] | −3.0 [−8.2, +2.0] | +7.4 [−2.8, +18.1] | 68.9 / 14.5 | 79.1 / 9.8 | no clear difference |
| R1 | P3 with risk control: upper limit of the error below a target | error <= 25% | 75.7 [70.3, 81.3] | 19.8 [14.4, 25.1] | +10.7 [+5.7, +15.4] | +1.8 [−3.8, +7.0] | +1.8 [−10.5, +15.5] | 76.5 / 18.7 | 82.6 / 14.0 | no clear difference |

### 4. Better confidence signals

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | teammate's VLM instead of v2 in P3 | lambda 0.5 | 76.2 [70.3, 82.2] | 23.2 [17.1, 29.0] | +11.2 [+5.7, +16.7] | +5.2 [−1.1, +11.1] | −6.2 [−20.9, +9.6] | 74.5 / 24.6 | 84.2 / 15.1 | no clear difference |
| E1 | teammate's VLM instead of v2 in P3 | lambda 0.75 | 74.6 [68.6, 80.9] | 22.6 [16.4, 28.6] | +9.6 [+4.4, +14.9] | +4.6 [−1.5, +10.5] | −5.4 [−19.8, +10.2] | 73.2 / 24.0 | 83.5 / 13.7 | no clear difference |
| E1 | teammate's VLM instead of v2 in P3 | lambda 1 | 72.6 [66.6, 79.1] | 19.3 [13.6, 24.6] | +7.5 [+3.0, +12.1] | +1.3 [−4.3, +6.7] | +1.4 [−10.7, +14.7] | 71.1 / 20.3 | 82.6 / 11.8 | no clear difference |
| E1 | teammate's VLM instead of v2 in P3 | lambda 1.5 | 69.5 [63.6, 76.6] | 15.7 [10.3, 20.8] | +4.5 [+0.5, +8.6] | −2.4 [−7.7, +2.8] | +7.3 [−3.6, +18.4] | 68.3 / 16.2 | 80.8 / 9.0 | no clear difference |
| E1 | teammate's VLM instead of v2 in P3 | lambda 2 | 66.6 [60.8, 73.6] | 13.2 [8.4, 17.9] | +1.6 [−2.3, +5.5] | −4.9 [−10.5, +0.7] | +10.0 [−1.2, +21.2] | 66.4 / 13.7 | 79.1 / 7.4 | no clear difference |
| E1 | teammate's VLM instead of v2 in P3 | lambda 3 | 62.2 [56.1, 69.6] | 10.3 [5.8, 15.1] | −2.8 [−6.5, +0.7] | −7.6 [−14.0, −1.5] | +11.4 [−0.9, +23.4] | 63.4 / 10.5 | 76.7 / 5.8 | no clear difference |
| E1 | teammate's VLM instead of v2 in P3 | lambda 5 | 55.9 [50.1, 63.2] | 7.1 [3.3, 11.2] | −9.1 [−12.7, −6.0] | −10.9 [−17.5, −4.3] | +10.9 [−1.5, +23.0] | 57.2 / 7.3 | 73.8 / 3.6 | no clear difference |
| E2 | two VLMs (v2 and the teammate's) in P3 | lambda 0.5 | 76.3 [70.5, 82.2] | 23.0 [17.1, 28.8] | +11.3 [+5.9, +16.7] | +5.0 [−1.1, +10.6] | −5.9 [−19.7, +9.8] | 74.8 / 24.3 | 84.7 / 14.4 | no clear difference |
| E2 | two VLMs (v2 and the teammate's) in P3 | lambda 0.75 | 75.4 [69.7, 81.4] | 22.1 [16.2, 27.8] | +10.4 [+4.9, +15.9] | +4.1 [−2.0, +9.5] | −3.8 [−17.0, +11.6] | 74.5 / 23.2 | 84.2 / 13.5 | no clear difference |
| E2 | two VLMs (v2 and the teammate's) in P3 | lambda 1 | 73.2 [67.6, 79.5] | 20.0 [14.1, 25.7] | +8.2 [+3.1, +13.4] | +2.0 [−4.0, +7.5] | +0.2 [−12.7, +14.5] | 72.4 / 20.9 | 83.5 / 12.2 | no clear difference |
| E2 | two VLMs (v2 and the teammate's) in P3 | lambda 1.5 | 69.3 [63.6, 76.3] | 16.5 [10.8, 21.6] | +4.3 [+0.3, +8.3] | −1.5 [−6.9, +3.4] | +5.5 [−4.9, +17.0] | 69.2 / 16.7 | 81.3 / 9.6 | no clear difference |
| E2 | two VLMs (v2 and the teammate's) in P3 | lambda 2 | 66.5 [60.6, 73.7] | 14.0 [8.8, 19.0] | +1.5 [−1.9, +5.0] | −4.0 [−9.4, +1.1] | +8.4 [−1.9, +18.9] | 66.8 / 14.2 | 80.0 / 8.1 | no clear difference |
| E2 | two VLMs (v2 and the teammate's) in P3 | lambda 3 | 63.4 [57.4, 71.0] | 11.1 [6.1, 16.0] | −1.6 [−4.9, +1.9] | −7.0 [−12.9, −1.4] | +11.2 [+0.4, +22.7] | 63.7 / 11.3 | 77.6 / 6.5 | clear trade-off: fewer errors, lower accuracy |
| E2 | two VLMs (v2 and the teammate's) in P3 | lambda 5 | 57.6 [51.6, 64.9] | 8.2 [3.6, 12.8] | −7.4 [−10.3, −4.8] | −9.8 [−16.3, −3.7] | +10.9 [−0.6, +22.7] | 58.8 / 8.7 | 75.0 / 4.1 | no clear difference |
| E3 | two VLMs, stacking, logistic regression | lambda 0.5 | 72.4 [66.2, 79.4] | 23.6 [17.3, 29.4] | +7.4 [+2.7, +12.1] | +5.6 [+0.8, +10.6] | −8.9 [−20.9, +2.9] | 71.4 / 24.1 | 83.9 / 11.2 | no clear difference |
| E3 | two VLMs, stacking, logistic regression | lambda 0.75 | 70.4 [64.3, 77.4] | 22.5 [16.1, 28.4] | +5.4 [+1.1, +9.8] | +4.5 [−0.3, +9.4] | −7.0 [−18.3, +4.6] | 69.5 / 22.8 | 82.2 / 9.4 | no clear difference |
| E3 | two VLMs, stacking, logistic regression | lambda 1 | 68.4 [62.2, 75.4] | 20.6 [14.6, 26.3] | +3.4 [−0.8, +7.8] | +2.6 [−1.9, +7.1] | −3.5 [−13.7, +7.5] | 67.3 / 21.0 | 80.8 / 8.1 | no clear difference |
| E3 | two VLMs, stacking, logistic regression | lambda 1.5 | 62.9 [56.8, 70.5] | 16.4 [10.6, 21.7] | −2.1 [−5.7, +1.5] | −1.6 [−6.3, +2.8] | +1.8 [−7.7, +11.6] | 62.4 / 16.8 | 78.0 / 5.9 | no clear difference |
| E3 | two VLMs, stacking, logistic regression | lambda 2 | 60.9 [54.6, 68.7] | 13.0 [7.5, 18.6] | −4.1 [−7.4, −0.6] | −5.0 [−9.8, −0.3] | +6.2 [−3.4, +15.4] | 60.8 / 13.3 | 75.7 / 4.4 | no clear difference |
| E3 | two VLMs, stacking, logistic regression | lambda 3 | 57.6 [51.3, 65.2] | 9.1 [4.3, 13.9] | −7.4 [−10.7, −4.0] | −8.9 [−14.3, −3.8] | +9.6 [−0.7, +19.4] | 58.0 / 8.8 | 72.2 / 2.8 | no clear difference |
| E3 | two VLMs, stacking, logistic regression | lambda 5 | 49.8 [43.8, 57.1] | 3.8 [0.8, 7.6] | −15.2 [−19.2, −11.3] | −14.2 [−20.7, −7.7] | +9.4 [−3.1, +21.5] | 51.6 / 3.9 | 64.9 / 1.3 | no clear difference |
| C1 | gated rule with the VLM prob over the 25 species | lambda 0.5 | 69.6 [63.2, 77.2] | 22.7 [16.5, 28.5] | +4.6 [+2.2, +7.5] | +4.7 [+2.1, +7.8] | −7.8 [−14.4, −1.9] | 70.4 / 21.4 | 83.8 / 10.4 | worse |
| C1 | gated rule with the VLM prob over the 25 species | lambda 0.75 | 67.8 [61.5, 75.5] | 17.5 [10.9, 23.7] | +2.8 [+0.6, +5.5] | −0.4 [−2.3, +0.9] | +2.5 [−0.8, +6.7] | 68.4 / 16.7 | 81.5 / 6.8 | no clear difference |
| C1 | gated rule with the VLM prob over the 25 species | lambda 1 | 67.8 [61.5, 75.5] | 17.5 [10.9, 23.7] | +2.8 [+0.6, +5.5] | −0.4 [−2.3, +0.9] | +2.5 [−0.8, +6.7] | 68.4 / 16.7 | 81.5 / 6.8 | no clear difference |
| C1 | gated rule with the VLM prob over the 25 species | lambda 1.5 | 67.8 [61.5, 75.5] | 17.1 [10.4, 23.4] | +2.8 [+0.6, +5.5] | −0.9 [−3.1, +0.4] | +3.4 [−0.1, +8.2] | 68.4 / 16.4 | 81.4 / 6.7 | no clear difference |
| C1 | gated rule with the VLM prob over the 25 species | lambda 2 | 63.0 [56.9, 70.2] | 17.7 [10.7, 24.1] | −2.0 [−5.1, +0.7] | −0.3 [−2.5, +1.2] | −0.6 [−4.8, +4.3] | 61.2 / 17.5 | 79.6 / 6.5 | no clear difference |
| C1 | gated rule with the VLM prob over the 25 species | lambda 3 | 56.1 [49.9, 63.6] | 17.6 [10.1, 24.5] | −8.9 [−13.5, −5.3] | −0.4 [−3.6, +2.1] | −4.3 [−10.7, +2.4] | 54.5 / 18.1 | 76.4 / 5.7 | no clear difference |
| C1 | gated rule with the VLM prob over the 25 species | lambda 5 | 53.6 [47.4, 61.5] | 15.3 [8.3, 22.2] | −11.4 [−16.3, −7.4] | −2.8 [−6.4, +0.7] | −2.1 [−10.6, +5.9] | 53.1 / 16.3 | 74.4 / 4.8 | no clear difference |
| C2 | gated rule with the VLM margin over the 25 species | lambda 0.5 | 68.0 [61.8, 75.8] | 20.8 [14.1, 26.9] | +3.0 [+0.6, +5.8] | +2.8 [+0.6, +5.4] | −4.1 [−9.8, +1.0] | 69.1 / 19.9 | 82.6 / 8.2 | no clear difference |
| C2 | gated rule with the VLM margin over the 25 species | lambda 0.75 | 66.5 [60.1, 74.4] | 18.2 [11.6, 24.5] | +1.5 [−0.9, +4.2] | +0.2 [−1.8, +2.2] | +0.4 [−4.0, +4.9] | 67.5 / 17.7 | 81.3 / 7.2 | no clear difference |
| C2 | gated rule with the VLM margin over the 25 species | lambda 1 | 66.0 [59.6, 74.1] | 16.1 [9.3, 22.6] | +1.0 [−1.5, +3.8] | −1.9 [−4.6, +0.2] | +4.2 [−0.6, +9.7] | 67.1 / 16.0 | 81.0 / 6.5 | no clear difference |
| C2 | gated rule with the VLM margin over the 25 species | lambda 1.5 | 65.8 [59.4, 73.9] | 16.1 [9.1, 22.7] | +0.8 [−1.6, +3.4] | −1.9 [−4.6, +0.2] | +4.1 [−0.6, +9.6] | 66.9 / 15.9 | 80.9 / 6.4 | no clear difference |
| C2 | gated rule with the VLM margin over the 25 species | lambda 2 | 63.5 [57.2, 71.1] | 16.5 [9.4, 23.1] | −1.5 [−4.1, +0.7] | −1.5 [−4.2, +0.6] | +2.0 [−3.0, +7.5] | 62.9 / 16.8 | 80.1 / 6.2 | no clear difference |
| C2 | gated rule with the VLM margin over the 25 species | lambda 3 | 59.0 [52.9, 66.3] | 16.7 [9.3, 23.3] | −6.0 [−9.9, −3.0] | −1.4 [−4.5, +1.2] | −1.0 [−7.0, +5.5] | 57.2 / 17.1 | 77.7 / 5.7 | no clear difference |
| C2 | gated rule with the VLM margin over the 25 species | lambda 5 | 53.8 [47.4, 61.2] | 16.9 [9.5, 23.7] | −11.2 [−15.9, −7.5] | −1.1 [−4.5, +1.7] | −4.5 [−11.8, +2.8] | 53.2 / 17.6 | 74.2 / 5.2 | no clear difference |
| C3 | gated rule with the VLM entropy over the 25 species | lambda 0.5 | 71.7 [65.6, 78.8] | 21.7 [15.4, 27.6] | +6.7 [+3.5, +10.1] | +3.7 [+1.2, +6.7] | −4.4 [−11.7, +1.4] | 73.0 / 20.7 | 83.8 / 9.9 | no clear difference |
| C3 | gated rule with the VLM entropy over the 25 species | lambda 0.75 | 71.7 [65.6, 78.8] | 21.6 [15.3, 27.6] | +6.7 [+3.5, +10.1] | +3.6 [+1.2, +6.7] | −4.3 [−11.6, +1.5] | 72.9 / 20.6 | 83.7 / 9.8 | no clear difference |
| C3 | gated rule with the VLM entropy over the 25 species | lambda 1 | 71.3 [65.2, 78.6] | 21.6 [15.3, 27.7] | +6.3 [+3.4, +9.4] | +3.6 [+1.2, +6.7] | −4.6 [−11.5, +1.3] | 72.5 / 20.6 | 83.6 / 9.7 | no clear difference |
| C3 | gated rule with the VLM entropy over the 25 species | lambda 1.5 | 60.2 [53.7, 67.5] | 20.6 [13.6, 26.9] | −4.8 [−8.3, −2.0] | +2.6 [+0.3, +5.2] | −7.5 [−13.3, −2.1] | 59.0 / 20.1 | 78.7 / 7.0 | worse |
| C3 | gated rule with the VLM entropy over the 25 species | lambda 2 | 55.9 [49.5, 63.7] | 16.4 [9.6, 22.9] | −9.2 [−13.6, −5.4] | −1.6 [−4.8, +1.2] | −2.5 [−9.6, +4.6] | 55.2 / 17.4 | 76.7 / 5.2 | no clear difference |
| C3 | gated rule with the VLM entropy over the 25 species | lambda 3 | 54.4 [47.9, 62.3] | 14.3 [7.6, 21.0] | −10.6 [−15.5, −6.4] | −3.7 [−8.0, +0.4] | −0.3 [−9.5, +8.8] | 53.7 / 16.0 | 74.9 / 4.8 | no clear difference |
| C3 | gated rule with the VLM entropy over the 25 species | lambda 5 | 54.2 [47.8, 62.2] | 14.0 [7.3, 20.7] | −10.8 [−15.8, −6.6] | −4.0 [−8.3, +0.1] | +0.1 [−9.2, +9.3] | 53.5 / 15.5 | 74.3 / 4.7 | no clear difference |
| V1 | P3 with the VLM scores of all 25 species | lambda 0.5 | 79.9 [74.9, 85.0] | 18.6 [13.7, 23.5] | +14.9 [+9.0, +20.1] | +0.6 [−5.6, +6.6] | +6.8 [−8.0, +22.3] | 79.4 / 18.7 | 83.3 / 14.7 | no clear difference |
| V1 | P3 with the VLM scores of all 25 species | lambda 0.75 | 79.1 [73.9, 84.3] | 17.6 [12.8, 22.8] | +14.1 [+8.2, +19.4] | −0.4 [−6.6, +5.9] | +8.7 [−6.5, +24.0] | 78.3 / 17.8 | 82.6 / 13.6 | no clear difference |
| V1 | P3 with the VLM scores of all 25 species | lambda 1 | 76.8 [71.5, 82.3] | 15.0 [10.2, 20.0] | +11.8 [+6.3, +16.5] | −2.9 [−8.8, +2.9] | +13.1 [−0.9, +26.8] | 75.9 / 14.9 | 81.6 / 11.9 | no clear difference |
| V1 | P3 with the VLM scores of all 25 species | lambda 1.5 | 69.9 [64.1, 76.5] | 12.1 [7.7, 16.8] | +4.9 [+0.4, +9.1] | −5.9 [−11.2, −0.7] | +14.2 [+2.9, +25.4] | 69.3 / 12.8 | 78.8 / 9.4 | **better** |
| V1 | P3 with the VLM scores of all 25 species | lambda 2 | 66.0 [60.1, 72.9] | 9.7 [5.8, 13.8] | +1.0 [−3.1, +5.1] | −8.3 [−13.5, −3.0] | +15.4 [+4.5, +25.8] | 66.9 / 10.2 | 77.0 / 7.4 | **better** |
| V1 | P3 with the VLM scores of all 25 species | lambda 3 | 60.1 [54.0, 67.8] | 5.9 [2.9, 9.3] | −4.9 [−8.2, −1.2] | −12.1 [−17.5, −6.1] | +16.1 [+5.0, +26.4] | 62.4 / 5.8 | 74.2 / 5.2 | clear trade-off: fewer errors, lower accuracy |
| V1 | P3 with the VLM scores of all 25 species | lambda 5 | 53.2 [47.3, 60.5] | 4.7 [2.1, 7.8] | −11.8 [−15.4, −8.5] | −13.3 [−18.9, −7.0] | +11.5 [−0.2, +22.4] | 55.4 / 4.8 | 71.1 / 3.6 | no clear difference |

### 5. Test-time augmentation

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| V2 | V1 with mirror and zoom, averaged | lambda 0.5 | 81.1 [75.8, 86.0] | 17.8 [12.9, 23.1] | +16.1 [+9.9, +21.7] | −0.2 [−6.5, +6.1] | +9.5 [−6.0, +25.2] | 81.1 / 17.7 | 84.0 / 14.2 | no clear difference |
| V2 | V1 with mirror and zoom, averaged | lambda 0.75 | 79.4 [74.1, 84.7] | 16.3 [11.2, 21.8] | +14.4 [+8.6, +19.8] | −1.7 [−8.0, +4.4] | +11.9 [−2.8, +27.3] | 78.8 / 16.5 | 83.2 / 12.6 | no clear difference |
| V2 | V1 with mirror and zoom, averaged | lambda 1 | 77.1 [71.6, 82.7] | 14.9 [10.1, 20.0] | +12.0 [+6.6, +17.3] | −3.1 [−9.1, +2.8] | +13.5 [−0.6, +28.1] | 76.7 / 15.2 | 82.2 / 11.4 | no clear difference |
| V2 | V1 with mirror and zoom, averaged | lambda 1.5 | 71.7 [66.1, 77.5] | 12.2 [7.6, 17.0] | +6.7 [+1.6, +11.4] | −5.8 [−11.4, −0.0] | +15.2 [+2.3, +28.0] | 71.7 / 13.2 | 79.4 / 9.1 | **better** |
| V2 | V1 with mirror and zoom, averaged | lambda 2 | 66.8 [61.3, 73.2] | 10.1 [6.0, 14.6] | +1.8 [−2.6, +6.0] | −7.9 [−13.2, −2.6] | +15.3 [+3.8, +26.4] | 68.0 / 10.6 | 77.8 / 7.1 | **better** |
| V2 | V1 with mirror and zoom, averaged | lambda 3 | 59.4 [53.3, 66.9] | 6.4 [3.3, 9.7] | −5.6 [−9.8, −1.6] | −11.6 [−16.7, −6.0] | +14.8 [+3.9, +24.8] | 61.9 / 6.5 | 74.7 / 5.4 | clear trade-off: fewer errors, lower accuracy |
| V2 | V1 with mirror and zoom, averaged | lambda 5 | 53.1 [46.9, 60.3] | 4.5 [1.7, 7.6] | −11.9 [−15.7, −8.8] | −13.5 [−19.2, −7.3] | +11.6 [+0.1, +22.4] | 55.4 / 4.8 | 71.4 / 3.6 | clear trade-off: fewer errors, lower accuracy |

### 6. VLM prompt

Not measured. The scripts are ready (`v3/22_vlm_scores.py --run marks,reverse,fewshot`), but three views of each photo already added nothing clear to BioCLIP-2, so this GPU time was not spent.

### 7. App-usage prior

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| P3 | P2 + app-usage prior | lambda 0.5 | 78.0 [72.8, 83.5] | 21.0 [15.6, 26.2] | +13.0 [+7.8, +17.9] | +3.0 [−2.8, +8.3] | +0.2 [−13.0, +14.5] | 78.4 / 20.2 | 83.7 / 14.9 | no clear difference |
| P3 | P2 + app-usage prior | lambda 0.75 | 76.2 [70.9, 81.9] | 20.1 [14.7, 25.3] | +11.2 [+6.2, +16.1] | +2.1 [−3.8, +7.3] | +1.5 [−11.5, +15.7] | 76.8 / 19.0 | 82.8 / 13.6 | no clear difference |
| P3 | P2 + app-usage prior | lambda 1 | 73.3 [68.0, 79.3] | 18.4 [12.9, 23.9] | +8.3 [+3.7, +12.9] | +0.4 [−5.2, +5.5] | +3.8 [−8.4, +17.2] | 74.3 / 17.7 | 81.7 / 12.4 | no clear difference |
| P3 | P2 + app-usage prior | lambda 1.5 | 66.6 [60.7, 74.2] | 14.7 [9.5, 20.1] | +1.6 [−1.8, +5.3] | −3.3 [−8.5, +1.9] | +7.2 [−3.1, +18.0] | 67.7 / 14.5 | 79.0 / 9.6 | no clear difference |
| P3 | P2 + app-usage prior | lambda 2 | 64.1 [58.0, 72.1] | 11.9 [7.1, 17.1] | −0.9 [−4.2, +2.7] | −6.1 [−11.5, −0.7] | +10.4 [+0.2, +20.2] | 64.9 / 12.1 | 77.3 / 7.9 | clear trade-off: fewer errors, lower accuracy |
| P3 | P2 + app-usage prior | lambda 3 | 61.2 [55.0, 68.9] | 8.1 [4.4, 12.1] | −3.8 [−7.2, −0.3] | −9.9 [−15.1, −4.3] | +14.0 [+3.6, +23.7] | 61.9 / 8.3 | 75.2 / 5.6 | clear trade-off: fewer errors, lower accuracy |
| P3 | P2 + app-usage prior | lambda 5 | 54.8 [48.8, 62.1] | 5.8 [2.6, 9.4] | −10.2 [−13.6, −7.2] | −12.2 [−17.6, −6.2] | +11.6 [+0.2, +22.2] | 56.2 / 5.8 | 72.0 / 4.1 | clear trade-off: fewer errors, lower accuracy |
| P4 | P2 + half of the app-usage prior | lambda 0.5 | 75.9 [70.4, 82.0] | 22.5 [16.9, 28.1] | +10.9 [+6.4, +15.7] | +4.5 [−0.9, +9.4] | −4.7 [−17.0, +8.7] | 77.7 / 20.3 | 84.4 / 14.2 | no clear difference |
| P4 | P2 + half of the app-usage prior | lambda 0.75 | 74.4 [69.0, 80.7] | 20.8 [14.9, 26.2] | +9.4 [+5.0, +13.7] | +2.8 [−2.7, +7.5] | −1.0 [−12.8, +11.6] | 76.1 / 18.6 | 83.8 / 12.7 | no clear difference |
| P4 | P2 + half of the app-usage prior | lambda 1 | 71.2 [65.5, 78.5] | 19.6 [13.3, 25.4] | +6.2 [+2.3, +10.2] | +1.6 [−3.9, +6.2] | +0.1 [−10.5, +12.3] | 72.6 / 17.3 | 82.9 / 11.3 | no clear difference |
| P4 | P2 + half of the app-usage prior | lambda 1.5 | 66.8 [60.7, 74.6] | 17.1 [10.5, 23.2] | +1.8 [−1.5, +5.4] | −0.9 [−6.5, +3.9] | +2.8 [−7.2, +13.9] | 67.7 / 15.3 | 80.3 / 8.6 | no clear difference |
| P4 | P2 + half of the app-usage prior | lambda 2 | 64.5 [58.4, 72.4] | 15.3 [9.0, 21.6] | −0.5 [−3.6, +3.0] | −2.7 [−8.5, +2.4] | +4.7 [−5.3, +15.7] | 65.3 / 14.1 | 78.9 / 7.3 | no clear difference |
| P4 | P2 + half of the app-usage prior | lambda 3 | 59.4 [53.3, 66.6] | 11.5 [6.6, 16.7] | −5.6 [−8.5, −2.8] | −6.5 [−11.9, −1.7] | +7.4 [−1.9, +17.8] | 60.6 / 11.3 | 76.3 / 5.5 | no clear difference |
| P4 | P2 + half of the app-usage prior | lambda 5 | 53.0 [46.9, 60.4] | 6.5 [3.3, 10.1] | −12.0 [−15.7, −8.7] | −11.5 [−16.8, −5.9] | +9.2 [−2.0, +19.7] | 53.3 / 6.6 | 72.9 / 3.7 | no clear difference |

### 8. Extra models

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 | four components: CLIP, specialist, v2, bioclip2 zero-shot | lambda 0.5 | 91.7 [88.7, 94.6] | 7.6 [4.8, 10.7] | +26.7 [+19.4, +32.8] | −10.4 [−16.5, −3.9] | +40.1 [+24.1, +55.5] | 90.4 / 9.1 | 91.2 / 8.1 | **better** |
| M1 | four components: CLIP, specialist, v2, bioclip2 zero-shot | lambda 0.75 | 91.3 [88.1, 94.2] | 7.0 [4.3, 9.9] | +26.3 [+19.0, +32.6] | −11.1 [−17.4, −4.5] | +41.2 [+25.1, +56.9] | 89.9 / 8.3 | 91.0 / 7.1 | **better** |
| M1 | four components: CLIP, specialist, v2, bioclip2 zero-shot | lambda 1 | 90.0 [86.4, 93.5] | 6.0 [3.7, 8.6] | +25.0 [+17.5, +31.4] | −12.0 [−18.2, −5.4] | +42.0 [+26.1, +57.0] | 89.0 / 7.2 | 90.5 / 6.5 | **better** |
| M1 | four components: CLIP, specialist, v2, bioclip2 zero-shot | lambda 1.5 | 87.6 [83.5, 91.7] | 4.5 [2.5, 6.9] | +22.6 [+15.7, +28.5] | −13.5 [−20.0, −6.6] | +42.8 [+27.1, +57.4] | 86.2 / 5.2 | 89.6 / 5.4 | **better** |
| M1 | four components: CLIP, specialist, v2, bioclip2 zero-shot | lambda 2 | 85.5 [80.8, 90.2] | 4.2 [2.1, 6.8] | +20.5 [+13.9, +26.4] | −13.8 [−20.4, −6.9] | +41.5 [+26.0, +56.2] | 84.3 / 4.8 | 88.7 / 4.8 | **better** |
| M1 | four components: CLIP, specialist, v2, bioclip2 zero-shot | lambda 3 | 81.9 [76.5, 87.5] | 3.0 [1.3, 5.3] | +16.9 [+10.6, +22.5] | −15.0 [−21.6, −8.1] | +40.4 [+25.4, +54.8] | 80.8 / 3.5 | 87.4 / 3.3 | **better** |
| M1 | four components: CLIP, specialist, v2, bioclip2 zero-shot | lambda 5 | 79.1 [72.9, 85.5] | 1.6 [0.4, 3.4] | +14.1 [+8.1, +19.6] | −16.4 [−22.8, −9.4] | +40.0 [+25.8, +54.3] | 78.3 / 1.8 | 85.6 / 1.7 | **better** |
| N1 | bioclip2 zero-shot alone | lambda 0.5 | 93.2 [90.2, 95.8] | 6.1 [3.6, 9.0] | +28.2 [+20.7, +34.6] | −11.9 [−18.5, −4.7] | +44.6 [+27.5, +61.2] | 92.0 / 6.9 | 92.5 / 6.7 | **better** |
| N1 | bioclip2 zero-shot alone | lambda 0.75 | 92.6 [89.6, 95.5] | 5.4 [3.1, 8.2] | +27.6 [+20.2, +34.0] | −12.6 [−19.1, −5.7] | +45.6 [+29.1, +61.3] | 91.4 / 6.3 | 92.0 / 5.9 | **better** |
| N1 | bioclip2 zero-shot alone | lambda 1 | 91.7 [88.3, 95.0] | 4.2 [2.4, 6.4] | +26.7 [+19.3, +33.2] | −13.8 [−20.4, −6.8] | +47.1 [+30.8, +62.5] | 90.6 / 4.9 | 91.3 / 4.9 | **better** |
| N1 | bioclip2 zero-shot alone | lambda 1.5 | 89.4 [85.8, 93.0] | 3.2 [1.4, 5.3] | +24.4 [+17.6, +30.3] | −14.8 [−21.4, −7.9] | +47.1 [+31.4, +62.1] | 88.0 / 3.7 | 90.3 / 3.5 | **better** |
| N1 | bioclip2 zero-shot alone | lambda 2 | 85.9 [81.3, 90.4] | 2.8 [1.1, 4.9] | +20.8 [+13.9, +26.9] | −15.2 [−21.9, −8.3] | +44.5 [+28.6, +59.4] | 84.8 / 3.2 | 88.9 / 2.9 | **better** |
| N1 | bioclip2 zero-shot alone | lambda 3 | 82.4 [76.5, 88.1] | 1.4 [0.5, 2.3] | +17.4 [+10.5, +23.9] | −16.6 [−23.0, −9.7] | +43.6 [+27.8, +58.2] | 81.6 / 1.6 | 87.3 / 2.1 | **better** |
| N1 | bioclip2 zero-shot alone | lambda 5 | 79.1 [73.2, 85.3] | 0.7 [0.2, 1.3] | +14.1 [+7.0, +20.7] | −17.3 [−23.7, −10.3] | +41.6 [+25.6, +56.7] | 76.7 / 0.9 | 84.8 / 1.0 | **better** |
| M2 | four components: CLIP, specialist, v2, bioclip2 zero-shot tta | lambda 0.5 | 91.4 [88.2, 94.4] | 8.0 [5.1, 11.1] | +26.4 [+19.0, +32.8] | −10.0 [−16.4, −3.4] | +39.1 [+22.5, +54.8] | 90.4 / 9.0 | 91.0 / 8.3 | **better** |
| M2 | four components: CLIP, specialist, v2, bioclip2 zero-shot tta | lambda 0.75 | 91.2 [87.9, 94.2] | 7.2 [4.5, 10.0] | +26.2 [+18.7, +32.5] | −10.8 [−17.1, −4.3] | +40.6 [+24.6, +56.0] | 90.1 / 8.5 | 90.9 / 7.4 | **better** |
| M2 | four components: CLIP, specialist, v2, bioclip2 zero-shot tta | lambda 1 | 90.5 [87.1, 93.8] | 6.3 [3.8, 9.1] | +25.6 [+18.1, +32.0] | −11.7 [−18.0, −5.1] | +42.0 [+25.9, +56.9] | 89.5 / 7.7 | 90.6 / 6.6 | **better** |
| M2 | four components: CLIP, specialist, v2, bioclip2 zero-shot tta | lambda 1.5 | 87.5 [83.5, 91.6] | 5.1 [2.7, 7.8] | +22.6 [+15.7, +28.5] | −12.9 [−19.3, −6.3] | +41.8 [+26.3, +56.6] | 86.1 / 6.2 | 89.6 / 5.4 | **better** |
| M2 | four components: CLIP, specialist, v2, bioclip2 zero-shot tta | lambda 2 | 85.6 [81.1, 90.2] | 3.8 [1.9, 6.1] | +20.6 [+13.6, +26.6] | −14.2 [−20.6, −7.3] | +42.4 [+27.0, +56.8] | 84.1 / 4.4 | 89.0 / 4.4 | **better** |
| M2 | four components: CLIP, specialist, v2, bioclip2 zero-shot tta | lambda 3 | 82.7 [77.5, 87.8] | 3.0 [1.3, 5.3] | +17.6 [+11.5, +23.4] | −15.0 [−21.6, −8.2] | +41.1 [+26.4, +55.3] | 81.5 / 3.6 | 88.0 / 2.8 | **better** |
| M2 | four components: CLIP, specialist, v2, bioclip2 zero-shot tta | lambda 5 | 77.9 [72.2, 84.4] | 1.4 [0.4, 2.9] | +12.9 [+7.4, +18.2] | −16.6 [−23.0, −9.8] | +39.2 [+25.2, +53.0] | 76.6 / 1.7 | 85.8 / 1.5 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 0.5 | 93.2 [90.2, 95.9] | 5.7 [3.2, 8.7] | +28.2 [+20.7, +34.5] | −12.3 [−18.6, −5.6] | +45.4 [+29.2, +60.7] | 92.0 / 6.5 | 92.8 / 6.2 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 0.75 | 92.8 [89.7, 95.7] | 4.7 [2.6, 7.1] | +27.8 [+20.5, +34.2] | −13.3 [−19.6, −6.7] | +47.1 [+31.1, +62.2] | 91.6 / 5.4 | 92.5 / 5.3 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 1 | 92.2 [88.9, 95.2] | 4.3 [2.3, 6.7] | +27.1 [+19.6, +33.5] | −13.7 [−20.1, −7.1] | +47.4 [+31.2, +62.7] | 91.5 / 4.8 | 92.0 / 4.3 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 1.5 | 88.0 [84.1, 91.9] | 3.1 [1.3, 5.3] | +23.0 [+16.2, +29.1] | −14.9 [−21.5, −8.0] | +46.0 [+30.2, +61.3] | 87.0 / 3.5 | 90.4 / 3.1 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 2 | 84.8 [80.4, 89.2] | 1.5 [0.6, 2.5] | +19.8 [+12.9, +25.9] | −16.5 [−23.0, −9.5] | +45.8 [+29.5, +60.7] | 83.5 / 1.7 | 88.8 / 2.2 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 3 | 82.0 [76.4, 87.8] | 0.9 [0.3, 1.5] | +17.0 [+10.4, +23.3] | −17.2 [−23.6, −10.1] | +44.1 [+28.6, +59.1] | 80.5 / 1.0 | 87.8 / 1.4 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 5 | 80.5 [74.8, 86.5] | 0.7 [0.2, 1.2] | +15.5 [+8.6, +22.0] | −17.3 [−23.8, −10.4] | +43.0 [+27.1, +58.0] | 79.6 / 0.8 | 85.8 / 0.9 | **better** |
| M3 | four components: CLIP, specialist, v2, bioclip2 knn | lambda 0.5 | 91.2 [87.9, 94.5] | 8.1 [4.8, 11.4] | +26.2 [+18.8, +32.5] | −10.0 [−16.6, −2.6] | +38.8 [+20.8, +54.9] | 90.5 / 8.4 | 90.6 / 7.9 | **better** |
| M3 | four components: CLIP, specialist, v2, bioclip2 knn | lambda 0.75 | 91.2 [87.8, 94.4] | 7.2 [4.3, 10.3] | +26.2 [+18.8, +32.5] | −10.8 [−17.3, −3.9] | +40.7 [+23.5, +56.6] | 90.4 / 7.4 | 90.4 / 6.7 | **better** |
| M3 | four components: CLIP, specialist, v2, bioclip2 knn | lambda 1 | 90.8 [87.4, 94.1] | 5.8 [3.4, 8.5] | +25.8 [+18.5, +32.2] | −12.2 [−18.5, −5.2] | +43.1 [+26.1, +58.3] | 90.1 / 5.9 | 90.0 / 5.8 | **better** |
| M3 | four components: CLIP, specialist, v2, bioclip2 knn | lambda 1.5 | 89.1 [85.6, 92.9] | 4.8 [2.6, 7.5] | +24.1 [+16.8, +30.4] | −13.2 [−19.6, −6.0] | +43.6 [+26.9, +59.0] | 88.2 / 4.7 | 88.9 / 5.0 | **better** |
| M3 | four components: CLIP, specialist, v2, bioclip2 knn | lambda 2 | 87.7 [84.1, 91.7] | 4.2 [2.1, 6.8] | +22.7 [+15.7, +28.9] | −13.8 [−20.3, −6.6] | +43.6 [+27.0, +58.7] | 86.8 / 4.0 | 87.9 / 4.2 | **better** |
| M3 | four components: CLIP, specialist, v2, bioclip2 knn | lambda 3 | 83.4 [79.1, 88.0] | 2.8 [1.3, 4.6] | +18.4 [+12.3, +24.1] | −15.2 [−21.8, −8.2] | +42.1 [+26.4, +56.2] | 82.3 / 2.9 | 86.1 / 3.0 | **better** |
| M3 | four components: CLIP, specialist, v2, bioclip2 knn | lambda 5 | 79.7 [75.0, 84.9] | 1.4 [0.6, 2.2] | +14.7 [+8.8, +20.5] | −16.6 [−23.2, −9.7] | +41.0 [+26.1, +55.0] | 78.4 / 1.6 | 84.3 / 2.1 | **better** |
| N3 | bioclip2 knn alone | lambda 0.5 | 93.1 [89.8, 96.1] | 6.7 [3.7, 10.2] | +28.1 [+20.4, +34.6] | −11.3 [−18.1, −3.7] | +43.2 [+24.4, +60.2] | 93.0 / 6.9 | 92.5 / 7.0 | **better** |
| N3 | bioclip2 knn alone | lambda 0.75 | 92.7 [89.4, 95.8] | 6.1 [3.1, 9.4] | +27.7 [+20.1, +34.2] | −11.9 [−18.8, −4.2] | +44.3 [+25.2, +61.7] | 92.4 / 6.2 | 92.1 / 5.6 | **better** |
| N3 | bioclip2 knn alone | lambda 1 | 92.3 [88.9, 95.4] | 3.8 [1.9, 6.4] | +27.3 [+19.6, +33.8] | −14.2 [−20.7, −7.1] | +48.6 [+30.8, +64.7] | 91.8 / 3.7 | 91.6 / 4.4 | **better** |
| N3 | bioclip2 knn alone | lambda 1.5 | 91.7 [88.3, 95.0] | 2.4 [1.1, 4.0] | +26.7 [+19.3, +33.0] | −15.6 [−22.1, −8.3] | +50.8 [+33.2, +66.0] | 91.2 / 2.1 | 91.1 / 3.2 | **better** |
| N3 | bioclip2 knn alone | lambda 2 | 90.0 [86.2, 93.6] | 2.2 [1.0, 3.8] | +25.0 [+17.5, +31.5] | −15.8 [−22.2, −8.4] | +49.4 [+32.1, +64.6] | 89.6 / 2.0 | 90.3 / 2.6 | **better** |
| N3 | bioclip2 knn alone | lambda 3 | 87.8 [83.9, 91.8] | 1.5 [0.6, 2.4] | +22.8 [+15.5, +29.3] | −16.6 [−23.0, −9.6] | +48.8 [+32.5, +63.9] | 87.2 / 1.8 | 89.2 / 2.1 | **better** |
| N3 | bioclip2 knn alone | lambda 5 | 82.9 [78.5, 88.1] | 1.4 [0.5, 2.4] | +17.9 [+11.5, +23.9] | −16.6 [−23.1, −9.7] | +44.1 [+27.9, +59.2] | 82.9 / 1.6 | 86.8 / 1.7 | **better** |
| M4 | four components: CLIP, specialist, v2, bioclip2 probe | lambda 0.5 | 89.5 [84.8, 93.7] | 9.9 [5.6, 14.5] | +24.4 [+17.9, +30.7] | −8.1 [−15.1, −1.1] | +33.4 [+15.9, +50.4] | 88.5 / 10.8 | 91.0 / 8.3 | **better** |
| M4 | four components: CLIP, specialist, v2, bioclip2 probe | lambda 0.75 | 89.4 [84.8, 93.7] | 9.7 [5.3, 14.3] | +24.4 [+17.8, +30.6] | −8.3 [−15.2, −1.4] | +33.8 [+16.5, +50.9] | 88.5 / 10.5 | 90.9 / 7.3 | **better** |
| M4 | four components: CLIP, specialist, v2, bioclip2 probe | lambda 1 | 88.9 [84.3, 93.3] | 8.9 [4.8, 13.3] | +23.9 [+17.3, +30.1] | −9.1 [−16.1, −2.0] | +35.0 [+17.9, +52.3] | 88.0 / 9.5 | 90.6 / 6.6 | **better** |
| M4 | four components: CLIP, specialist, v2, bioclip2 probe | lambda 1.5 | 86.5 [81.5, 91.4] | 7.4 [3.6, 11.4] | +21.5 [+15.0, +27.6] | −10.6 [−17.4, −3.6] | +36.3 [+19.8, +52.6] | 85.4 / 7.7 | 89.4 / 5.1 | **better** |
| M4 | four components: CLIP, specialist, v2, bioclip2 probe | lambda 2 | 84.7 [79.5, 90.0] | 5.8 [3.0, 8.8] | +19.7 [+13.2, +25.7] | −12.2 [−18.7, −5.3] | +37.9 [+21.4, +53.4] | 83.5 / 5.9 | 88.5 / 4.3 | **better** |
| M4 | four components: CLIP, specialist, v2, bioclip2 probe | lambda 3 | 83.4 [78.0, 88.8] | 3.8 [1.6, 6.1] | +18.4 [+12.0, +24.4] | −14.2 [−20.9, −7.6] | +40.4 [+24.9, +55.5] | 82.1 / 4.2 | 87.5 / 3.3 | **better** |
| M4 | four components: CLIP, specialist, v2, bioclip2 probe | lambda 5 | 79.8 [73.8, 85.9] | 2.1 [0.6, 4.3] | +14.8 [+8.8, +20.4] | −15.9 [−22.4, −8.9] | +39.9 [+25.1, +53.9] | 78.8 / 2.4 | 85.6 / 2.2 | **better** |
| N4 | bioclip2 probe alone | lambda 0.5 | 91.2 [86.5, 95.5] | 8.5 [4.1, 13.3] | +26.2 [+19.7, +32.7] | −9.5 [−17.3, −2.2] | +37.9 [+19.3, +56.7] | 90.8 / 8.9 | 93.4 / 5.6 | **better** |
| N4 | bioclip2 probe alone | lambda 0.75 | 90.6 [85.8, 95.0] | 7.9 [3.4, 12.7] | +25.6 [+19.1, +32.2] | −10.1 [−17.5, −2.7] | +38.6 [+20.1, +56.8] | 90.0 / 8.4 | 92.8 / 4.9 | **better** |
| N4 | bioclip2 probe alone | lambda 1 | 90.1 [85.3, 94.5] | 7.6 [3.2, 12.6] | +25.1 [+18.4, +31.6] | −10.4 [−17.7, −3.0] | +38.8 [+20.4, +56.9] | 89.4 / 8.1 | 92.2 / 4.5 | **better** |
| N4 | bioclip2 probe alone | lambda 1.5 | 88.0 [83.2, 92.8] | 6.8 [2.3, 11.8] | +23.0 [+16.5, +29.4] | −11.2 [−18.8, −3.8] | +38.8 [+20.7, +56.7] | 87.2 / 7.3 | 91.0 / 3.8 | **better** |
| N4 | bioclip2 probe alone | lambda 2 | 86.7 [81.7, 91.8] | 5.9 [1.8, 11.0] | +21.7 [+15.2, +27.8] | −12.1 [−19.8, −4.7] | +39.4 [+21.9, +57.4] | 86.0 / 6.2 | 90.2 / 2.9 | **better** |
| N4 | bioclip2 probe alone | lambda 3 | 85.0 [79.7, 90.5] | 3.0 [1.1, 5.4] | +20.0 [+13.5, +26.1] | −15.0 [−21.6, −7.9] | +43.3 [+27.0, +58.7] | 84.1 / 2.8 | 88.4 / 2.1 | **better** |
| N4 | bioclip2 probe alone | lambda 5 | 81.1 [75.7, 87.0] | 2.5 [0.8, 4.6] | +16.1 [+9.6, +22.1] | −15.5 [−22.2, −8.6] | +40.5 [+24.4, +55.9] | 80.0 / 2.9 | 85.7 / 1.8 | **better** |
| M5 | four components: CLIP, specialist, v2, bioclip2 probe tta | lambda 0.5 | 89.7 [85.5, 93.7] | 9.6 [5.6, 13.8] | +24.7 [+18.1, +30.7] | −8.4 [−15.0, −1.6] | +34.1 [+17.2, +50.5] | 88.7 / 10.6 | 91.1 / 8.2 | **better** |
| M5 | four components: CLIP, specialist, v2, bioclip2 probe tta | lambda 0.75 | 89.6 [85.4, 93.6] | 9.4 [5.4, 13.6] | +24.6 [+18.0, +30.6] | −8.6 [−15.2, −1.8] | +34.4 [+17.6, +50.9] | 88.6 / 10.3 | 90.9 / 7.3 | **better** |
| M5 | four components: CLIP, specialist, v2, bioclip2 probe tta | lambda 1 | 89.0 [84.5, 93.2] | 8.6 [4.9, 12.5] | +24.0 [+17.4, +30.1] | −9.4 [−16.1, −2.6] | +35.7 [+19.0, +52.2] | 88.0 / 9.5 | 90.5 / 6.3 | **better** |
| M5 | four components: CLIP, specialist, v2, bioclip2 probe tta | lambda 1.5 | 86.6 [81.4, 91.8] | 7.3 [3.7, 11.4] | +21.6 [+14.9, +27.7] | −10.7 [−17.5, −3.9] | +36.4 [+19.9, +52.9] | 85.3 / 7.9 | 89.6 / 5.0 | **better** |
| M5 | four components: CLIP, specialist, v2, bioclip2 probe tta | lambda 2 | 85.6 [80.5, 90.9] | 6.2 [3.0, 9.8] | +20.6 [+14.2, +26.7] | −11.8 [−18.5, −4.9] | +37.9 [+21.6, +53.8] | 84.4 / 6.4 | 89.0 / 4.3 | **better** |
| M5 | four components: CLIP, specialist, v2, bioclip2 probe tta | lambda 3 | 83.2 [77.8, 88.8] | 4.1 [1.8, 6.7] | +18.2 [+12.0, +23.9] | −13.9 [−20.3, −7.0] | +39.6 [+23.9, +54.8] | 81.9 / 4.1 | 87.6 / 3.1 | **better** |
| M5 | four components: CLIP, specialist, v2, bioclip2 probe tta | lambda 5 | 80.0 [74.5, 85.9] | 1.9 [0.6, 3.7] | +15.0 [+8.8, +20.6] | −16.1 [−22.6, −9.1] | +40.5 [+25.2, +55.5] | 78.5 / 2.0 | 85.8 / 1.9 | **better** |
| N5 | bioclip2 probe tta alone | lambda 0.5 | 90.1 [85.1, 94.6] | 9.2 [4.8, 14.1] | +25.1 [+18.6, +31.4] | −8.8 [−15.9, −1.7] | +35.5 [+18.1, +52.8] | 89.6 / 9.7 | 93.2 / 5.8 | **better** |
| N5 | bioclip2 probe tta alone | lambda 0.75 | 89.7 [84.7, 94.2] | 8.9 [4.5, 13.9] | +24.7 [+18.2, +31.0] | −9.1 [−16.1, −2.0] | +35.6 [+18.3, +53.3] | 88.7 / 9.5 | 92.9 / 5.1 | **better** |
| N5 | bioclip2 probe tta alone | lambda 1 | 89.4 [84.5, 93.9] | 8.5 [4.0, 13.4] | +24.4 [+18.0, +30.8] | −9.5 [−16.6, −2.4] | +36.4 [+18.9, +53.9] | 88.5 / 9.0 | 92.4 / 4.3 | **better** |
| N5 | bioclip2 probe tta alone | lambda 1.5 | 88.3 [83.4, 93.0] | 5.8 [1.9, 10.9] | +23.3 [+16.7, +29.6] | −12.2 [−19.6, −4.7] | +41.0 [+23.1, +58.8] | 87.5 / 6.0 | 91.1 / 2.9 | **better** |
| N5 | bioclip2 probe tta alone | lambda 2 | 85.6 [80.7, 90.9] | 4.7 [1.1, 9.5] | +20.6 [+13.9, +26.8] | −13.4 [−20.8, −5.5] | +40.8 [+22.9, +58.7] | 84.4 / 4.8 | 89.9 / 2.5 | **better** |
| N5 | bioclip2 probe tta alone | lambda 3 | 83.2 [78.1, 88.8] | 4.0 [1.1, 7.9] | +18.2 [+11.6, +24.0] | −14.0 [−21.2, −6.7] | +39.9 [+22.8, +56.6] | 82.0 / 4.0 | 88.8 / 2.2 | **better** |
| N5 | bioclip2 probe tta alone | lambda 5 | 81.5 [76.0, 87.2] | 2.6 [0.7, 5.1] | +16.5 [+9.9, +22.5] | −15.4 [−22.1, −8.2] | +40.7 [+24.4, +56.1] | 80.2 / 2.4 | 86.9 / 1.7 | **better** |
| M6 | four components: CLIP, specialist, v2, dinov2 knn | lambda 0.5 | 82.2 [77.5, 87.2] | 16.8 [11.7, 21.5] | +17.2 [+11.5, +22.3] | −1.3 [−6.0, +3.8] | +12.7 [+0.7, +24.4] | 82.0 / 16.8 | 86.7 / 12.0 | **better** |
| M6 | four components: CLIP, specialist, v2, dinov2 knn | lambda 0.75 | 81.8 [77.0, 87.0] | 16.3 [11.1, 21.0] | +16.8 [+11.2, +21.9] | −1.7 [−6.6, +3.3] | +13.6 [+1.4, +25.3] | 81.6 / 16.2 | 86.5 / 11.1 | **better** |
| M6 | four components: CLIP, specialist, v2, dinov2 knn | lambda 1 | 79.2 [73.8, 85.3] | 14.9 [10.0, 19.6] | +14.2 [+8.8, +19.5] | −3.0 [−7.9, +2.0] | +14.9 [+2.7, +26.9] | 78.8 / 14.7 | 85.6 / 10.0 | **better** |
| M6 | four components: CLIP, specialist, v2, dinov2 knn | lambda 1.5 | 74.3 [68.5, 81.1] | 9.1 [5.5, 13.0] | +9.3 [+4.0, +14.5] | −8.9 [−14.2, −3.2] | +23.0 [+10.2, +34.9] | 74.4 / 8.6 | 83.4 / 6.0 | **better** |
| M6 | four components: CLIP, specialist, v2, dinov2 knn | lambda 2 | 71.5 [65.9, 78.3] | 7.2 [3.8, 10.8] | +6.6 [+1.6, +11.6] | −10.8 [−16.7, −4.6] | +24.0 [+11.1, +36.2] | 71.5 / 6.4 | 81.8 / 4.8 | **better** |
| M6 | four components: CLIP, specialist, v2, dinov2 knn | lambda 3 | 66.4 [60.7, 73.6] | 5.1 [2.3, 8.2] | +1.4 [−3.5, +6.1] | −12.9 [−18.8, −6.6] | +22.7 [+10.4, +35.4] | 66.3 / 4.9 | 79.4 / 4.0 | **better** |
| M6 | four components: CLIP, specialist, v2, dinov2 knn | lambda 5 | 61.2 [55.3, 68.7] | 2.2 [0.9, 4.1] | −3.8 [−8.2, +0.7] | −15.8 [−22.1, −8.9] | +21.9 [+8.9, +34.4] | 62.3 / 2.4 | 76.6 / 2.5 | clear trade-off: fewer errors, lower accuracy |
| N6 | dinov2 knn alone | lambda 0.5 | 75.5 [69.9, 81.7] | 23.7 [17.7, 29.2] | +10.5 [+2.5, +17.6] | +5.7 [−2.3, +14.5] | −7.8 [−30.4, +13.5] | 76.0 / 23.3 | 83.4 / 14.1 | no clear difference |
| N6 | dinov2 knn alone | lambda 0.75 | 74.6 [68.9, 80.8] | 21.3 [15.7, 26.8] | +9.6 [+1.6, +16.6] | +3.3 [−4.9, +12.0] | −2.3 [−23.6, +18.2] | 75.3 / 21.0 | 82.4 / 12.2 | no clear difference |
| N6 | dinov2 knn alone | lambda 1 | 71.7 [65.7, 78.1] | 16.9 [11.6, 22.1] | +6.7 [−1.5, +14.1] | −1.2 [−9.8, +8.0] | +6.2 [−16.0, +26.8] | 72.9 / 16.0 | 81.2 / 10.0 | no clear difference |
| N6 | dinov2 knn alone | lambda 1.5 | 65.7 [59.8, 71.9] | 12.5 [7.8, 17.5] | +0.7 [−8.1, +9.1] | −5.5 [−13.4, +3.2] | +10.4 [−9.9, +29.4] | 66.1 / 11.1 | 78.2 / 6.5 | no clear difference |
| N6 | dinov2 knn alone | lambda 2 | 62.2 [55.9, 68.5] | 9.1 [5.3, 13.6] | −2.8 [−12.1, +5.7] | −8.9 [−16.1, −0.9] | +13.2 [−6.2, +30.6] | 63.1 / 8.0 | 74.9 / 5.3 | no clear difference |
| N6 | dinov2 knn alone | lambda 3 | 54.6 [49.1, 60.5] | 6.3 [2.8, 10.5] | −10.3 [−18.5, −3.0] | −11.7 [−18.9, −3.8] | +10.8 [−7.0, +27.0] | 55.5 / 4.5 | 68.6 / 4.0 | no clear difference |
| N6 | dinov2 knn alone | lambda 5 | 47.3 [42.6, 53.0] | 1.9 [0.4, 4.7] | −17.6 [−26.3, −10.1] | −16.1 [−22.7, −8.4] | +9.1 [−8.5, +24.9] | 48.8 / 0.9 | 59.2 / 1.5 | no clear difference |
| M7 | four components: CLIP, specialist, v2, dinov2 probe | lambda 0.5 | 83.5 [78.1, 89.1] | 16.2 [10.5, 21.6] | +18.5 [+12.7, +24.3] | −1.8 [−9.2, +5.0] | +14.8 [−1.8, +33.3] | 83.4 / 16.3 | 87.9 / 10.7 | no clear difference |
| M7 | four components: CLIP, specialist, v2, dinov2 probe | lambda 0.75 | 83.2 [77.8, 88.9] | 15.4 [9.8, 20.8] | +18.2 [+12.4, +24.0] | −2.6 [−9.8, +4.1] | +16.4 [−0.1, +34.8] | 83.2 / 15.2 | 87.4 / 9.6 | no clear difference |
| M7 | four components: CLIP, specialist, v2, dinov2 probe | lambda 1 | 82.1 [76.8, 87.9] | 14.0 [8.5, 19.5] | +17.1 [+11.3, +22.9] | −4.0 [−11.1, +3.0] | +18.9 [+2.0, +36.6] | 81.9 / 13.6 | 86.9 / 8.6 | **better** |
| M7 | four components: CLIP, specialist, v2, dinov2 probe | lambda 1.5 | 77.8 [72.3, 84.2] | 12.0 [6.7, 17.4] | +12.8 [+7.5, +18.0] | −6.0 [−12.8, +0.8] | +20.1 [+5.0, +36.2] | 77.1 / 11.5 | 85.1 / 7.0 | **better** |
| M7 | four components: CLIP, specialist, v2, dinov2 probe | lambda 2 | 74.9 [69.2, 81.6] | 9.7 [5.2, 14.2] | +9.8 [+4.9, +14.8] | −8.3 [−14.6, −1.9] | +22.4 [+8.0, +37.2] | 74.5 / 9.3 | 83.8 / 5.7 | **better** |
| M7 | four components: CLIP, specialist, v2, dinov2 probe | lambda 3 | 70.8 [64.9, 78.1] | 8.5 [4.1, 13.1] | +5.8 [+0.7, +10.7] | −9.5 [−15.7, −3.2] | +21.3 [+7.6, +34.6] | 70.7 / 8.0 | 82.0 / 4.5 | **better** |
| M7 | four components: CLIP, specialist, v2, dinov2 probe | lambda 5 | 66.2 [60.4, 73.5] | 5.8 [2.1, 9.9] | +1.2 [−3.5, +6.1] | −12.2 [−18.1, −6.1] | +21.6 [+9.2, +34.2] | 66.1 / 5.5 | 79.5 / 3.1 | **better** |
| N7 | dinov2 probe alone | lambda 0.5 | 80.7 [74.8, 87.2] | 16.9 [10.9, 22.7] | +15.7 [+8.6, +22.8] | −1.1 [−9.0, +6.9] | +11.4 [−8.8, +32.3] | 82.0 / 16.3 | 85.8 / 11.6 | no clear difference |
| N7 | dinov2 probe alone | lambda 0.75 | 79.5 [73.5, 86.1] | 15.5 [9.6, 21.3] | +14.5 [+7.5, +21.3] | −2.5 [−10.1, +5.3] | +13.8 [−5.8, +33.6] | 80.3 / 14.7 | 84.6 / 10.4 | no clear difference |
| N7 | dinov2 probe alone | lambda 1 | 78.3 [72.2, 85.2] | 15.2 [9.3, 21.0] | +13.3 [+6.4, +19.9] | −2.8 [−10.5, +5.2] | +13.7 [−6.0, +33.5] | 79.6 / 14.2 | 83.5 / 9.2 | no clear difference |
| N7 | dinov2 probe alone | lambda 1.5 | 75.6 [69.5, 82.6] | 13.2 [6.9, 19.1] | +10.6 [+3.6, +17.4] | −4.8 [−12.9, +3.0] | +16.2 [−2.7, +36.0] | 77.2 / 13.0 | 81.5 / 6.9 | no clear difference |
| N7 | dinov2 probe alone | lambda 2 | 73.4 [67.6, 80.1] | 12.5 [6.2, 18.6] | +8.4 [+1.6, +15.0] | −5.5 [−14.1, +2.4] | +16.0 [−2.4, +36.1] | 74.8 / 12.2 | 79.8 / 5.7 | no clear difference |
| N7 | dinov2 probe alone | lambda 3 | 68.3 [62.6, 74.8] | 9.4 [3.5, 15.7] | +3.3 [−4.3, +10.6] | −8.6 [−16.5, −0.8] | +17.7 [−0.7, +36.1] | 69.3 / 8.7 | 77.6 / 3.5 | no clear difference |
| N7 | dinov2 probe alone | lambda 5 | 61.7 [56.4, 67.8] | 6.5 [1.6, 11.4] | −3.3 [−11.0, +4.2] | −11.5 [−18.8, −4.5] | +16.7 [+0.4, +33.3] | 62.5 / 6.2 | 74.1 / 2.1 | clear trade-off: fewer errors, lower accuracy |
| M8 | four components: CLIP, specialist, v2, dinov2 probe tta | lambda 0.5 | 83.7 [78.4, 89.3] | 16.0 [10.3, 21.3] | +18.7 [+12.8, +24.6] | −2.1 [−9.3, +4.7] | +15.5 [−1.2, +34.0] | 83.5 / 16.2 | 87.6 / 11.0 | no clear difference |
| M8 | four components: CLIP, specialist, v2, dinov2 probe tta | lambda 0.75 | 83.3 [78.1, 88.9] | 14.9 [9.5, 20.2] | +18.3 [+12.4, +24.2] | −3.1 [−10.2, +3.5] | +17.6 [+1.2, +35.8] | 83.1 / 14.9 | 87.1 / 9.8 | **better** |
| M8 | four components: CLIP, specialist, v2, dinov2 probe tta | lambda 1 | 82.1 [76.9, 87.9] | 13.3 [7.9, 18.9] | +17.1 [+11.5, +22.8] | −4.7 [−11.6, +2.1] | +20.3 [+4.0, +37.2] | 82.0 / 13.4 | 86.6 / 8.8 | **better** |
| M8 | four components: CLIP, specialist, v2, dinov2 probe tta | lambda 1.5 | 77.9 [72.6, 84.1] | 12.1 [6.6, 17.8] | +12.9 [+7.7, +17.9] | −5.9 [−12.7, +1.0] | +20.0 [+4.2, +35.9] | 77.2 / 12.2 | 84.9 / 7.1 | **better** |
| M8 | four components: CLIP, specialist, v2, dinov2 probe tta | lambda 2 | 75.7 [70.3, 82.1] | 10.5 [5.5, 15.7] | +10.7 [+5.7, +15.5] | −7.4 [−14.1, −0.7] | +21.4 [+6.8, +36.7] | 74.7 / 10.4 | 83.7 / 6.1 | **better** |
| M8 | four components: CLIP, specialist, v2, dinov2 probe tta | lambda 3 | 71.2 [65.6, 78.1] | 8.3 [4.0, 12.8] | +6.2 [+1.4, +11.1] | −9.7 [−15.9, −3.4] | +21.9 [+8.3, +34.9] | 70.4 / 7.8 | 82.0 / 4.8 | **better** |
| M8 | four components: CLIP, specialist, v2, dinov2 probe tta | lambda 5 | 66.0 [60.1, 73.2] | 7.1 [2.9, 11.5] | +1.0 [−3.7, +5.9] | −10.9 [−17.0, −4.8] | +19.5 [+6.9, +31.9] | 66.0 / 6.2 | 79.3 / 3.3 | **better** |
| N8 | dinov2 probe tta alone | lambda 0.5 | 81.3 [75.6, 87.3] | 16.7 [10.9, 22.3] | +16.3 [+9.8, +22.9] | −1.4 [−8.9, +6.4] | +12.4 [−7.3, +31.9] | 82.4 / 15.6 | 85.9 / 11.3 | no clear difference |
| N8 | dinov2 probe tta alone | lambda 0.75 | 80.4 [74.6, 86.4] | 15.7 [9.8, 21.4] | +15.4 [+8.8, +21.9] | −2.3 [−9.9, +5.6] | +14.0 [−5.4, +33.3] | 81.3 / 14.7 | 85.1 / 9.8 | no clear difference |
| N8 | dinov2 probe tta alone | lambda 1 | 79.1 [73.2, 85.7] | 15.1 [9.0, 20.9] | +14.1 [+7.1, +20.9] | −2.9 [−10.7, +4.8] | +14.6 [−4.9, +34.2] | 79.9 / 14.0 | 84.2 / 8.8 | no clear difference |
| N8 | dinov2 probe tta alone | lambda 1.5 | 76.5 [70.5, 83.2] | 14.4 [8.3, 20.4] | +11.5 [+4.0, +18.3] | −3.6 [−11.4, +4.2] | +14.3 [−5.1, +33.9] | 77.1 / 13.8 | 81.9 / 7.5 | no clear difference |
| N8 | dinov2 probe tta alone | lambda 2 | 73.8 [68.1, 80.0] | 12.0 [6.2, 17.9] | +8.8 [+1.8, +15.7] | −6.0 [−13.7, +1.7] | +17.2 [−0.8, +36.0] | 74.5 / 11.8 | 80.1 / 5.4 | no clear difference |
| N8 | dinov2 probe tta alone | lambda 3 | 69.3 [63.6, 75.6] | 8.7 [3.0, 14.9] | +4.3 [−3.1, +11.3] | −9.3 [−17.2, −1.5] | +19.6 [+2.1, +38.0] | 69.5 / 8.2 | 77.8 / 3.2 | **better** |
| N8 | dinov2 probe tta alone | lambda 5 | 62.4 [57.2, 68.2] | 7.2 [1.9, 13.1] | −2.6 [−10.4, +4.6] | −10.8 [−18.2, −3.4] | +16.2 [−0.3, +32.9] | 62.7 / 6.3 | 74.1 / 2.1 | no clear difference |
| K1 | two components: v2 (its answer) and bioclip2 zero-shot | lambda 0.5 | 91.7 [88.3, 94.7] | 8.2 [5.2, 11.7] | +26.7 [+19.4, +32.9] | −9.8 [−16.1, −3.1] | +38.8 [+22.0, +54.2] | 90.3 / 9.5 | 91.9 / 7.9 | **better** |
| K1 | two components: v2 (its answer) and bioclip2 zero-shot | lambda 0.75 | 91.6 [88.2, 94.7] | 7.9 [4.9, 11.3] | +26.6 [+19.3, +32.9] | −10.1 [−16.3, −3.5] | +39.5 [+22.7, +54.8] | 90.2 / 9.1 | 91.7 / 7.5 | **better** |
| K1 | two components: v2 (its answer) and bioclip2 zero-shot | lambda 1 | 91.0 [87.4, 94.3] | 5.7 [3.4, 8.3] | +26.1 [+18.7, +32.3] | −12.3 [−18.7, −5.8] | +43.6 [+27.6, +58.4] | 89.6 / 6.7 | 91.5 / 6.4 | **better** |
| K1 | two components: v2 (its answer) and bioclip2 zero-shot | lambda 1.5 | 88.4 [84.6, 92.2] | 3.1 [1.8, 4.9] | +23.4 [+16.9, +29.2] | −14.8 [−21.1, −8.0] | +46.2 [+30.4, +60.8] | 87.0 / 3.8 | 90.1 / 4.3 | **better** |
| K1 | two components: v2 (its answer) and bioclip2 zero-shot | lambda 2 | 87.3 [83.3, 91.4] | 2.3 [1.1, 3.6] | +22.3 [+15.6, +28.3] | −15.7 [−22.1, −8.8] | +46.8 [+31.1, +61.3] | 86.3 / 2.8 | 89.7 / 3.3 | **better** |
| K1 | two components: v2 (its answer) and bioclip2 zero-shot | lambda 3 | 83.6 [78.0, 89.1] | 1.6 [0.8, 2.6] | +18.6 [+11.9, +24.7] | −16.4 [−22.9, −9.4] | +44.4 [+29.1, +59.0] | 82.7 / 1.8 | 88.3 / 2.6 | **better** |
| K1 | two components: v2 (its answer) and bioclip2 zero-shot | lambda 5 | 79.1 [73.1, 85.6] | 1.3 [0.5, 2.3] | +14.1 [+7.7, +20.2] | −16.7 [−23.2, −9.7] | +40.6 [+25.6, +55.1] | 78.5 / 1.5 | 86.5 / 1.8 | **better** |
| K2 | two components: v2 (25 scores) and bioclip2 zero-shot | lambda 0.5 | 92.4 [89.1, 95.3] | 6.7 [3.9, 9.8] | +27.4 [+20.0, +33.6] | −11.3 [−17.6, −4.7] | +42.7 [+26.4, +58.2] | 91.4 / 7.4 | 92.4 / 6.6 | **better** |
| K2 | two components: v2 (25 scores) and bioclip2 zero-shot | lambda 0.75 | 92.2 [88.8, 95.2] | 6.1 [3.4, 9.3] | +27.2 [+19.8, +33.4] | −11.9 [−18.2, −5.3] | +43.7 [+27.3, +59.0] | 91.0 / 6.9 | 92.2 / 5.6 | **better** |
| K2 | two components: v2 (25 scores) and bioclip2 zero-shot | lambda 1 | 90.7 [86.9, 94.1] | 4.0 [2.2, 6.2] | +25.7 [+18.3, +31.7] | −14.0 [−20.5, −7.0] | +46.6 [+30.6, +61.6] | 89.5 / 4.5 | 91.5 / 4.9 | **better** |
| K2 | two components: v2 (25 scores) and bioclip2 zero-shot | lambda 1.5 | 87.6 [83.5, 91.8] | 3.1 [1.4, 5.3] | +22.6 [+15.8, +28.5] | −14.8 [−21.4, −7.9] | +45.4 [+29.5, +60.0] | 86.5 / 3.5 | 89.9 / 3.5 | **better** |
| K2 | two components: v2 (25 scores) and bioclip2 zero-shot | lambda 2 | 86.9 [82.7, 91.3] | 2.8 [1.1, 5.0] | +21.9 [+15.2, +27.9] | −15.2 [−21.8, −8.2] | +45.5 [+29.5, +60.3] | 85.9 / 3.2 | 89.2 / 2.9 | **better** |
| K2 | two components: v2 (25 scores) and bioclip2 zero-shot | lambda 3 | 83.3 [77.9, 89.1] | 1.3 [0.5, 2.3] | +18.3 [+11.9, +24.8] | −16.7 [−23.2, −9.7] | +44.7 [+29.0, +59.7] | 81.9 / 1.4 | 88.1 / 1.8 | **better** |
| K2 | two components: v2 (25 scores) and bioclip2 zero-shot | lambda 5 | 80.6 [75.0, 86.6] | 1.0 [0.3, 2.1] | +15.6 [+9.2, +21.6] | −17.0 [−23.5, −10.0] | +42.5 [+26.9, +57.5] | 79.0 / 1.2 | 86.7 / 1.1 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 0.5 | 93.0 [89.9, 95.9] | 6.0 [3.4, 8.9] | +28.0 [+20.7, +34.3] | −12.0 [−18.6, −5.1] | +44.6 [+28.0, +61.1] | 91.9 / 6.7 | 92.5 / 6.5 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 0.75 | 92.9 [89.8, 95.7] | 5.5 [3.0, 8.3] | +27.9 [+20.6, +34.2] | −12.5 [−19.0, −5.7] | +45.6 [+29.0, +61.8] | 91.8 / 6.2 | 92.4 / 5.5 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 1 | 91.6 [88.1, 94.9] | 4.6 [2.5, 6.9] | +26.6 [+19.3, +33.1] | −13.4 [−19.7, −6.6] | +46.2 [+30.4, +61.2] | 90.5 / 5.2 | 91.5 / 4.9 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 1.5 | 87.8 [84.0, 91.9] | 3.1 [1.3, 5.3] | +22.8 [+16.1, +28.7] | −14.9 [−21.5, −7.9] | +45.8 [+29.9, +60.6] | 86.9 / 3.5 | 90.1 / 3.4 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 2 | 86.8 [82.6, 91.3] | 2.4 [1.0, 4.3] | +21.8 [+15.0, +27.7] | −15.6 [−22.1, −8.6] | +46.0 [+29.9, +60.9] | 85.8 / 2.8 | 89.5 / 2.8 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 3 | 84.0 [78.7, 89.7] | 1.3 [0.5, 2.3] | +19.0 [+12.6, +25.6] | −16.7 [−23.2, −9.7] | +45.4 [+29.8, +60.4] | 82.7 / 1.5 | 88.6 / 1.8 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 5 | 80.6 [75.1, 86.6] | 0.7 [0.2, 1.2] | +15.6 [+9.3, +21.5] | −17.3 [−23.7, −10.4] | +43.0 [+27.8, +57.8] | 79.1 / 0.9 | 86.7 / 1.0 | **better** |
| L1 | two components: v2 (its answer) and dinov2 probe | lambda 0.5 | 83.8 [78.5, 89.2] | 15.7 [10.2, 20.9] | +18.8 [+12.5, +25.3] | −2.3 [−9.8, +5.2] | +16.0 [−2.4, +35.4] | 83.1 / 16.1 | 88.0 / 11.1 | no clear difference |
| L1 | two components: v2 (its answer) and dinov2 probe | lambda 0.75 | 83.6 [78.3, 89.0] | 15.1 [9.6, 20.4] | +18.6 [+12.1, +25.0] | −2.9 [−10.5, +4.7] | +17.4 [−1.1, +36.9] | 82.9 / 15.2 | 87.9 / 10.2 | no clear difference |
| L1 | two components: v2 (its answer) and dinov2 probe | lambda 1 | 82.1 [76.5, 88.1] | 14.2 [8.7, 19.7] | +17.1 [+10.4, +24.0] | −3.8 [−11.4, +3.9] | +18.4 [−0.3, +38.0] | 81.2 / 14.4 | 87.2 / 9.2 | no clear difference |
| L1 | two components: v2 (its answer) and dinov2 probe | lambda 1.5 | 78.4 [73.0, 84.6] | 12.1 [6.5, 17.8] | +13.4 [+6.6, +19.8] | −5.9 [−13.9, +1.8] | +20.4 [+2.4, +39.7] | 78.8 / 12.0 | 85.2 / 7.8 | **better** |
| L1 | two components: v2 (its answer) and dinov2 probe | lambda 2 | 74.3 [68.8, 80.7] | 11.0 [5.7, 16.7] | +9.3 [+2.9, +15.7] | −7.0 [−14.6, +0.5] | +19.4 [+2.7, +37.8] | 74.7 / 11.0 | 83.2 / 6.9 | **better** |
| L1 | two components: v2 (its answer) and dinov2 probe | lambda 3 | 70.6 [65.2, 76.9] | 7.7 [3.3, 12.1] | +5.6 [−1.1, +12.1] | −10.3 [−17.1, −3.6] | +22.4 [+6.4, +38.9] | 71.5 / 7.3 | 81.6 / 4.8 | **better** |
| L1 | two components: v2 (its answer) and dinov2 probe | lambda 5 | 66.4 [60.9, 73.2] | 6.6 [2.0, 11.3] | +1.4 [−5.0, +7.5] | −11.5 [−18.4, −4.6] | +20.6 [+5.0, +36.2] | 67.6 / 6.3 | 79.5 / 3.0 | **better** |
| L2 | two components: v2 (25 scores) and dinov2 probe | lambda 0.5 | 84.0 [78.2, 89.9] | 15.6 [9.6, 21.3] | +18.9 [+12.4, +25.6] | −2.4 [−10.3, +5.1] | +16.4 [−2.1, +36.6] | 83.6 / 16.0 | 88.2 / 10.0 | no clear difference |
| L2 | two components: v2 (25 scores) and dinov2 probe | lambda 0.75 | 83.0 [77.3, 89.0] | 15.2 [9.1, 21.0] | +18.0 [+11.7, +24.5] | −2.8 [−11.0, +4.8] | +16.9 [−1.6, +37.2] | 82.5 / 15.6 | 87.5 / 8.6 | no clear difference |
| L2 | two components: v2 (25 scores) and dinov2 probe | lambda 1 | 81.0 [75.2, 87.6] | 13.7 [7.9, 19.4] | +16.0 [+9.4, +22.9] | −4.3 [−12.1, +3.1] | +18.8 [+0.3, +38.4] | 80.8 / 14.0 | 86.7 / 7.8 | **better** |
| L2 | two components: v2 (25 scores) and dinov2 probe | lambda 1.5 | 77.4 [71.2, 84.5] | 11.2 [5.8, 16.9] | +12.4 [+5.7, +19.1] | −6.8 [−14.2, +0.3] | +21.3 [+4.3, +39.2] | 77.8 / 11.2 | 84.7 / 5.9 | **better** |
| L2 | two components: v2 (25 scores) and dinov2 probe | lambda 2 | 73.9 [67.8, 80.4] | 10.5 [4.7, 16.5] | +8.8 [+2.5, +15.0] | −7.5 [−15.1, +0.2] | +20.0 [+2.9, +37.8] | 74.7 / 10.3 | 82.7 / 5.1 | **better** |
| L2 | two components: v2 (25 scores) and dinov2 probe | lambda 3 | 70.6 [65.0, 76.9] | 7.6 [3.0, 12.5] | +5.6 [−0.8, +12.3] | −10.4 [−17.4, −3.4] | +22.6 [+6.1, +39.3] | 71.7 / 7.0 | 80.7 / 3.6 | **better** |
| L2 | two components: v2 (25 scores) and dinov2 probe | lambda 5 | 67.2 [61.5, 73.8] | 6.3 [2.0, 11.2] | +2.2 [−4.5, +8.6] | −11.7 [−18.8, −4.1] | +21.7 [+4.8, +39.0] | 68.2 / 6.0 | 77.9 / 2.5 | **better** |
| L3 | two components: v2 (25 scores, mirror and zoom) and dinov2 probe | lambda 0.5 | 83.6 [77.8, 89.6] | 16.0 [9.9, 21.8] | +18.6 [+12.2, +25.2] | −2.0 [−10.0, +5.5] | +15.2 [−3.2, +35.4] | 82.8 / 16.8 | 88.4 / 10.0 | no clear difference |
| L3 | two components: v2 (25 scores, mirror and zoom) and dinov2 probe | lambda 0.75 | 82.9 [77.2, 88.9] | 15.0 [9.1, 20.8] | +17.9 [+11.6, +24.3] | −3.0 [−10.8, +4.5] | +17.1 [−0.9, +37.0] | 82.5 / 15.7 | 87.7 / 8.5 | no clear difference |
| L3 | two components: v2 (25 scores, mirror and zoom) and dinov2 probe | lambda 1 | 81.0 [75.1, 87.6] | 13.1 [7.3, 18.8] | +16.0 [+9.4, +22.9] | −4.9 [−12.6, +2.5] | +20.2 [+2.1, +39.6] | 80.7 / 13.4 | 87.1 / 7.5 | **better** |
| L3 | two components: v2 (25 scores, mirror and zoom) and dinov2 probe | lambda 1.5 | 77.8 [71.9, 84.7] | 11.6 [5.8, 17.6] | +12.8 [+6.5, +19.3] | −6.5 [−13.9, +0.8] | +21.0 [+3.4, +39.2] | 78.3 / 11.6 | 85.0 / 5.9 | **better** |
| L3 | two components: v2 (25 scores, mirror and zoom) and dinov2 probe | lambda 2 | 73.9 [68.0, 80.4] | 10.4 [4.6, 16.3] | +8.9 [+2.6, +15.5] | −7.6 [−15.3, −0.0] | +20.3 [+2.9, +38.2] | 75.0 / 10.2 | 82.8 / 5.0 | **better** |
| L3 | two components: v2 (25 scores, mirror and zoom) and dinov2 probe | lambda 3 | 70.6 [64.9, 76.9] | 7.2 [2.8, 12.0] | +5.6 [−0.7, +12.0] | −10.8 [−17.6, −3.7] | +23.1 [+7.0, +39.6] | 71.5 / 6.6 | 80.7 / 3.5 | **better** |
| L3 | two components: v2 (25 scores, mirror and zoom) and dinov2 probe | lambda 5 | 66.9 [61.2, 73.7] | 5.5 [1.5, 10.1] | +1.9 [−5.0, +8.4] | −12.5 [−19.9, −5.0] | +22.7 [+5.6, +39.9] | 68.6 / 5.9 | 78.4 / 2.4 | **better** |
| M0 | five components: CLIP, specialist, v2, both probes | lambda 0.5 | 89.7 [84.9, 94.2] | 9.6 [5.2, 14.5] | +24.7 [+17.9, +31.1] | −8.4 [−15.5, −1.2] | +34.2 [+16.1, +51.9] | 88.8 / 10.4 | 91.2 / 7.9 | **better** |
| M0 | five components: CLIP, specialist, v2, both probes | lambda 0.75 | 89.5 [84.6, 94.0] | 9.4 [4.9, 14.3] | +24.5 [+17.6, +30.8] | −8.6 [−15.7, −1.4] | +34.5 [+16.4, +52.5] | 88.6 / 10.2 | 91.0 / 7.2 | **better** |
| M0 | five components: CLIP, specialist, v2, both probes | lambda 1 | 88.5 [83.7, 93.3] | 8.7 [4.4, 13.7] | +23.5 [+16.8, +29.9] | −9.3 [−16.3, −2.0] | +35.2 [+17.3, +52.8] | 87.6 / 9.1 | 90.5 / 6.4 | **better** |
| M0 | five components: CLIP, specialist, v2, both probes | lambda 1.5 | 86.6 [81.4, 91.8] | 7.8 [3.6, 12.7] | +21.6 [+15.1, +27.6] | −10.2 [−17.2, −3.0] | +35.4 [+18.2, +52.4] | 86.0 / 8.2 | 89.5 / 5.1 | **better** |
| M0 | five components: CLIP, specialist, v2, both probes | lambda 2 | 85.6 [80.5, 90.9] | 7.3 [3.0, 12.2] | +20.6 [+14.3, +26.6] | −10.7 [−18.0, −3.5] | +35.6 [+18.4, +52.6] | 84.8 / 7.7 | 89.0 / 4.4 | **better** |
| M0 | five components: CLIP, specialist, v2, both probes | lambda 3 | 83.6 [78.4, 89.1] | 6.1 [2.3, 10.2] | +18.6 [+12.4, +24.4] | −11.9 [−18.8, −4.9] | +36.3 [+20.1, +52.5] | 82.8 / 6.4 | 87.8 / 3.7 | **better** |
| M0 | five components: CLIP, specialist, v2, both probes | lambda 5 | 80.3 [74.9, 86.3] | 3.0 [1.1, 5.3] | +15.3 [+9.4, +21.1] | −15.0 [−21.4, −8.4] | +38.9 [+24.6, +53.4] | 79.3 / 3.4 | 86.4 / 2.3 | **better** |

### 9. Stacking

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 | stacking, logistic regression | lambda 0.5 | 70.4 [64.1, 78.4] | 26.4 [18.9, 32.7] | +5.4 [+2.3, +9.2] | +8.4 [+4.7, +11.8] | −16.5 [−25.1, −7.2] | 71.8 / 24.3 | 83.8 / 12.0 | worse |
| S1 | stacking, logistic regression | lambda 0.75 | 68.6 [62.3, 76.5] | 24.3 [16.9, 30.6] | +3.5 [+0.5, +7.1] | +6.3 [+3.1, +9.5] | −11.8 [−19.5, −4.3] | 69.6 / 22.0 | 81.5 / 10.0 | worse |
| S1 | stacking, logistic regression | lambda 1 | 66.9 [60.6, 74.8] | 21.5 [14.5, 27.8] | +1.9 [−1.2, +5.4] | +3.5 [+0.4, +6.8] | −6.3 [−13.6, +0.8] | 67.6 / 19.1 | 79.7 / 7.9 | no clear difference |
| S1 | stacking, logistic regression | lambda 1.5 | 62.5 [56.1, 70.2] | 16.5 [10.0, 22.7] | −2.5 [−5.3, +0.5] | −1.5 [−6.4, +3.1] | +1.3 [−7.9, +10.9] | 63.3 / 13.4 | 76.7 / 5.4 | no clear difference |
| S1 | stacking, logistic regression | lambda 2 | 59.5 [53.3, 67.0] | 14.9 [8.0, 21.3] | −5.5 [−8.5, −2.8] | −3.1 [−8.2, +1.4] | +2.3 [−6.5, +12.0] | 60.2 / 12.0 | 74.5 / 4.3 | no clear difference |
| S1 | stacking, logistic regression | lambda 3 | 53.8 [47.8, 61.4] | 11.3 [5.6, 16.8] | −11.2 [−15.0, −7.7] | −6.7 [−12.0, −2.3] | +3.7 [−5.8, +13.8] | 55.0 / 9.9 | 69.1 / 3.3 | no clear difference |
| S1 | stacking, logistic regression | lambda 5 | 46.0 [40.3, 52.9] | 3.8 [1.1, 6.8] | −19.0 [−23.7, −14.8] | −14.2 [−19.2, −8.5] | +5.9 [−6.6, +16.8] | 46.6 / 2.8 | 62.5 / 1.3 | no clear difference |
| S2 | stacking, boosted trees | lambda 0.5 | 71.8 [66.2, 78.3] | 24.1 [17.7, 29.8] | +6.8 [+3.0, +10.9] | +6.1 [+1.0, +10.9] | −10.4 [−21.8, +1.9] | 72.5 / 22.1 | 83.8 / 12.0 | no clear difference |
| S2 | stacking, boosted trees | lambda 0.75 | 67.8 [62.1, 74.7] | 23.1 [16.8, 28.8] | +2.8 [−0.6, +6.4] | +5.1 [+0.1, +9.7] | −9.4 [−19.6, +2.5] | 69.0 / 20.8 | 81.5 / 10.1 | no clear difference |
| S2 | stacking, boosted trees | lambda 1 | 65.8 [60.1, 72.8] | 21.1 [14.8, 26.9] | +0.8 [−2.8, +4.4] | +3.1 [−1.7, +7.5] | −5.8 [−15.8, +4.7] | 66.6 / 19.0 | 80.3 / 8.5 | no clear difference |
| S2 | stacking, boosted trees | lambda 1.5 | 62.4 [56.6, 69.4] | 16.9 [10.8, 22.7] | −2.6 [−6.3, +1.0] | −1.1 [−5.6, +3.1] | +0.6 [−8.5, +10.4] | 63.1 / 14.9 | 77.7 / 6.3 | no clear difference |
| S2 | stacking, boosted trees | lambda 2 | 59.2 [53.4, 66.1] | 14.0 [8.4, 19.3] | −5.8 [−9.3, −2.3] | −4.0 [−8.1, −0.0] | +3.5 [−5.1, +12.2] | 59.7 / 12.6 | 76.0 / 4.9 | no clear difference |
| S2 | stacking, boosted trees | lambda 3 | 54.2 [48.4, 61.2] | 10.8 [5.8, 15.9] | −10.8 [−15.0, −6.9] | −7.2 [−12.4, −2.1] | +4.6 [−6.0, +15.1] | 53.0 / 9.8 | 73.3 / 3.6 | no clear difference |
| S2 | stacking, boosted trees | lambda 5 | 48.6 [42.8, 55.4] | 7.5 [3.5, 12.1] | −16.4 [−21.4, −11.9] | −10.5 [−16.4, −4.5] | +4.2 [−8.2, +16.6] | 47.9 / 6.8 | 70.5 / 2.6 | no clear difference |

### Pareto frontier

Points that no other measured point beats on both numbers. It is picked from all rows above, so it is optimistic.

| Id | Idea | Operating point | Accuracy | Error when answering | Accuracy vs baseline | Error vs baseline | Utility vs baseline | `val_v2` only: acc / err | Not weighted: acc / err | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| N2 | bioclip2 zero-shot tta alone | lambda 0.5 | 93.2 [90.2, 95.9] | 5.7 [3.2, 8.7] | +28.2 [+20.7, +34.5] | −12.3 [−18.6, −5.6] | +45.4 [+29.2, +60.7] | 92.0 / 6.5 | 92.8 / 6.2 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 0.75 | 92.9 [89.8, 95.7] | 5.5 [3.0, 8.3] | +27.9 [+20.6, +34.2] | −12.5 [−19.0, −5.7] | +45.6 [+29.0, +61.8] | 91.8 / 6.2 | 92.4 / 5.5 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 0.75 | 92.8 [89.7, 95.7] | 4.7 [2.6, 7.1] | +27.8 [+20.5, +34.2] | −13.3 [−19.6, −6.7] | +47.1 [+31.1, +62.2] | 91.6 / 5.4 | 92.5 / 5.3 | **better** |
| N3 | bioclip2 knn alone | lambda 1 | 92.3 [88.9, 95.4] | 3.8 [1.9, 6.4] | +27.3 [+19.6, +33.8] | −14.2 [−20.7, −7.1] | +48.6 [+30.8, +64.7] | 91.8 / 3.7 | 91.6 / 4.4 | **better** |
| N3 | bioclip2 knn alone | lambda 1.5 | 91.7 [88.3, 95.0] | 2.4 [1.1, 4.0] | +26.7 [+19.3, +33.0] | −15.6 [−22.1, −8.3] | +50.8 [+33.2, +66.0] | 91.2 / 2.1 | 91.1 / 3.2 | **better** |
| N3 | bioclip2 knn alone | lambda 2 | 90.0 [86.2, 93.6] | 2.2 [1.0, 3.8] | +25.0 [+17.5, +31.5] | −15.8 [−22.2, −8.4] | +49.4 [+32.1, +64.6] | 89.6 / 2.0 | 90.3 / 2.6 | **better** |
| N3 | bioclip2 knn alone | lambda 3 | 87.8 [83.9, 91.8] | 1.5 [0.6, 2.4] | +22.8 [+15.5, +29.3] | −16.6 [−23.0, −9.6] | +48.8 [+32.5, +63.9] | 87.2 / 1.8 | 89.2 / 2.1 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 3 | 84.0 [78.7, 89.7] | 1.3 [0.5, 2.3] | +19.0 [+12.6, +25.6] | −16.7 [−23.2, −9.7] | +45.4 [+29.8, +60.4] | 82.7 / 1.5 | 88.6 / 1.8 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 3 | 82.0 [76.4, 87.8] | 0.9 [0.3, 1.5] | +17.0 [+10.4, +23.3] | −17.2 [−23.6, −10.1] | +44.1 [+28.6, +59.1] | 80.5 / 1.0 | 87.8 / 1.4 | **better** |
| K3 | two components: v2 (25 scores, mirror and zoom) and bioclip2 zero-shot | lambda 5 | 80.6 [75.1, 86.6] | 0.7 [0.2, 1.2] | +15.6 [+9.3, +21.5] | −17.3 [−23.7, −10.4] | +43.0 [+27.8, +57.8] | 79.1 / 0.9 | 86.7 / 1.0 | **better** |
| N2 | bioclip2 zero-shot tta alone | lambda 5 | 80.5 [74.8, 86.5] | 0.7 [0.2, 1.2] | +15.5 [+8.6, +22.0] | −17.3 [−23.8, −10.4] | +43.0 [+27.1, +58.0] | 79.6 / 0.8 | 85.8 / 0.9 | **better** |
<!-- results:end -->

## Earlier experiments

Prompts, learning rates, adapter v3, the first score-based fusion and the guard: README section 6 and 7, `docs/NUMBERS.md` sections 11 to 18. Those were 8 experiments: 2 prompts, 2 learning rates, 1 larger training set, 1 logistic fusion, 1 guard, 1 other prompt at answer time.
