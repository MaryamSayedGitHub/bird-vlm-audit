# stage2_v2 against language only

Made by `src/evaluate.py`. Both models saw the same training photos.
Before: language only. Now: stage2_v2.

## val_v2 (536 photos)

| Measure | Before | Now | Difference, points | Clear? |
|---|---|---|---|---|
| VLM alone, every photo counts the same: accuracy | 81.2% [77.7, 84.6] | 84.9% [81.7, 88.0] | +3.7 [+0.9, +6.6] | yes |
| VLM alone, by usage: accuracy | 73.8% [67.4, 80.5] | 76.6% [71.0, 82.2] | +2.8 [-2.7, +8.0] | no |
| System 0.5 / 0.8, by usage: accuracy | 66.5% [60.4, 73.5] | 69.4% [62.7, 76.9] | +2.9 [-0.8, +6.7] | no |
| System 0.5 / 0.8, by usage: error when answering | 17.4% [11.1, 23.6] | 17.3% [10.9, 23.8] | -0.1 [-3.6, +3.6] | no |
| System 0.5 / 0.8, every photo counts the same: accuracy | 77.2% [73.8, 80.9] | 80.6% [77.0, 84.1] | +3.4 [+1.1, +5.5] | yes |
| System 0.5 / 0.8, every photo counts the same: error when answering | 7.8% [5.6, 10.0] | 7.3% [5.1, 9.6] | -0.5 [-1.9, +1.0] | no |

### Thresholds chosen by nested cross-validation, by usage

| Measure | Before | Now | Difference, points | Clear? |
|---|---|---|---|---|
| accuracy | 62.8% [56.0, 70.9] | 64.0% [57.8, 71.3] | +1.2 [-3.2, +5.2] | no |
| error when answering | 18.6% [12.1, 25.1] | 16.3% [9.8, 23.0] | -2.2 [-6.0, +1.1] | no |

Thresholds chosen most often (vote/solo): before 0.5/0.7 (15x), 0.5/0.6 (5x), 0.8/0.8 (1x); now 0.7/0.7 (15x), 0.8/0.8 (4x), 0.7/0.9 (2x).

### Each species, number of photos

| Species | Photos | Uploads | VLM right: before | VLM right: now | System right / not sure / wrong: before | now |
|---|---|---|---|---|---|---|
| **All gulls** | 68 | 40.7% | 41 | 42 | 34 / 19 / 15 | 37 / 15 / 16 |
| Ring-billed Gull | 21 | 20.0% | 13 | 14 | 8 / 6 / 7 | 9 / 5 / 7 |
| American Herring Gull | 28 | 15.0% | 15 | 12 | 13 / 8 / 7 | 13 / 7 / 8 |
| California Gull | 19 | 5.7% | 13 | 16 | 13 / 5 / 1 | 15 / 3 / 1 |
| Song Sparrow | 6 | 14.0% | 6 | 6 | 6 / 0 / 0 | 6 / 0 / 0 |
| Savannah Sparrow | 14 | 11.0% | 9 | 10 | 10 / 3 / 1 | 10 / 2 / 2 |
| House Sparrow | 18 | 10.0% | 16 | 17 | 14 / 3 / 1 | 15 / 3 / 0 |
| Lincoln's Sparrow | 29 | 3.8% | 19 | 22 | 15 / 13 / 1 | 17 / 11 / 1 |
| Downy Woodpecker | 17 | 2.8% | 11 | 12 | 9 / 1 / 7 | 8 / 3 / 6 |
| Hairy Woodpecker | 27 | 2.3% | 18 | 19 | 19 / 5 / 3 | 21 / 3 / 3 |
| Cooper's Hawk | 32 | 1.9% | 30 | 31 | 25 / 5 / 2 | 26 / 5 / 1 |
| Red-tailed Hawk | 32 | 1.6% | 30 | 30 | 30 / 2 / 0 | 30 / 2 / 0 |
| American Robin | 16 | 1.4% | 14 | 15 | 12 / 3 / 1 | 15 / 0 / 1 |
| Northern Cardinal | 24 | 1.3% | 22 | 23 | 23 / 1 / 0 | 23 / 1 / 0 |
| Blue Jay | 19 | 1.1% | 15 | 17 | 16 / 2 / 1 | 17 / 1 / 1 |
| Mallard | 26 | 1.0% | 25 | 26 | 25 / 0 / 1 | 25 / 0 / 1 |
| Canada Goose | 22 | 0.9% | 20 | 20 | 20 / 2 / 0 | 20 / 2 / 0 |
| Red-winged Blackbird | 16 | 0.9% | 14 | 14 | 15 / 1 / 0 | 15 / 1 / 0 |
| European Starling | 27 | 0.8% | 22 | 22 | 20 / 6 / 1 | 21 / 5 / 1 |
| American Crow | 22 | 0.8% | 20 | 20 | 20 / 2 / 0 | 20 / 2 / 0 |
| Mourning Dove | 21 | 0.7% | 21 | 20 | 20 / 1 / 0 | 20 / 1 / 0 |
| Black-capped Chickadee | 24 | 0.7% | 21 | 21 | 18 / 6 / 0 | 20 / 4 / 0 |
| House Finch | 18 | 0.6% | 13 | 17 | 15 / 3 / 0 | 16 / 2 / 0 |
| American Goldfinch | 14 | 0.6% | 14 | 14 | 13 / 1 / 0 | 14 / 0 / 0 |
| Dark-eyed Junco | 23 | 0.6% | 16 | 17 | 17 / 5 / 1 | 18 / 4 / 1 |
| Great Blue Heron | 21 | 0.5% | 18 | 20 | 18 / 3 / 0 | 18 / 3 / 0 |

### Risk and coverage of the VLM alone

![Risk and coverage](risk_coverage_val_v2.png)

Values: `risk_coverage_val_v2.csv`.

## val_v2 + fusion (894 photos)

| Measure | Before | Now | Difference, points | Clear? |
|---|---|---|---|---|
| VLM alone, every photo counts the same: accuracy | 84.2% [81.7, 86.8] | 87.5% [85.2, 89.7] | +3.2 [+1.1, +5.3] | yes |
| VLM alone, by usage: accuracy | 72.4% [66.1, 79.3] | 75.0% [69.0, 81.2] | +2.6 [-2.3, +7.5] | no |
| System 0.5 / 0.8, by usage: accuracy | 65.0% [58.6, 72.7] | 68.4% [61.4, 76.1] | +3.4 [-0.6, +7.3] | no |
| System 0.5 / 0.8, by usage: error when answering | 18.0% [11.1, 24.7] | 17.5% [10.7, 24.4] | -0.5 [-3.8, +3.2] | no |
| System 0.5 / 0.8, every photo counts the same: accuracy | 80.4% [77.8, 83.2] | 83.0% [80.4, 85.7] | +2.6 [+1.0, +4.2] | yes |
| System 0.5 / 0.8, every photo counts the same: error when answering | 6.0% [4.4, 7.7] | 5.7% [4.1, 7.5] | -0.3 [-1.3, +0.8] | no |

### Thresholds chosen by nested cross-validation, by usage

| Measure | Before | Now | Difference, points | Clear? |
|---|---|---|---|---|
| accuracy | 59.1% [52.9, 66.4] | 62.0% [55.9, 69.5] | +2.9 [+0.6, +5.3] | yes |
| error when answering | 17.8% [10.6, 25.1] | 15.1% [8.6, 21.8] | -2.8 [-5.7, +0.1] | no |

Thresholds chosen most often (vote/solo): before 0.7/0.7 (15x), 0.5/0.7 (4x), 0.6/0.7 (3x); now 0.7/0.9 (11x), 0.7/0.7 (7x), 0.8/0.9 (5x).

