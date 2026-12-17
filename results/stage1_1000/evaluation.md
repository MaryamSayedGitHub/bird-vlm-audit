# stage1_1000 against language only

Made by `src/evaluate.py`. Both models saw the same training photos.
Before: language only. Now: stage1_1000.

## dev (500 photos)

| Measure | Before | Now | Difference, points | Clear? |
|---|---|---|---|---|
| VLM alone, every photo counts the same: accuracy | 74.4% [71.2, 77.4] | 74.8% [71.8, 77.6] | +0.4 [-2.0, +2.8] | no |
| VLM alone, every photo counts the same: error when answering | 25.5% [22.4, 28.6] | 25.1% [22.2, 28.0] | -0.4 [-2.8, +2.0] | no |
| VLM alone, by usage: accuracy | 52.3% [46.3, 58.2] | 48.4% [43.3, 53.5] | -4.0 [-9.3, +1.3] | no |
| VLM alone, by usage: error when answering | 47.6% [41.7, 53.6] | 51.6% [46.4, 56.7] | +4.0 [-1.3, +9.4] | no |

### Each species, number of photos

| Species | Photos | Uploads | VLM right: before | VLM right: now |
|---|---|---|---|---|
| **All gulls** | 60 | 40.7% | 26 | 19 |
| Ring-billed Gull | 20 | 20.0% | 11 | 5 |
| American Herring Gull | 20 | 15.0% | 0 | 0 |
| California Gull | 20 | 5.7% | 15 | 14 |
| Song Sparrow | 20 | 14.0% | 12 | 17 |
| Savannah Sparrow | 20 | 11.0% | 2 | 1 |
| House Sparrow | 20 | 10.0% | 19 | 16 |
| Lincoln's Sparrow | 20 | 3.8% | 8 | 8 |
| Downy Woodpecker | 20 | 2.8% | 9 | 14 |
| Hairy Woodpecker | 20 | 2.3% | 14 | 16 |
| Cooper's Hawk | 20 | 1.9% | 18 | 17 |
| Red-tailed Hawk | 20 | 1.6% | 19 | 19 |
| American Robin | 20 | 1.4% | 18 | 17 |
| Northern Cardinal | 20 | 1.3% | 19 | 19 |
| Blue Jay | 20 | 1.1% | 18 | 17 |
| Mallard | 20 | 1.0% | 18 | 18 |
| Canada Goose | 20 | 0.9% | 17 | 17 |
| Red-winged Blackbird | 20 | 0.9% | 15 | 16 |
| European Starling | 20 | 0.8% | 16 | 17 |
| American Crow | 20 | 0.8% | 16 | 15 |
| Mourning Dove | 20 | 0.7% | 18 | 19 |
| Black-capped Chickadee | 20 | 0.7% | 17 | 19 |
| House Finch | 20 | 0.6% | 18 | 20 |
| American Goldfinch | 20 | 0.6% | 19 | 19 |
| Dark-eyed Junco | 20 | 0.6% | 17 | 15 |
| Great Blue Heron | 20 | 0.5% | 19 | 19 |

### Risk and coverage of the VLM alone

![Risk and coverage](risk_coverage_dev.png)

Values: `risk_coverage_dev.csv`.

**Rule fixed before the run (accuracy on dev, every photo counts the same): not shown with 1,000 photos.**

## val_v2 (536 photos)

| Measure | Before | Now | Difference, points | Clear? |
|---|---|---|---|---|
| VLM alone, every photo counts the same: accuracy | 73.3% [69.8, 76.6] | 75.2% [71.9, 78.4] | +1.9 [-0.3, +4.1] | no |
| VLM alone, by usage: accuracy | 54.0% [46.2, 61.1] | 61.3% [56.9, 66.1] | +7.4 [+2.4, +13.6] | yes |
| System 0.5 / 0.8, by usage: accuracy | 55.1% [48.4, 63.1] | 56.6% [49.9, 64.5] | +1.5 [+0.1, +3.5] | yes |
| System 0.5 / 0.8, by usage: error when answering | 24.1% [16.4, 31.3] | 22.3% [14.4, 29.6] | -1.8 [-4.1, +0.7] | no |
| System 0.5 / 0.8, every photo counts the same: accuracy | 72.2% [68.7, 75.9] | 73.5% [69.9, 77.2] | +1.3 [-0.1, +2.7] | no |
| System 0.5 / 0.8, every photo counts the same: error when answering | 10.2% [7.7, 12.6] | 9.4% [6.9, 11.9] | -0.8 [-2.1, +0.5] | no |

### Thresholds chosen by nested cross-validation, by usage

| Measure | Before | Now | Difference, points | Clear? |
|---|---|---|---|---|
| accuracy | 48.1% [40.0, 57.2] | 49.4% [41.3, 58.6] | +1.3 [-0.1, +2.9] | no |
| error when answering | 19.2% [11.1, 26.8] | 19.9% [12.4, 27.4] | +0.7 [-1.4, +3.2] | no |

Thresholds chosen most often (vote/solo): before 0.9/1.01 (13x), 0.6/1.01 (10x), 0.7/1.01 (1x); now 0.7/1.01 (13x), 0.9/1.01 (5x), 0.6/1.01 (2x).

### Each species, number of photos

| Species | Photos | Uploads | VLM right: before | VLM right: now | System right / not sure / wrong: before | now |
|---|---|---|---|---|---|---|
| **All gulls** | 68 | 40.7% | 24 | 28 | 22 / 25 / 21 | 23 / 26 / 19 |
| Ring-billed Gull | 21 | 20.0% | 11 | 16 | 5 / 9 / 7 | 6 / 8 / 7 |
| American Herring Gull | 28 | 15.0% | 0 | 0 | 7 / 8 / 13 | 7 / 10 / 11 |
| California Gull | 19 | 5.7% | 13 | 12 | 10 / 8 / 1 | 10 / 8 / 1 |
| Song Sparrow | 6 | 14.0% | 5 | 6 | 5 / 1 / 0 | 5 / 1 / 0 |
| Savannah Sparrow | 14 | 11.0% | 2 | 1 | 9 / 4 / 1 | 9 / 4 / 1 |
| House Sparrow | 18 | 10.0% | 15 | 16 | 14 / 3 / 1 | 14 / 3 / 1 |
| Lincoln's Sparrow | 29 | 3.8% | 15 | 14 | 11 / 17 / 1 | 11 / 15 / 3 |
| Downy Woodpecker | 17 | 2.8% | 6 | 12 | 7 / 1 / 9 | 9 / 2 / 6 |
| Hairy Woodpecker | 27 | 2.3% | 21 | 20 | 19 / 5 / 3 | 19 / 5 / 3 |
| Cooper's Hawk | 32 | 1.9% | 28 | 28 | 24 / 7 / 1 | 25 / 6 / 1 |
| Red-tailed Hawk | 32 | 1.6% | 28 | 28 | 30 / 2 / 0 | 29 / 3 / 0 |
| American Robin | 16 | 1.4% | 14 | 15 | 12 / 3 / 1 | 13 / 2 / 1 |
| Northern Cardinal | 24 | 1.3% | 23 | 23 | 23 / 1 / 0 | 23 / 1 / 0 |
| Blue Jay | 19 | 1.1% | 15 | 14 | 16 / 2 / 1 | 15 / 2 / 2 |
| Mallard | 26 | 1.0% | 25 | 25 | 25 / 0 / 1 | 25 / 0 / 1 |
| Canada Goose | 22 | 0.9% | 21 | 20 | 20 / 2 / 0 | 20 / 2 / 0 |
| Red-winged Blackbird | 16 | 0.9% | 12 | 10 | 9 / 6 / 1 | 11 / 4 / 1 |
| European Starling | 27 | 0.8% | 21 | 21 | 19 / 6 / 2 | 20 / 6 / 1 |
| American Crow | 22 | 0.8% | 20 | 20 | 20 / 2 / 0 | 20 / 2 / 0 |
| Mourning Dove | 21 | 0.7% | 21 | 21 | 21 / 0 / 0 | 21 / 0 / 0 |
| Black-capped Chickadee | 24 | 0.7% | 21 | 20 | 19 / 5 / 0 | 20 / 4 / 0 |
| House Finch | 18 | 0.6% | 13 | 14 | 15 / 3 / 0 | 15 / 3 / 0 |
| American Goldfinch | 14 | 0.6% | 13 | 14 | 13 / 1 / 0 | 13 / 1 / 0 |
| Dark-eyed Junco | 23 | 0.6% | 12 | 15 | 16 / 6 / 1 | 17 / 5 / 1 |
| Great Blue Heron | 21 | 0.5% | 18 | 18 | 18 / 3 / 0 | 17 / 4 / 0 |

### Risk and coverage of the VLM alone

![Risk and coverage](risk_coverage_val_v2.png)

Values: `risk_coverage_val_v2.csv`.

