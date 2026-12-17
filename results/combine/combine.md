# v2 + BioCLIP-2 against the delivered system

Made by `src/combine.py`. 894 photos (val_v2 + fusion), weighted by app usage. Before: fuse.py 0.5 / 0.8 with v2.
Every answer comes from a model that learned on other observers (5 folds x 5 random splits). Intervals: 95%, paired.

| System | Lambda | Accuracy: before -> now | Difference, points | Error when answering: before -> now | Difference, points | Clear? |
|---|---|---|---|---|---|---|
| v2 + BioCLIP-2 | 0.5 | 65.0% -> 91.7% | +26.7 [+19.2, +33.0] | 18.0% -> 8.2% | -9.8 [-16.6, -3.1] | **better** |
| v2 + BioCLIP-2 | 1 | 65.0% -> 91.1% | +26.0 [+18.6, +32.5] | 18.0% -> 5.7% | -12.3 [-19.0, -5.6] | **better** |
| v2 + BioCLIP-2 | 1.5 | 65.0% -> 88.4% | +23.4 [+16.6, +29.3] | 18.0% -> 3.2% | -14.9 [-21.5, -8.1] | **better** |
| v2 + BioCLIP-2 | 2 (main) | 65.0% -> 87.3% | +22.3 [+15.5, +28.2] | 18.0% -> 2.3% | -15.7 [-22.5, -8.8] | **better** |
| v2 + BioCLIP-2 | 3 | 65.0% -> 83.6% | +18.6 [+12.0, +24.8] | 18.0% -> 1.6% | -16.4 [-23.1, -9.3] | **better** |
| v2 + BioCLIP-2 on the cut photo | 0.5 | 65.0% -> 91.7% | +26.7 [+19.4, +33.0] | 18.0% -> 8.1% | -9.9 [-16.8, -3.1] | **better** |
| v2 + BioCLIP-2 on the cut photo | 1 | 65.0% -> 90.3% | +25.3 [+18.1, +31.6] | 18.0% -> 6.4% | -11.6 [-18.6, -4.9] | **better** |
| v2 + BioCLIP-2 on the cut photo | 1.5 | 65.0% -> 88.3% | +23.3 [+16.2, +29.5] | 18.0% -> 4.3% | -13.7 [-20.5, -6.7] | **better** |
| v2 + BioCLIP-2 on the cut photo | 2 (main) | 65.0% -> 87.7% | +22.7 [+15.7, +28.9] | 18.0% -> 3.1% | -14.9 [-21.8, -8.0] | **better** |
| v2 + BioCLIP-2 on the cut photo | 3 | 65.0% -> 85.0% | +20.0 [+13.2, +26.7] | 18.0% -> 1.7% | -16.3 [-23.0, -9.3] | **better** |
| BioCLIP-2 alone | 0.5 | 65.0% -> 93.2% | +28.2 [+20.6, +34.7] | 18.0% -> 6.1% | -11.9 [-18.7, -4.9] | **better** |
| BioCLIP-2 alone | 1 | 65.0% -> 91.7% | +26.7 [+19.2, +33.2] | 18.0% -> 4.3% | -13.8 [-20.6, -6.9] | **better** |
| BioCLIP-2 alone | 1.5 | 65.0% -> 89.4% | +24.4 [+17.5, +30.6] | 18.0% -> 3.2% | -14.8 [-21.6, -8.0] | **better** |
| BioCLIP-2 alone | 2 (main) | 65.0% -> 85.9% | +20.8 [+13.9, +26.8] | 18.0% -> 2.8% | -15.2 [-22.0, -8.4] | **better** |
| BioCLIP-2 alone | 3 | 65.0% -> 82.4% | +17.4 [+10.5, +23.9] | 18.0% -> 1.4% | -16.6 [-23.3, -9.6] | **better** |
| stage2_v2 (vision trained) + BioCLIP-2 | 0.5 | 65.0% -> 92.4% | +27.4 [+19.6, +33.9] | 18.0% -> 7.1% | -10.9 [-17.7, -4.1] | **better** |
| stage2_v2 (vision trained) + BioCLIP-2 | 1 | 65.0% -> 91.8% | +26.8 [+19.2, +33.2] | 18.0% -> 6.5% | -11.5 [-18.4, -4.8] | **better** |
| stage2_v2 (vision trained) + BioCLIP-2 | 1.5 | 65.0% -> 89.0% | +24.0 [+17.1, +30.0] | 18.0% -> 4.6% | -13.4 [-19.9, -6.8] | **better** |
| stage2_v2 (vision trained) + BioCLIP-2 | 2 (main) | 65.0% -> 87.4% | +22.4 [+15.6, +28.3] | 18.0% -> 2.4% | -15.6 [-22.1, -8.7] | **better** |
| stage2_v2 (vision trained) + BioCLIP-2 | 3 | 65.0% -> 83.7% | +18.7 [+12.3, +24.5] | 18.0% -> 1.4% | -16.6 [-23.3, -9.5] | **better** |

**Cut photos against whole photos (lambda 2):** accuracy +0.4 points [-1.5, +2.5], error +0.8 [-0.4, +2.1]. Not clearly better: the system uses whole photos.

Saved for `system.py`: v2 + BioCLIP-2, lambda 2, learned on all 894 photos (`weights/combine/params.json`).
Its numbers on new photos are expected to be like the nested ones above, not better.

### Each species: v2 + BioCLIP-2, lambda 2, against the delivered system

Mean over the 5 random splits, number of photos. Gulls first, then by uploads.

| Species | Photos | Uploads | Right / not sure / wrong: before | now |
|---|---|---|---|---|
| **All gulls** | 74 | 40.7% | 39 / 20 / 15 | 58.0 / 14.0 / 2.0 |
| Ring-billed Gull | 24 | 20.0% | 11 / 6 / 7 | 19.6 / 4.4 / 0.0 |
| American Herring Gull | 30 | 15.0% | 14 / 9 / 7 | 23.6 / 6.4 / 0.0 |
| California Gull | 20 | 5.7% | 14 / 5 / 1 | 14.8 / 3.2 / 2.0 |
| Song Sparrow | 23 | 14.0% | 15 / 4 / 4 | 22.4 / 0.6 / 0.0 |
| Savannah Sparrow | 29 | 11.0% | 24 / 4 / 1 | 27.8 / 0.6 / 0.6 |
| House Sparrow | 30 | 10.0% | 24 / 5 / 1 | 30.0 / 0.0 / 0.0 |
| Lincoln's Sparrow | 35 | 3.8% | 18 / 16 / 1 | 24.4 / 8.0 / 2.6 |
| Downy Woodpecker | 29 | 2.8% | 18 / 3 / 8 | 24.0 / 4.0 / 1.0 |
| Hairy Woodpecker | 31 | 2.3% | 21 / 6 / 4 | 20.8 / 2.2 / 8.0 |
| Cooper's Hawk | 40 | 1.9% | 30 / 8 / 2 | 37.2 / 2.8 / 0.0 |
| Red-tailed Hawk | 42 | 1.6% | 40 / 2 / 0 | 40.0 / 1.8 / 0.2 |
| American Robin | 42 | 1.4% | 34 / 6 / 2 | 38.2 / 2.0 / 1.8 |
| Northern Cardinal | 42 | 1.3% | 40 / 2 / 0 | 40.0 / 1.2 / 0.8 |
| Blue Jay | 38 | 1.1% | 32 / 5 / 1 | 36.0 / 1.6 / 0.4 |
| Mallard | 39 | 1.0% | 38 / 0 / 1 | 38.6 / 0.4 / 0.0 |
| Canada Goose | 41 | 0.9% | 37 / 4 / 0 | 37.0 / 3.6 / 0.4 |
| Red-winged Blackbird | 39 | 0.9% | 34 / 4 / 1 | 33.4 / 3.0 / 2.6 |
| European Starling | 40 | 0.8% | 31 / 8 / 1 | 35.6 / 4.4 / 0.0 |
| American Crow | 41 | 0.8% | 38 / 2 / 1 | 37.4 / 3.4 / 0.2 |
| Mourning Dove | 39 | 0.7% | 35 / 3 / 1 | 37.2 / 0.8 / 1.0 |
| Black-capped Chickadee | 40 | 0.7% | 32 / 8 / 0 | 35.0 / 4.8 / 0.2 |
| House Finch | 36 | 0.6% | 30 / 6 / 0 | 31.8 / 3.2 / 1.0 |
| American Goldfinch | 46 | 0.6% | 45 / 1 / 0 | 46.0 / 0.0 / 0.0 |
| Dark-eyed Junco | 37 | 0.6% | 28 / 8 / 1 | 32.0 / 1.6 / 3.4 |
| Great Blue Heron | 41 | 0.5% | 36 / 4 / 1 | 39.0 / 1.0 / 1.0 |
