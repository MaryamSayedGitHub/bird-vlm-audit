# Is the VLM wrong more often when the bird is small?

Made by `src/bird_size.py`. The photos of each species are cut into two halves: smaller and larger bird. Every species counts the same.

## v2 (language only, 4,440 photos)

894 photos. Bird found in 792; half of these birds fill less than 7% of the photo.

| Photos | Smaller bird | Larger bird | Difference, points |
|---|---|---|---|
| All species | 82.7% | 88.3% | -5.6 [-10.3, -1.0] |
| The 9 hard species | 70.1% | 72.6% | -2.4 [-13.8, +8.7] |

No bird found: 102 photos, accuracy 60.8%.

| Bird fills | Photos | Accuracy |
|---|---|---|
| 0 to 5% | 335 | 83.6% |
| 5 to 15% | 228 | 89.9% |
| 15 to 30% | 140 | 92.9% |
| 30 to 100% | 89 | 85.4% |

## stage1_1000 (vision too, 1,000 photos)

1036 photos. Bird found in 920; half of these birds fill less than 7% of the photo.

| Photos | Smaller bird | Larger bird | Difference, points |
|---|---|---|---|
| All species | 75.4% | 79.9% | -4.5 [-8.7, -0.4] |
| The 9 hard species | 55.6% | 54.7% | +0.9 [-7.2, +9.4] |

No bird found: 116 photos, accuracy 56.9%.

| Bird fills | Photos | Accuracy |
|---|---|---|
| 0 to 5% | 371 | 76.5% |
| 5 to 15% | 268 | 78.4% |
| 15 to 30% | 172 | 80.2% |
| 30 to 100% | 109 | 72.5% |

