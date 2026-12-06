# CVCY-VLM4 - Data Exploration Log

## Step 1: Metadata and split sizes

Command:

```
python -c "import pandas as pd; m=pd.read_csv('data/metadata.csv'); print(m.head()); print(m.split.value_counts())"
```

Output:

```
train 9987
val   1161
```

Analysis: 11148 images in total. Columns: image_id, observation_id, observer_id, date, region, species, split.

## Step 2: Images per species

Output: 25 species, about 400 train and 41-51 val images each.

Analysis: balanced inside the data. The real app traffic is not balanced (see app_uploads.csv), so accuracy must be reported both balanced and usage-weighted.

## Step 3: Old dates

Output: 51 images dated before 2008 (50 train, 1 val). The val one is img_01939, dated 1965-02-20.

Analysis: the date is user-entered on iNaturalist and may be wrong. The model does not see the date, so impact on training is probably small. Logged as low severity.

## Step 4: Month distribution

Output: April to July have about 2225 images each, other months about 280 each.

Analysis: about 80% of images are from April-July. Winter plumage and migration are under-represented, and val has the same skew. Not yet measured: accuracy by season.

## Step 5: Missing region

Output: 35 rows have no region.

Analysis: the VLM sees only the image, so the effect on training is likely none. Logged as low severity.

## Step 6: Largest observer

Output: observer 15803 has 129 images (110 train, 19 val). Second largest has 52.

Analysis: about 1.2% of the data, not dominant. Low severity note.

## Step 7: Observers shared between train and val

Output: 625 of 1161 val images come from observers who also appear in train. 408 observers appear in both splits.

Analysis: this is a possible leakage path, not a proven one. Fix: split by observer_id.

## Step 8: Image integrity

Output: 11148 metadata rows, 11148 files, 0 missing, 0 extra, 0 corrupt. Smallest side: min 16 px, median 375 px. 6 exact-duplicate groups (same MD5), 0 of them cross train/val.

Analysis: files are clean. Which images the 6 groups contain is still to be listed (see Appendix A).

## Step 9: Near duplicates (dHash)

Output: 152 of 1161 val images have a train image with hamming distance <= 4. In the first 15 pairs shown, same_obs is False and same_species is True.

Analysis: this is a candidate list, not confirmed leakage. dHash is a 9x8 grayscale fingerprint and can match different photos with plain backgrounds. TODO: review the pairs in Appendix B by eye and record how many are truly the same photo.

## Step 10: Exact-duplicate groups

Command:

```
uv run scripts/list_dup_groups.py
```

Output: 13 images in 6 MD5 groups, 7 redundant copies. 5 groups are in train only, 1 group (2 images, a crow) is in val only, none cross the split. In 5 of 6 groups the images share one observation_id, so the observation-level split keeps them together.

Analysis: one group is a label conflict. img_00241 (Cyanocitta cristata) and img_00750 (Poecile atricapillus) are the same file from observer 9476 in two different observations, so at least one label is wrong. Both are in train. TODO: open both images and decide which label is correct. The val group counts one photo twice in 1161 images (effect under 0.1 point).## Step 10: Exact-duplicate groups

@table report/tables/issues_summary.csv | All data issues found so far (status shows what is confirmed and what is only a candidate).

Output: 13 images in 6 MD5 groups, none crossing train/val. One group is the same file labelled as two species (img_00241, img_00750).

@figure report/figures/near_dup_hamming.png | Near-duplicate candidates by dHash distance and species agreement. A matching fingerprint is not proof of the same photo.

## Step 11: Licences

@figure report/figures/licences.png | ATTRIBUTION.csv: 4808 of 5073 rows are CC-BY-NC.

Analysis: the file has no image id and 5073 rows for 11148 images, so a licence cannot be linked to an image. Commercial use is a legal risk to be decided, not fixed in code.

## Step 12: Checking the teammate's claims

@figure report/figures/usage_vs_balanced.png | App usage (bars) against the balanced validation set (dashed line).

@figure report/figures/token_prob_reliability.png | The teammate VLM's token_prob is informative; its stated confidence is 0.95 on 1161 of 1161 images.

Analysis: the stated confidence is constant, so the reported ECE of 0.11 only measures the gap between 0.95 and the overall accuracy. With the deployment config (stated, abstain below 0.9) the model never abstains (coverage 100%).

## Step 13: Effect of each problem

@table report/tables/effects_old_val.csv | Accuracy, coverage and wrong suggestions per upload on the original val (1161 images).

@figure report/figures/systems_old_val.png | All systems side by side.

@figure report/figures/observer_leakage.png | Accuracy on val images from observers seen in train vs new observers.

Analysis: synonym normalisation raises the specialist from 66.0% to 72.8% and the fused base system from 70.5% to 77.2%, so the real gap to the teammate fused system is 7.5 points, not 14. The observer effect is about 4 points for the teammate model and 3 points for CLIP and the specialist, with overlapping intervals.

@table report/tables/per_species_regression.csv | Per-species change of the production fused system (n about 46 per species, so single rows are noisy).

@figure report/figures/per_species_weighted_delta.png | Where the production system got better or worse, weighted by app usage.
## Next

- TODO: license file (ATTRIBUTION.csv)
- TODO: label errors (needs the predictions files)