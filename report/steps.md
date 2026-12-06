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

Analysis: one group is a label conflict. img_00241 (Cyanocitta cristata) and img_00750 (Poecile atricapillus) are the same file from observer 9476 in two different observations, so at least one label is wrong. Both are in train. TODO: open both images and decide which label is correct. The val group counts one photo twice in 1161 images (effect under 0.1 point).
## Next

- TODO: license file (ATTRIBUTION.csv)
- TODO: label errors (needs the predictions files)