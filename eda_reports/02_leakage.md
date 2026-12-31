# BRISC 2025: leakage and duplicates

Source: `archive.zip`, read in memory, not extracted. 10,793 images (masks excluded): classification 5,000 train / 1,000 test, segmentation 3,933 train / 860 test.

## Verdict

**The official train/test split leaks, in both tasks.**

| Test images with a copy in train | Classification (of 1000) | Segmentation (of 860) |
|---|---|---|
| Identical file (MD5) | 7 | 7 |
| Identical decoded pixels | 101 | 101 |
| Same slice (thumbnail correlation >= 0.99) | **104 (10.4%)** | **104 (12.1%)** |
| Same slice or very similar (also 0.95-0.99 with pHash <= 8) | 269 | 269 |

- Same slice, by class (classification): meningioma 99/306 (32%), pituitary 5/300, glioma 0, no_tumor 0. Segmentation counts are the same.
- MD5 alone misses most of it: 94 of the 101 pixel-identical test images have different file bytes.
- MD5 and pixel-identical copies are facts. The two correlation rows depend on a threshold chosen here (see Method).

## 1. Exact duplicates (MD5)

| Scope | Classification: pairs / files | Segmentation: pairs / files |
|---|---|---|
| Within train | 41 / 73 | 32 / 55 |
| Within test | 5 / 10 | 4 / 8 |
| Train vs test | 9 / 16 (7 test, 9 train) | 9 / 16 (7 test, 9 train) |

- Classification train: 35 duplicate groups, 38 redundant files, largest group 3. Test: 5 groups, 5 redundant.
- Segmentation train: 26 groups, 29 redundant files, largest group 3. Test: 4 groups, 4 redundant.

Identical decoded greyscale pixels (includes the MD5 pairs):

| Scope | Classification: pairs / files | Segmentation: pairs / files |
|---|---|---|
| Within train | 41 / 73 | 32 / 55 |
| Within test | 8 / 16 | 7 / 14 |
| Train vs test | 110 / 205 (101 test, 104 train) | 110 / 205 (101 test, 104 train) |

## 2. Near-duplicates, train vs test (pHash)

| Criterion | Classification: pairs / test / train | Segmentation: pairs / test / train |
|---|---|---|
| pHash <= 4 | 440 / 324 / 398 | 438 / 322 / 396 |
| pHash <= 8 | 2213 / 745 / 1539 | 2084 / 700 / 1449 |
| pHash <= 4 and corr >= 0.99 | 138 / 104 / 106 | 138 / 104 / 106 |
| pHash <= 8 and corr >= 0.99 | 138 / 104 / 106 | 138 / 104 / 106 |
| pHash <= 8 and 0.95 <= corr < 0.99 | 220 / 169 / 217 | 220 / 169 / 217 |

**Do not use the raw pHash counts as a leak count.** pHash matches many different brain slices (dark background, similar head outline). Every corr >= 0.99 pair also has pHash <= 4.

Within-split near-duplicates (pairs / files):

| Scope | pHash <= 4 | pHash <= 8 | corr >= 0.99 |
|---|---|---|---|
| Classification train | 870 / 1247 | 5695 / 3442 | 55 / 92 |
| Classification test | 39 / 72 | 186 / 258 | 23 / 40 |
| Segmentation train | 803 / 1136 | 5076 / 3012 | 46 / 74 |
| Segmentation test | 31 / 56 | 156 / 215 | 20 / 34 |

## 3. Cross-label conflicts

**No conflict found among real copies.** 0 pairs with different labels for MD5, identical pixels, corr >= 0.99, or pHash <= 8 with corr >= 0.95. This holds within and across splits, in each task.

pHash alone does return different-label pairs, all with corr < 0.95:

| | Classification: all / train vs test | Segmentation: all / train vs test |
|---|---|---|
| pHash <= 4 | 23 / 3 pairs | 20 / 2 pairs |
| pHash <= 8 | 1485 / 354 pairs | 1240 / 301 pairs |

I read these as pHash false matches. They were not inspected one by one.

## 4. Classification vs segmentation

- All 4,793 segmentation images are also in classification: same filename, same MD5, same split, same label.
- The 1,207 classification files with no segmentation counterpart are all `no_tumor`.
- No segmentation-only files.
- Unique MD5 values: classification 5,950 of 6,000 files; segmentation 4,753 of 4,793; 4,753 shared.

Crossing tasks and splits (matters if you train one task and test the other, or do multi-task learning):

| | By filename | MD5 | corr >= 0.99 | pHash <= 4 | pHash <= 8 |
|---|---|---|---|---|---|
| Segmentation test images found in classification train | 0 | 7 | 104 | 322 | 702 |
| Segmentation train images found in classification test | 0 | 9 | 106 | 397 | 1458 |

The last four columns count only twins under a different filename.

## 5. Examples

`02_leakage_examples.png`: 8 classification test/train pairs (2 MD5-identical, 2 with corr >= 0.999, 2 with corr 0.99-0.995, 2 with corr 0.95-0.99). No cross-label example, because none passed the check.

## Recommendations

1. Remove the 104 leaked test images (or their 106 train twins) before reporting test metrics, and report both the official and cleaned scores. Meningioma scores on the official split are the most affected.
2. Stricter option: remove all 269 flagged test images.
3. Deduplicate train, and group near-duplicates together when making a validation split.

## Method

- MD5 of file bytes; MD5 of decoded greyscale pixels; `imagehash.phash` (64-bit).
- All pairs compared with vectorised numpy (exhaustive, so no BK-tree).
- Verification: Pearson correlation of 64x64 greyscale thumbnails. Thresholds were set by looking at a few sampled classification pairs per correlation band: >= 0.99 looked like the same slice (re-encoded, rescaled or slightly shifted); 0.95-0.99 looked like adjacent slices or other scans of what appears to be the same patient.
- `manifest.csv` SHA-256 matches all 10,793 images.

## Cannot be determined

- **Patient-level leakage.** The manifest has no patient or study ID, so the number of patients shared between train and test is unknown. The 269 figure is not a patient count, and the true patient overlap may be larger.
- **Flipped, rotated or heavily cropped copies** were not searched for.

## Files and reproduction

`02_leakage_pairs.csv` (19,631 rows): every same-task pair and every cross-split cross-task pair that has equal MD5, pHash <= 8 or corr >= 0.99. Filter on `cross_split`, `md5_equal`, `pixels_equal`, `phash_dist`, `thumb_corr`, `cross_label`. Cross-task copies under the same filename are left out.

```
python -I eda_scripts/02_hash.py hashes.pkl
python -I eda_scripts/02_leakage.py hashes.pkl
```
