# Step 9: cleaned, uniform dataset (`data_clean/`)

Script: `eda_scripts/09_prepare.py` (`python -I`, reads `archive.zip` in memory). All self-checks pass (`ALL SELF-CHECKS PASSED`).

**Result: 5,642 images kept (train 4,770, test 872), 358 excluded (train 230, test 128). 4,684 have masks (all tumor images); 958 `no_tumor` have none.**

## Pipeline (identical for every image)

1. `exif_transpose`, keep pixels only. No EXIF, ICC or other metadata in the PNGs (checked).
2. `convert("L")`.
3. Head box: Gaussian blur (radius 2), threshold `max(10, 0.06 * p99.5)`, bounding box of pixels above it, plus 4% margin. The box is also widened to contain the whole mask. Zero-padded to a square, same geometry for the mask.
4. Resize to 512x512: image bilinear (PIL antialiases), mask nearest. Mask binarized `>= 128` **before** geometry, saved as `{0,255}`.
5. PNG, `compress_level=6`, name = original stem + `.png`.

If no head is found (fewer than 1% of pixels above threshold) the whole frame is used (`shortcut`; this did not matter in the sample I looked at, not counted).

## Exclusions (`data_clean/excluded.csv`)

| Reason | Split / class | Rows |
|---|---|---:|
| Test image is a same-slice copy of a train image (`thumb_corr >= 0.99` or `pixels_equal`) | test meningioma 99, test pituitary 5 | 104 |
| Duplicate inside test (kept first by file name) | glioma 1, meningioma 3, no_tumor 3 | 7 |
| Sequence check: CT | train 56, test 5 | 61 |
| Sequence check: FLAIR | train 142, test 10 | 152 |
| Sequence check: T2 | train 14 | 14 |
| Sequence check: unclear | train 17, test 2 | 19 |
| FLAIR found in tumor spot check (`train_01395`) | train meningioma | 1 |
| **Total** | | **358** |

Notes: leak and duplicate rules use the classification-task rows of `02_leakage_pairs.csv`; segmentation images are byte-identical copies, so they are covered. Within-test groups were formed after the leak drops, so a dropped image does not also count as the "kept" one. `train_01395` is the only tumor image dropped for sequence.

## Counts before / after (axial / coronal / sagittal)

| Split | Class | Before | After |
|---|---|---|---|
| test | glioma | 85 / 81 / 88 | 85 / 80 / 88 |
| test | meningioma | 137 / 86 / 83 | 72 / 65 / 67 |
| test | pituitary | 124 / 90 / 86 | 122 / 87 / 86 |
| test | no_tumor | 52 / 48 / 40 | 34 / 46 / 40 |
| train | glioma | 394 / 430 / 323 | 394 / 430 / 323 |
| train | meningioma | 423 / 426 / 480 | 422 / 426 / 480 |
| train | pituitary | 426 / 510 / 521 | 426 / 510 / 521 |
| train | no_tumor | 352 / 310 / 405 | 141 / 303 / 394 |

Totals after: train 4,770 (glioma 1,147, meningioma 1,328, pituitary 1,457, no_tumor 838); test 872 (glioma 253, meningioma 204, pituitary 295, no_tumor 120).

Consequences to know about:
- **Train `no_tumor` axial falls to 141** (from 352): few healthy axial examples now, versus 394 to 426 tumor axial images per class. Class and plane balance for `no_tumor` is worse; use class weights or report per plane.
- Test meningioma halves (306 to 204) and test axial `no_tumor` is only 34, so per-plane test metrics for those cells are noisy.
- The 216x369 / 369x369 images are 717 of 961 `no_tumor` T1-family images before cleaning; after resizing to a common 512x512 square they are no longer distinguishable by shape, but may still differ in texture and blur (sources differ). Keep the shortcut control from the plan.

## `manifest_clean.csv`

Columns exactly: `filename,split,label,plane,image_path,mask_path,group_id,orig_width,orig_height,sequence_check`. Paths relative to `data_clean/`; `mask_path` empty for `no_tumor`.

- `orig_width/height`: stored size before cleaning (EXIF transposition does not change sizes in this data).
- `sequence_check`: `T1` 940, `T1c` 18 for `no_tumor`; `spot_T1` 95 (tumor images from the 100-image check that were kept, one was dropped as FLAIR and four were removed by the other exclusions); `unchecked` 4,589. 08 does not separate T1 from T1c for tumor images.
- `group_id` (patient proxy): connected components of classification-task pairs with (`pHash <= 8` and `thumb_corr >= 0.95`) or MD5-equal or pixel-equal. Train ids `tr####` are built from train-train pairs only, test ids `te####` from test-test pairs only, so a test image never merges train groups. Train: 4,321 groups (4,017 singletons, largest 7). Test: 864 groups (856 singletons, largest 2). Groups are computed on the full original set, then filtered to kept rows.
- Caveat: these groups only catch near-identical slices, not other slices of the same patient. Expect residual patient leakage in GroupKFold.

## Self-checks (all asserted in the script)

- Every image 512x512, mode L, no EXIF/ICC.
- Every mask 512x512, values subset of `{0,255}`, non-empty (every kept tumor mask survives resizing).
- Every tumor row has a mask, no `no_tumor` row has one; image and mask file counts match the manifest.
- No excluded file is present; kept plus excluded equals 6,000.
- No test PNG has the same MD5 as a train PNG.
- Counts before and after printed above.

## Not done / limits

- Test copies of train images were removed, but near-similar (0.95 to 0.99) slices remain: 269 flagged in `02_leakage.md` minus those dropped.
- Cleaned PNGs are not lossless w.r.t. the JPEG originals (resampled), as intended.
- Tumor images were not screened for non-T1 beyond the 100 spot checks.
