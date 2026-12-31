# Step 8: are the `no_tumor` images really T1?

**No. 227 of 1,207 `no_tumor` images (18.8%) are not T1, and 61 of those are not even MRI: they are CT scans.** This is significant and changes findings A3 and the preprocessing/validation plan. The file names (`_t1`) and README ("All images are T1-weighted") are wrong for this class.

The image the question started from, `train_02653_no_ax_t1`, is FLAIR.

## Counts (`no_tumor`, visual labels)

| Split | Plane | T1 | T1c | T2 | FLAIR | CT | unclear | All |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| test | axial | 34 | 1 | 0 | 10 | 5 | 2 | 52 |
| test | coronal | 48 | 0 | 0 | 0 | 0 | 0 | 48 |
| test | sagittal | 40 | 0 | 0 | 0 | 0 | 0 | 40 |
| train | axial | 128 | 13 | 14 | 125 | 56 | 16 | 352 |
| train | coronal | 299 | 4 | 0 | 7 | 0 | 0 | 310 |
| train | sagittal | 394 | 0 | 0 | 10 | 0 | 1 | 405 |
| **All** | | **943** | **18** | **14** | **152** | **61** | **19** | **1,207** |

- T1 family (T1 + T1c): 961. Non-T1 (T2 + FLAIR + CT): 227. Unclear: 19.
- Test: 123 T1 family, **15 non-T1**, 2 unclear (of 140). Train: 838, **212**, 17 (of 1,067).
- The problem is concentrated in **axial** slices: in train, only 141 of 352 axial `no_tumor` images are T1 family.
- Confidence: 1,017 high, 184 medium, 6 low.

## Relation to the size and EXIF shortcut

| Label | 216x369 | 369x369 | 512x512 | other | with EXIF rotation |
|---|---:|---:|---:|---:|---:|
| T1 / T1c | 354 | 363 | 137 | 107 | 672 |
| T2 | 0 | 0 | 14 | 0 | 0 |
| FLAIR | 0 | 0 | 146 | 6 | 0 |
| CT | 0 | 0 | 61 | 0 | 0 |
| unclear | 0 | 0 | 19 | 0 | 0 |

`no_tumor` looks like at least two different collections:

1. **717 images at 216x369 / 369x369**: all T1, includes all 672 EXIF-rotated files.
2. **377 images at 512x512**: only 137 are T1 family; the other 240 are FLAIR, CT, T2 or unclear.

## Tumor classes (spot check of 100 random images)

99 look T1 family (most visibly contrast-enhanced; T1 and T1c were not separated here) and **1 is FLAIR** (`brisc2025_train_01395_me_ax_t1.jpg`). So tumor classes are **not proven pure**. 1 of 100 is consistent with a true rate between about 0.03% and 5.4% (95% exact binomial interval). The other 4,693 tumor images were not screened.

## Method

- All 1,207 `no_tumor` images viewed on 6x8 contact sheets (`exif_transpose` applied), with a few doubtful ones re-viewed at about 400 px.
- T1 reference: 60 random tumor images. Signs: CSF dark, white matter brighter than grey matter, bright fat.
- Label rules: **T2** CSF bright; **FLAIR** CSF dark but grey matter brighter than white matter, often bright periventricular signal; **CT** very bright skull bone, flat grey brain; **T1c** obvious bright vessels or enhancing tissue; **unclear** otherwise.
- Labels: `08_sequence_labels.csv` (all 1,207 plus the 100 spot-check images). Examples: `08_examples.png`. Script: `eda_scripts/08_sequence_check.py`.

## Automatic cross-check

K-means on pixel features only (foreground intensity histogram, radial brightness profile, saturated-pixel share). Visual labels were used only to name each cluster afterwards. 19 unclear images excluded.

| k | Agreement (T1 family / FLAIR+T2 / CT) | CT recall | FLAIR+T2 recall | T1 family recall |
|---:|---:|---:|---:|---:|
| 8 | 0.880 | 0.74 | 0.36 | 0.98 |
| 12 | 0.890 | 0.89 | 0.27 | 1.00 |
| 20 | 0.912 | 0.80 | 0.51 | 0.99 |

Calling everything T1 would score 0.809. **The automatic signal clearly supports the CT labels and only weakly supports the FLAIR/T2 labels**, which rest mainly on visual reading.

## Limitations

- Labels come from one AI reader (Claude), not a radiologist, with no second reading. Treat individual FLAIR, T2 and T1c labels as provisional.
- Thumbnails of 256 px. T1 versus T1c is unreliable for images without obvious enhancement, so T1c is likely under-counted.
- No sequence metadata exists, so nothing here can be confirmed from the files.
- Seen in passing, not counted or verified: many non-T1 images look like repeats of the same few slices; some `no_tumor` images show visible lesions (a cerebellar mass, large cystic areas, CT bleeding). "No tumor" does not mean "healthy", and label errors are possible. A radiologist should check these.

## What this changes

**A3 (shortcut): stays Critical and is wider than reported.** Image modality itself predicts the class: every CT and every T2 image in the data viewed is `no_tumor`, and FLAIR is almost only `no_tumor`. A model can score well by recognising "CT or FLAIR". Converting to grayscale and stripping metadata does nothing against this.

**Preprocessing and validation plan:**

1. **Primary experiment: T1 family only.** Drop `no_tumor` labelled T2, FLAIR, CT or unclear from train and test: train keeps 838 `no_tumor`, test keeps 123.
2. **Primary test set: 879 images** (glioma 254, meningioma 207, pituitary 295, no_tumor 123), that is the 896 leak-cleaned set minus 17 `no_tumor`. Keep reporting official and leak-cleaned scores for comparison.
3. **Filtering makes the size shortcut stronger**: 717 of the 961 remaining `no_tumor` images (75%) are then the 216x369 / 369x369 group. Keep the geometry normalisation and the shortcut controls.
4. Report specificity and false-positive rate separately for the two `no_tumor` collections, and separately on the excluded non-T1 images as an out-of-scope stress test.
5. Screen all 4,793 tumor images for non-T1 before claiming the tumor classes are T1.
6. Ask a radiologist to confirm the labels, starting with medium and low confidence.
7. Statements to correct when the reports are next updated: "all images are T1" (from the README and external summary), and the description of `no_tumor` as differing only in format.
