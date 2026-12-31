# Data source

The data are **not in this repository**. Download the BRISC 2025 archive yourself and put it in the project root as `archive.zip`.

- Dataset: BRISC 2025, brain-tumour MRI for classification and segmentation (T1, three planes: axial, coronal, sagittal).
- Kaggle: `briscdataset/brisc2025` (e.g. `kaggle datasets download -d briscdataset/brisc2025`, then rename the file to `archive.zip`).
- Paper: arXiv:2506.14318.
- License: **CC BY 4.0**. Attribution: BRISC 2025 authors (arXiv:2506.14318); the images are used here unchanged except for the cleaning and preprocessing described in `outputs/report.md`.

## What the archive contains (from `outputs/01_inventory.md`)

| Part | Files |
|---|---|
| `classification_task/train` | 5 000 JPG (glioma 1 147, meningioma 1 329, pituitary 1 457, no_tumor 1 067) |
| `classification_task/test` | 1 000 JPG (glioma 254, meningioma 306, pituitary 300, no_tumor 140) |
| `segmentation_task/train` | 3 933 JPG images + 3 933 PNG masks |
| `segmentation_task/test` | 860 JPG images + 860 PNG masks |
| root | `README.md`, `manifest.csv` (+ `.sha256`), `manifest.json` (+ `.sha256`); 15 586 manifest rows |

After the cleaning in `src/eda/09_prepare.py` (duplicates and train/test leakage removed, no_tumor sequence check): **5 642 images** (train 4 770, test 872), 358 excluded (`outputs/09_prepare.md`).

## Where the files go

```
archive.zip      # the Kaggle download, project root
data_clean/      # built from it by src/eda/09_prepare.py (not in git)
data_preproc/    # built by src/dump_preprocessed.py (not in git)
```

## Integrity

The archive ships its own `manifest.csv` and `manifest.json` with SHA-256 sidecar files. `src/eda/01_inventory.py` checks both against their sidecars and each file against the manifest (result in `outputs/01_inventory.md`, section 2). We did not record a hash of `archive.zip` itself, so none is given here.
