# BRISC 2025 — Step 2 Image Profile Report

**Source archive:** `archive.zip` (read strictly in memory via Python `zipfile`; never extracted)  
**Script:** `src/eda/03_profile.py` (executed with `python -I`)  
**Machine-readable metrics:** `outputs/03_profile.json`  
**Generated figures:**
- `outputs/03_class_plane_distribution.png`
- `outputs/03_resolutions.png`
- `outputs/03_intensity_histograms.png`
- `outputs/03_sample_grid.png`

---

## Executive Summary & Integrity Checks

- **Images analyzed:** **6,000** JPEG images in `classification_task` (5,000 train / 1,000 test) and **4,793** JPEG images in `segmentation_task` (3,933 train / 860 test; paired with 4,793 PNG masks). Decode errors: **0**.
- **Exact task overlap:** All **4,793** `segmentation_task` images match the **4,793** tumor-bearing (`glioma`, `meningioma`, `pituitary`) `classification_task` images 1-to-1 by `(split, basename)` and are **100% byte-identical** (`4,793 / 4,793` identical SHA-256 hashes). `segmentation_task` contains **0** `no_tumor` images.
- **Metadata & manifest verification:** Every image (`6,000` classification + `4,793` segmentation) matches `brisc2025/manifest.csv` with **0** missing entries and **0** mismatches on decoded `(width, height)`, `tumor_label`, `plane_label`, or `sha256`. Folder labels match filename codes with **0** mismatches across all 6,000 classification images, and folder splits match filename splits with **0** mismatches across all 10,793 images.
- **Documentation discrepancy:** `brisc2025/README.md` lists the no-tumor filename code as `nt`, whereas all 1,207 actual `no_tumor` filenames and `manifest.csv` use `no`.
- **Key modeling risks uncovered:**
  1. **Train-to-test shift:** `no_tumor` drops from **21.34%** in train to **14.00%** in test (pushing the classification imbalance ratio from **1.3655** to **2.1857**), while `axial` views increase from **31.90%** in train to **39.80%** in test.
  2. **Resolution shortcut:** `glioma` is **100.00%** `512x512` (1 unique resolution) and `pituitary` is **97.55%** `512x512`, whereas `no_tumor` is only **31.23%** `512x512` — with **59.40%** at `369x369` (363) or `216x369` (354), resolutions that never appear in any tumor class.
  3. **Mode & EXIF orientation confounding:** `no_tumor` is **100.00%** `RGB` (vs. **12.42%** `RGB` for `glioma`), and **672 / 1,207 (55.68%)** of `no_tumor` images carry non-identity EXIF orientation tags (`309` coronal with EXIF=3 [180°], `363` sagittal with EXIF=8 [90° CCW]), compared to **0 / 4,793 (0.00%)** tumor images.
  4. **Exact pseudo-grayscale RGB:** All **3,134** `RGB` images in `classification_task` (and all **1,927** in `segmentation_task`) have **strictly identical R, G, and B channels** (`max |R-G|, |R-B|, |G-B| = 0` on 100.00% of RGB images).

---

## 1. Class Distribution per Split & Imbalance Ratio

### 1.1 `classification_task` (4 classes, N = 6,000)

| Class | Train Count | Train % | Test Count | Test % | Total Count | Total % |
|---|---:|---:|---:|---:|---:|---:|
| `glioma` | 1,147 | 22.94% | 254 | 25.40% | 1,401 | 23.35% |
| `meningioma` | 1,329 | 26.58% | 306 | 30.60% | 1,635 | 27.25% |
| `pituitary` | 1,457 | 29.14% | 300 | 30.00% | 1,757 | 29.28% |
| `no_tumor` | 1,067 | 21.34% | 140 | 14.00% | 1,207 | 20.12% |
| **Total** | **5,000** | **100.00%** | **1,000** | **100.00%** | **6,000** | **100.00%** |

- **Imbalance Ratio (`max_class / min_class`):**
  - **Train:** `1,457 / 1,067` = **1.3655** (`pituitary` vs. `no_tumor`)
  - **Test:** `306 / 140` = **2.1857** (`meningioma` vs. `no_tumor`)
  - **Total:** `1,757 / 1,207` = **1.4557** (`pituitary` vs. `no_tumor`)

### 1.2 `segmentation_task` Images (3 tumor classes, N = 4,793)

`segmentation_task` contains tumor-bearing slices only (`no_tumor` count = **0** in both train and test).

| Class | Train Count | Train % | Test Count | Test % | Total Count | Total % |
|---|---:|---:|---:|---:|---:|---:|
| `glioma` | 1,147 | 29.16% | 254 | 29.53% | 1,401 | 29.23% |
| `meningioma` | 1,329 | 33.79% | 306 | 35.58% | 1,635 | 34.11% |
| `pituitary` | 1,457 | 37.05% | 300 | 34.88% | 1,757 | 36.66% |
| `no_tumor` | 0 | 0.00% | 0 | 0.00% | 0 | 0.00% |
| **Total** | **3,933** | **100.00%** | **860** | **100.00%** | **4,793** | **100.00%** |

- **Imbalance Ratio (`max_class / min_class` among present classes):**
  - **Train:** `1,457 / 1,147` = **1.2703** (`pituitary` vs. `glioma`)
  - **Test:** `306 / 254` = **1.2047** (`meningioma` vs. `glioma`)
  - **Total:** `1,757 / 1,401` = **1.2541** (`pituitary` vs. `glioma`)

---

## 2. Anatomical Plane Distribution (Per Class and Split)

**Encoding status:** Anatomical plane **is explicitly encoded** in both:
1. Every image filename (`brisc2025_<split>_<index>_<class_code>_<plane_code>_t1.jpg`, where `ax` = axial, `co` = coronal, `sa` = sagittal), and
2. `brisc2025/manifest.csv` and `brisc2025/manifest.json` (`plane_code`, `plane_label`).

All 10,793 images across both tasks parse cleanly with **0** unknown plane tokens and **0** filename-vs-manifest discrepancies.

![Class and Anatomical Plane Distribution](figures/03_class_plane_distribution.png)

### 2.1 `classification_task` — Plane Distribution by Split and Class

Percentages in class rows are within-class shares for that split; percentages in `All Classes` rows are split totals.

#### Train Split (N = 5,000)

| Class | Axial | Coronal | Sagittal | Total |
|---|---:|---:|---:|---:|
| `glioma` | 394 (34.35%) | 430 (37.49%) | 323 (28.16%) | 1,147 |
| `meningioma` | 423 (31.83%) | 426 (32.05%) | 480 (36.12%) | 1,329 |
| `pituitary` | 426 (29.24%) | 510 (35.00%) | 521 (35.76%) | 1,457 |
| `no_tumor` | 352 (32.99%) | 310 (29.05%) | 405 (37.96%) | 1,067 |
| **All Classes (Train)** | **1,595 (31.90%)** | **1,676 (33.52%)** | **1,729 (34.58%)** | **5,000** |

#### Test Split (N = 1,000)

| Class | Axial | Coronal | Sagittal | Total |
|---|---:|---:|---:|---:|
| `glioma` | 85 (33.46%) | 81 (31.89%) | 88 (34.65%) | 254 |
| `meningioma` | 137 (44.77%) | 86 (28.10%) | 83 (27.12%) | 306 |
| `pituitary` | 124 (41.33%) | 90 (30.00%) | 86 (28.67%) | 300 |
| `no_tumor` | 52 (37.14%) | 48 (34.29%) | 40 (28.57%) | 140 |
| **All Classes (Test)** | **398 (39.80%)** | **305 (30.50%)** | **297 (29.70%)** | **1,000** |

#### Total (`classification_task`, N = 6,000)

| Class | Axial | Coronal | Sagittal | Total |
|---|---:|---:|---:|---:|
| `glioma` | 479 (34.19%) | 511 (36.47%) | 411 (29.34%) | 1,401 |
| `meningioma` | 560 (34.25%) | 512 (31.31%) | 563 (34.43%) | 1,635 |
| `pituitary` | 550 (31.30%) | 600 (34.15%) | 607 (34.55%) | 1,757 |
| `no_tumor` | 404 (33.47%) | 358 (29.66%) | 445 (36.87%) | 1,207 |
| **All Classes (Total)** | **1,993 (33.22%)** | **1,981 (33.02%)** | **2,026 (33.77%)** | **6,000** |

### 2.2 `segmentation_task` Images — Plane Distribution by Split and Class

Per-class counts for `glioma`, `meningioma`, and `pituitary` are identical to `classification_task` above; split totals exclude `no_tumor`:

| Split | Axial | Coronal | Sagittal | Total |
|---|---:|---:|---:|---:|
| **Train** | 1,243 (31.60%) | 1,366 (34.73%) | 1,324 (33.66%) | 3,933 |
| **Test** | 346 (40.23%) | 257 (29.88%) | 257 (29.88%) | 860 |
| **Total** | **1,589 (33.15%)** | **1,623 (33.86%)** | **1,581 (32.99%)** | **4,793** |

*Notable split shift:* Across both tasks, the test split is notably enriched in **axial** slices (`39.80%` classification test vs. `31.90%` train; `40.23%` segmentation test vs. `31.60%` train), driven especially by `meningioma` (`44.77%` axial in test vs. `31.83%` in train) and `pituitary` (`41.33%` axial in test vs. `29.24%` in train).

---

## 3. Image Resolutions (Width / Height Summary & Top-10 Resolutions)

All dimensions below are directly decoded from JPEG headers via PIL (`Image.size`, stored pixel dimensions; 0 mismatches against `manifest.csv`). Note that applying EXIF transposition does not alter `(width, height)` for any image in this dataset, because all 363 EXIF Orientation=8 (90° CCW) images are square (`369x369`) and all 309 EXIF Orientation=3 (180°) rotations preserve dimensions.

![Image Resolution Profile](figures/03_resolutions.png)

### 3.1 Summary Statistics (Width & Height in Pixels)

| Task / Subset | Images | Unique W×H | Width Min | Width Median | Width Max | Width Mean | Height Min | Height Median | Height Max | Height Mean | Square (`W=H`) | Portrait (`H>W`) | Landscape (`W>H`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Classification (Total)** | **6,000** | **183** | **174** | **512.0** | **1,365** | 472.57 | **195** | **512.0** | **1,427** | 483.88 | 5,341 (89.02%) | 589 (9.82%) | 70 (1.17%) |
| Classification (Train) | 5,000 | 167 | 180 | 512.0 | 1,365 | 475.11 | 202 | 512.0 | 1,427 | 485.89 | 4,517 (90.34%) | 436 (8.72%) | 47 (0.94%) |
| Classification (Test) | 1,000 | 101 | 174 | 512.0 | 1,149 | 459.89 | 195 | 512.0 | 1,019 | 473.82 | 824 (82.40%) | 153 (15.30%) | 23 (2.30%) |
| **Segmentation (Total)** | **4,793** | **140** | **174** | **512.0** | **1,365** | 501.36 | **195** | **512.0** | **1,427** | 502.30 | 4,577 (95.49%) | 163 (3.40%) | 53 (1.11%) |
| Segmentation (Train) | 3,933 | 124 | 180 | 512.0 | 1,365 | 505.03 | 202 | 512.0 | 1,427 | 505.63 | 3,816 (97.03%) | 87 (2.21%) | 30 (0.76%) |
| Segmentation (Test) | 860 | 99 | 174 | 512.0 | 1,149 | 484.56 | 195 | 512.0 | 1,019 | 487.06 | 761 (88.49%) | 76 (8.84%) | 23 (2.67%) |

#### Per-Class Resolution Breakdown (`classification_task`, N = 6,000)

| Class | Images | Unique W×H | Width (Min / Med / Max) | Height (Min / Med / Max) | `512x512` Count (%) | Square % | Portrait % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `glioma` | 1,401 | 1 | 512 / 512.0 / 512 | 512 / 512.0 / 512 | 1,401 (100.00%) | 100.00% | 0.00% |
| `meningioma` | 1,635 | 127 | 174 / 512.0 / 1,275 | 195 / 512.0 / 1,427 | 1,389 (84.95%) | 87.22% | 9.79% |
| `pituitary` | 1,757 | 16 | 201 / 512.0 / 1,365 | 202 / 512.0 / 1,365 | 1,714 (97.55%) | 99.60% | 0.17% |
| `no_tumor` | 1,207 | 47 | 187 / 369.0 / 1,024 | 210 / 369.0 / 1,024 | 377 (31.23%) | 63.30% | 35.29% |

### 3.2 Top-10 Most Common Resolutions

#### `classification_task` (Total, N = 6,000)

| Rank | Resolution (W×H) | Count | % of 6,000 | Primary Class Composition |
|---:|---|---:|---:|---|
| 1 | `512x512` | 4,881 | 81.35% | All 4 classes (1,401 gl / 1,389 me / 1,714 pi / 377 no) |
| 2 | `369x369` | 363 | 6.05% | 100% `no_tumor` (363) |
| 3 | `216x369` | 354 | 5.90% | 100% `no_tumor` (354) |
| 4 | `256x256` | 32 | 0.53% | 28 `pituitary`, 2 `meningioma`, 2 `no_tumor` |
| 5 | `187x369` | 21 | 0.35% | 100% `no_tumor` (21) |
| 6 | `225x225` | 20 | 0.33% | 15 `meningioma`, 5 `no_tumor` |
| 7 | `202x369` | 19 | 0.32% | 100% `no_tumor` (19) |
| 8 | `210x369` | 12 | 0.20% | 100% `no_tumor` (12) |
| 9 | `236x236` | 11 | 0.18% | 100% `no_tumor` (11) |
| 10 | `442x442` | 10 | 0.17% | 7 `meningioma`, 2 `no_tumor`, 1 `pituitary` |

*(Top-10 cover **5,723 / 6,000 = 95.38%** of classification images; remaining 277 images span 173 distinct resolutions.)*

#### `segmentation_task` Images (Total, N = 4,793)

| Rank | Resolution (W×H) | Count | % of 4,793 |
|---:|---|---:|---:|
| 1 | `512x512` | 4,504 | 93.97% |
| 2 | `256x256` | 30 | 0.63% |
| 3 | `225x225` | 15 | 0.31% |
| 4 | `442x442` | 8 | 0.17% |
| 5 | `455x500` | 5 | 0.10% |
| 6 | `554x554` | 5 | 0.10% |
| 7 | `201x251` | 5 | 0.10% |
| 8 | `200x223` | 4 | 0.08% |
| 9 | `212x237` | 4 | 0.08% |
| 10 | `210x240` | 4 | 0.08% |

*(Top-10 cover **4,584 / 4,793 = 95.64%** of segmentation images; remaining 209 images span 130 distinct resolutions, predominantly in `meningioma`.)*

---

## 4. Image Modes, Channels & RGB Pseudo-Grayscale Verification

All **6,000** `classification_task` images and all **4,793** `segmentation_task` images are **JPEG** format in exclusively two PIL modes: **`L`** (1-channel 8-bit grayscale) and **`RGB`** (3-channel 8-bit). Zero `RGBA`, `P`, `CMYK`, or 16-bit images exist.

### 4.1 Mode Distribution by Task, Split, and Class

| Scope | Total Images | Mode `L` (1-ch) Count (%) | Mode `RGB` (3-ch) Count (%) | RGB Exact Pseudo-Grayscale (`R == G == B`) | RGB Non-Identical Channels |
|---|---:|---:|---:|---:|---:|
| **Classification (Total)** | **6,000** | **2,866 (47.77%)** | **3,134 (52.23%)** | **3,134 / 3,134 (100.00%)** | **0 (0.00%)** |
| Classification (Train) | 5,000 | 2,284 (45.68%) | 2,716 (54.32%) | 2,716 / 2,716 (100.00%) | 0 (0.00%) |
| Classification (Test) | 1,000 | 582 (58.20%) | 418 (41.80%) | 418 / 418 (100.00%) | 0 (0.00%) |
| **Segmentation (Total)** | **4,793** | **2,866 (59.80%)** | **1,927 (40.20%)** | **1,927 / 1,927 (100.00%)** | **0 (0.00%)** |
| Segmentation (Train) | 3,933 | 2,284 (58.07%) | 1,649 (41.93%) | 1,649 / 1,649 (100.00%) | 0 (0.00%) |
| Segmentation (Test) | 860 | 582 (67.67%) | 278 (32.33%) | 278 / 278 (100.00%) | 0 (0.00%) |
| *Class: `glioma`* | 1,401 | 1,227 (87.58%) | 174 (12.42%) | 174 / 174 (100.00%) | 0 (0.00%) |
| *Class: `meningioma`* | 1,635 | 709 (43.36%) | 926 (56.64%) | 926 / 926 (100.00%) | 0 (0.00%) |
| *Class: `pituitary`* | 1,757 | 930 (52.93%) | 827 (47.07%) | 827 / 827 (100.00%) | 0 (0.00%) |
| *Class: `no_tumor`* | 1,207 | 0 (0.00%) | 1,207 (100.00%) | 1,207 / 1,207 (100.00%) | 0 (0.00%) |

- **Pseudo-grayscale conclusion:** **100.00%** of `RGB` images across both tasks have **bit-exact identical channels** (`max(|R-G|, |R-B|, |G-B|) = 0` for all 3,134 classification RGB images and all 1,927 segmentation RGB images). Every image in BRISC 2025 is single-channel grayscale in information content, so data loaders should explicitly standardize mode (`.convert("L")` for 1-channel models or `.convert("RGB")` for 3-channel pretrained backbones) to avoid shape crashes or accidental mode-based leakage.

### 4.2 EXIF Orientation Tag Audit

| Task | Class | Plane | EXIF Orientation Tag | Meaning | Count |
|---|---|---|---:|---|---:|
| `classification` | `no_tumor` | `coronal` | `3` | Rotate 180° | 309 |
| `classification` | `no_tumor` | `sagittal` | `8` | Rotate 90° CCW (270° CW) | 363 |
| `classification` | `no_tumor` | `sagittal` | `1` | Normal (identity) | 5 |
| `classification` | `meningioma` | `axial` / `coronal` / `sagittal` | `1` | Normal (identity) | 6 (3 / 2 / 1) |
| `segmentation` | `meningioma` | `axial` / `coronal` / `sagittal` | `1` | Normal (identity) | 6 (3 / 2 / 1) |

All remaining **10,104** images have no EXIF orientation tag (`None`). Because **672** `no_tumor` images (`55.68%` of `no_tumor`) require EXIF transposition to display right-side-up — while **0** tumor images have non-identity EXIF tags — pipelines using `PIL.Image.open()` without `ImageOps.exif_transpose()` will feed rotated/upside-down `no_tumor` images into training and evaluation.

---

## 5. Pixel Intensity Statistics & Histograms per Class

Exact statistics were computed over all pixels using 256-bin `int64` histograms on uint8 grayscale intensities (`[0, 255]`). Because all `RGB` images are exact pseudo-grayscale (`R == G == B`), `R` equals `L` with zero quantization loss. Since `segmentation_task` images are 100% byte-identical to the tumor classes of `classification_task`, their per-class pixel intensity statistics for `glioma`, `meningioma`, and `pituitary` are numerically identical (both sets are stored explicitly in `03_profile.json`).

![Pixel Intensity Histograms by Class](figures/03_intensity_histograms.png)

### 5.1 Pooled All-Pixel Statistics per Class (0–255 uint8 scale; All Splits)

| Class | Total Pixels | Min | Max | Mean | Std | Mean [0–1] | Std [0–1] | p1 | p5 | p10 | p25 | p50 | p75 | p90 | p95 | p99 | `== 0` (%) | `<= 5` (%) | `== 255` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `glioma` | 367,263,744 | 0 | 255 | 33.35 | 40.14 | 0.1308 | 0.1574 | 0 | 0 | 0 | 2 | 7 | 61 | 86 | 110 | 162 | 20.29% | 48.17% | 0.0004% |
| `meningioma` | 396,776,452 | 0 | 255 | 42.57 | 48.84 | 0.1669 | 0.1915 | 0 | 0 | 0 | 3 | 15 | 75 | 107 | 137 | 196 | 14.12% | 41.11% | 0.0680% |
| `pituitary` | 458,760,751 | 0 | 255 | 49.11 | 42.68 | 0.1926 | 0.1674 | 0 | 0 | 2 | 7 | 50 | 76 | 100 | 126 | 178 | 8.17% | 18.88% | 0.0048% |
| `no_tumor` | 187,728,055 | 0 | 255 | 51.68 | 56.77 | 0.2027 | 0.2226 | 0 | 0 | 0 | 1 | 30 | 93 | 127 | 155 | 234 | 23.46% | 36.82% | 0.1125% |

### 5.2 Non-Zero Foreground & Per-Image Intensity Variation (All Splits)

| Class | Non-Zero Mean | Non-Zero Std | Non-Zero p50 | Non-Zero p95 | Per-Image Mean (Mean ± Std; Med) | Per-Image Std (Mean ± Std; Med) | Train Pooled Mean ± Std | Test Pooled Mean ± Std |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `glioma` | 41.84 | 40.82 | 40 | 118 | 33.35 ± 8.66 (med 32.31) | 38.78 ± 5.71 (med 38.87) | 33.10 ± 40.06 | 34.45 ± 40.49 |
| `meningioma` | 49.56 | 49.30 | 43 | 143 | 44.91 ± 16.06 (med 41.14) | 47.53 ± 8.86 (med 45.76) | 41.72 ± 47.89 | 46.96 ± 53.25 |
| `pituitary` | 53.48 | 41.83 | 56 | 129 | 48.97 ± 8.21 (med 49.46) | 41.40 ± 4.79 (med 41.38) | 49.44 ± 42.72 | 47.47 ± 42.45 |
| `no_tumor` | 67.52 | 56.04 | 67 | 166 | 50.25 ± 13.92 (med 49.79) | 52.17 ± 10.26 (med 50.16) | 51.94 ± 56.86 | 49.09 ± 55.74 |

*Observations from the histograms:*
- **Strong inter-class brightness and background separation:** `no_tumor` has the brightest foreground distribution (non-zero mean **67.52**, p99 **234**, `0.1125%` saturated at 255) alongside the highest exact-zero background share (**23.46%**), while `glioma` is the darkest (mean **33.35**, non-zero mean **41.84**, `48.17%` of pixels `<= 5`) and `pituitary` has the lowest dark-background fraction (`8.17%` at 0, `18.88% <= 5`). Per-image intensity normalization (e.g., z-score or percentile clipping) is strongly advisable to prevent classifiers from relying on global scanner/source brightness cues.
- **Sharp intensity-211 spike in `meningioma`:** Visible in the log-density plot at intensity 211; direct inspection confirmed this comes from 4 `meningioma` images (`train_01384` and `test_00261` with 54,018 pixels == 211 each, plus `train_01303` and `test_00314` with 6,023 pixels == 211 each).

---

## 6. Sample Grid (3 Images per Class)

**Selection rule:** Deterministic — for each of the 4 classes, the median-indexed `train` image from each anatomical plane (`axial`, `coronal`, `sagittal`) was selected. Images are displayed in raw stored pixel orientation; non-identity EXIF orientation tags are annotated in subplot headers.

![Sample MRI Grid (3 Images per Class)](figures/03_sample_grid.png)

| Class | Axial Sample | Coronal Sample | Sagittal Sample |
|---|---|---|---|
| `glioma` | `brisc2025_train_00198_gl_ax_t1.jpg` (512×512, L) | `brisc2025_train_00610_gl_co_t1.jpg` (512×512, L) | `brisc2025_train_00986_gl_sa_t1.jpg` (512×512, L) |
| `meningioma` | `brisc2025_train_01359_me_ax_t1.jpg` (512×512, RGB) | `brisc2025_train_01784_me_co_t1.jpg` (512×512, RGB) | `brisc2025_train_02237_me_sa_t1.jpg` (512×512, RGB) |
| `pituitary` | `brisc2025_train_03757_pi_ax_t1.jpg` (512×512, L) | `brisc2025_train_04225_pi_co_t1.jpg` (512×512, RGB) | `brisc2025_train_04740_pi_sa_t1.jpg` (512×512, RGB) |
| `no_tumor` | `brisc2025_train_02653_no_ax_t1.jpg` (512×512, RGB) | `brisc2025_train_02984_no_co_t1.jpg` (216×369, RGB, **EXIF=3**) | `brisc2025_train_03341_no_sa_t1.jpg` (369×369, RGB, **EXIF=8**) |

*(Note: In the raw pixel grid above, `brisc2025_train_03341_no_sa_t1.jpg` clearly appears rotated 90° due to its unapplied EXIF=8 tag, and `brisc2025_train_02984_no_co_t1.jpg` carries EXIF=3 [180°].)*
