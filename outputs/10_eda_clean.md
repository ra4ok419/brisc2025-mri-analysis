# Step 10: Post-Cleaning EDA & Pre-Training Shortcut Gate (`data_clean/`)

- **Script:** `src/eda/10_eda_clean.py` (`python -u -I`, read-only w.r.t. `data_clean/`, `archive.zip`, and prior reports; runtime `519.7s`, seed `42`)
- **Machine-readable output:** `outputs/10_eda_clean.json`
- **Generated figures:**
  - `outputs/10_shortcut_probes.png`
  - `outputs/10_residual_fingerprints_and_dist.png`
  - `outputs/10_sample_grid.png`
  - `outputs/10_mean_images.png`
  - `outputs/10_mean_images_by_plane.png`

---

## Executive Verdict: **NOT OK TO TRAIN AS-IS (CRITICAL RESIDUAL SHORTCUTS REMAIN)**

Cleaning in Step 9 (`data_clean/`) achieved **100% container and format uniformity** — every image is now an identical `512×512` 8-bit grayscale (`L`) PNG with zero EXIF/ICC/ancillary chunks, and all 4,684 tumor masks are clean non-empty binary `{0, 255}` PNGs.

**However, `no_tumor` — and even the three tumor classes relative to one another — can STILL be recognised at near-ceiling accuracy WITHOUT looking at brain anatomy:**

| Pure Non-Anatomical Shortcut Probe | Model | 5-fold CV Bin bAcc / AUROC | Test Bin bAcc / AUROC | CV / Test 4-Class Macro-F1 | Verdict |
|---|---|---:|---:|---:|---|
| **a) `orig_width`, `orig_height`** *(pre-cleaning metadata — FORBIDDEN)* | HGB | 0.904 / 0.911 | **0.969 / 0.975** | 0.374 / 0.401 | Expected leak — never feed to models |
| **b) PNG file size (bytes, 1 scalar)** | HGB | 0.675 / 0.750 | **0.765 / 0.854** | **0.544 / 0.533** | **FAIL** — source/entropy shortcut |
| **d) Border / background ONLY (outside head mask)** | HGB | 0.945 / 0.990 | **0.982 / 0.998** | **0.854 / 0.858** | **CRITICAL FAIL** — 0 brain pixels used |
| **f) Noise / compression fingerprint (HP + FFT + blockiness)** | HGB | 0.961 / 0.995 | **0.977 / 0.997** | **0.851 / 0.846** | **CRITICAL FAIL** — scanner/resampling signature |

*(Chance baselines: binary balanced accuracy = `0.500`, binary AUROC = `0.500`, 4-class macro-F1 ≈ `0.250`.)*

**Key findings blocking naive training:**
1. **Background alone (`d`) achieves `0.998` test AUROC (`0.982` bal. acc) for `tumor vs no_tumor` and `0.858` 4-class macro-F1.** `no_tumor` exterior air is digital exact-zero (`bg_frac_zero` median `0.846`, `bg_mean` median `0.28`), whereas tumor scans carry scanner/JPEG background noise (`1–5` intensity; `bg_frac_zero` median `0.310–0.461`, `bg_mean` median `1.81–2.75`), and even `glioma`, `meningioma`, and `pituitary` separate from each other on background alone (`3-class tumor macro-F1 = 0.848 CV / 0.826 test`).
2. **Noise & compression fingerprints (`f`) achieve `0.997` test AUROC (`0.977` bal. acc) and `0.846` 4-class macro-F1.** Even JPEG 8×8 blockiness alone yields `0.810` CV / `0.779` test binary bal. acc (`0.865` / `0.802` AUROC). Critically, **even when restricted to native `512×512` images only** (dropping all 821 upsampled non-512 `no_tumor` scans), Probe `f` STILL gets `0.972` CV / `0.994` test bal. acc (`0.995` / `1.000` AUROC) with LogReg, proving the shortcut is not just upsampling blur but distinct source/scanner noise and compression statistics.
3. **The mean `no_tumor` image is visibly different from all tumor classes** (`r = 0.881`, `MAE = 12.3` vs pooled tumor mean, compared to `r = 0.984–0.995`, `MAE = 4.1–5.6` among tumor classes) — even **within each anatomical plane** (`coronal r = 0.744`, `axial r = 0.817`, `sagittal r = 0.924`). Coronal `no_tumor` is markedly narrower/taller with wide black sidebars and brighter central parenchyma.
4. **Linear per-image z-scoring alone does NOT remove the shortcut:** z-scored non-zero distribution shape alone (`diag_c_zscore_shape_only`) still gives `0.954` test bal. acc / `0.986` AUROC (HGB), and z-scored `32×32` thumbnails (`diag_e_thumb_zscore`) give `0.992` test bal. acc / `1.000` AUROC.
5. **Post-cleaning distribution shift & small cells:** `no_tumor × axial` drops to only **141 train / 34 test** images (12-cell imbalance `3.70×` train / `3.59×` test), and train-vs-test shift is highly significant (`class χ² p = 8.08e-5`, `plane χ² p = 2.32e-4`, `class×plane χ² p = 4.06e-8`).

**Action required before trusting any trained model:** Implement the concrete preprocessing + training-augmentation mitigations in **Section 5** (exterior background standardization/masking, non-linear intensity/histogram harmonization, resolution + blur + noise + JPEG domain randomization, anisotropic framing jitter, and post-mitigation re-gating / masked-brain evaluation).

---

## 1. File, Format & Metadata Uniformity

### 1.1 Technical Container Audit (100% Pass)

All files on disk match `data_clean/manifest_clean.csv` 1-to-1 (**5,642** images: `4,770` train, `872` test; **4,684** tumor masks: `3,932` train, `752` test; `0` masks for `no_tumor`).

| Check | Images (`N = 5,642`) | Masks (`N = 4,684`) | Status |
|---|---|---|---|
| Valid PNG signature / non-truncated / zero trailing bytes | 5,642 / 5,642 | 4,684 / 4,684 | PASS |
| IHDR `(width, height, bit_depth, color_type, comp, filt, interlace)` | 100% `(512, 512, 8, 0, 0, 0, 0)` | 100% `(512, 512, 8, 0)` | PASS |
| PIL mode & size | 100% `L`, `512×512` | 100% `L`, `512×512` | PASS |
| PNG chunk types present | 100% `('IDAT', 'IEND', 'IHDR')` only | 100% critical chunks only | PASS |
| Ancillary chunks / EXIF / `PIL.info` keys | **0** / **0** / 100% `()` | **0** ancillary chunks | PASS |
| Mask values strictly `⊆ {0, 255}` & non-empty | — | 4,684 / 4,684 (`0` non-binary, `0` empty) | PASS |
| Head-mask extraction fallbacks (`fg < 1%`, `bg < 64px`, `ero < 256px`) | `0` / `0` / `0` | — | PASS |

### 1.2 PNG File Size in Bytes per Class (Residual Entropy Shortcut)

Despite identical `512×512` 8-bit `L` PNG encoding (`compress_level=6`), PNG byte size strongly separates classes (**Kruskal-Wallis 4-class `p < 1e-300`**; **Mann-Whitney U tumor vs `no_tumor` `p = 1.30e-149`**):

| Class | Count | Mean (KB) | Std (KB) | P25 (KB) | Median (KB) | P75 (KB) | Native-512 Count & Median (KB) | Non-512 Count & Median (KB) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `glioma` | 1,400 | 80.5 | 9.3 | 73.9 | **80.2** | 86.3 | 1,400 (100.0%) — **80.2 KB** | 0 |
| `meningioma` | 1,532 | 84.1 | 9.4 | 78.7 | **84.2** | 90.8 | 1,387 (90.5%) — **84.5 KB** | 145 — 81.2 KB |
| `pituitary` | 1,752 | 99.8 | 7.5 | 95.1 | **101.3** | 105.3 | 1,709 (97.6%) — **101.2 KB** | 43 — 102.1 KB |
| `no_tumor` | 958 | 73.6 | 15.5 | 59.9 | **72.7** | 86.9 | 137 (14.3%) — **81.8 KB** | 821 (85.7%) — **67.1 KB** |
| **Overall** | **5,642** | **86.3** | **14.0** | **77.4** | **86.7** | **97.2** | 4,633 | 1,009 |

*(1 KB = 1,024 bytes. In test, `no_tumor` median drops further to **63.3 KB** because `114/120` = 95.0% of test `no_tumor` images are non-512 upsampled originals, vs `74.8 KB` median in train.)*

- **Why file size leaks twice:**
  1. **Upsampling smoothness in `no_tumor`:** 85.7% of cleaned `no_tumor` images were upsampled from smaller originals (`216×369`, `369×369`, `236×236`, etc.), yielding lower high-frequency entropy and a prominent left lobe at `50–65 KB` (see Figure `10_residual_fingerprints_and_dist.png`, Panel A). On native-512 images alone, `no_tumor` median (`81.8 KB`) matches `glioma` (`80.2 KB`) and `meningioma` (`84.5 KB`), and binary file-size HGB drops near chance (`0.550 CV / 0.413 test`).
  2. **High scan/background entropy in `pituitary`:** Even among native-512 images, `pituitary` PNGs are ~17–21 KB larger than every other class (`101.2 KB` vs `80.2–84.5 KB`), giving `pituitary` an OvR AUROC of **0.926 CV / 0.913 test** from byte count alone!

---

## 2. Shortcut Probes (`StratifiedGroupKFold(5)` by `label + group_id` → Held-Out `test`)

Every probe was evaluated with **both Logistic Regression** (`StandardScaler + LogisticRegression(class_weight="balanced")`) and **Histogram Gradient Boosting** (`HistGradientBoostingClassifier(max_iter=150, max_depth=5, class_weight="balanced")`; for the 1,024-pixel `32×32` thumbnail probes, HGB uses in-fold `StandardScaler + PCA(64)` to avoid overfitting on 1,024 correlated pixels while LogReg uses all 1,024 raw pixels). Zero `group_id` overlap across folds was asserted.

![Shortcut Probes Summary](figures/10_shortcut_probes.png)

### 2.1 Main Probes (a–f)

| Probe | Type | Features | Model | CV Bin bAcc (mean±sd) | CV Bin AUROC | Test Bin bAcc | Test Bin AUROC | CV 4c Macro-F1 | Test 4c Macro-F1 | Test 3c Tumor F1 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **a) Metadata (`orig_W, orig_H`)** | **FORBIDDEN leak** | 2 | LogReg | 0.899 (±0.006) | 0.893 | 0.963 | 0.962 | 0.327 | 0.357 | 0.213 |
| | | 2 | HGB | 0.904 (±0.003) | 0.911 | **0.969** | **0.975** | 0.374 | 0.401 | 0.232 |
| **b) PNG file size (bytes)** | **Pure shortcut** | 1 | LogReg | 0.650 (±0.011) | 0.752 | 0.752 | 0.866 | 0.476 | 0.488 | 0.562 |
| | | 1 | HGB | 0.675 (±0.013) | 0.750 | **0.765** | **0.854** | **0.544** | **0.533** | 0.541 |
| **c) Global intensity stats** | Mixed (anatomy + source) | 18 | LogReg | 0.936 (±0.015) | 0.971 | 0.967 | 0.985 | 0.764 | 0.732 | 0.695 |
| | | 18 | HGB | 0.960 (±0.011) | 0.994 | **0.987** | **0.999** | **0.862** | **0.852** | 0.824 |
| **d) Border / background ONLY** | **Pure shortcut (0 anatomy)** | 23 | LogReg | 0.933 (±0.008) | 0.956 | 0.963 | 0.982 | 0.761 | 0.725 | 0.683 |
| | | 23 | HGB | 0.945 (±0.007) | 0.990 | **0.982** | **0.998** | **0.854** | **0.858** | **0.826** |
| **e) `32×32` thumbnail** | Mixed (anatomy + framing/source) | 1,024 | LogReg | 0.944 (±0.009) | 0.985 | 0.980 | 0.994 | 0.830 | 0.823 | 0.795 |
| | | 1,024→64 | HGB | 0.954 (±0.009) | 0.993 | **0.982** | **0.999** | **0.892** | **0.888** | **0.873** |
| **f) Noise / compression fingerprint** | **Pure shortcut** | 22 | LogReg | 0.941 (±0.010) | 0.974 | 0.954 | 0.983 | 0.766 | 0.735 | 0.698 |
| | | 22 | HGB | 0.961 (±0.007) | 0.995 | **0.977** | **0.997** | **0.851** | **0.846** | **0.814** |

### 2.2 Diagnostic Ablations & Native-`512×512`-Only Subset

To isolate the exact mechanisms behind Probes `b–f` and test whether simple fixes (linear z-scoring, removing upsampled images, removing border padding strips) suffice:

| Diagnostic Probe | Model | CV Bin bAcc / AUROC | Test Bin bAcc / AUROC | CV / Test 4c Macro-F1 | Takeaway |
|---|---|---:|---:|---:|---|
| **`diag_c_zscore_shape_only`** (8 shape stats of z-scored non-zero pixels) | HGB | 0.919 / 0.977 | **0.954 / 0.986** | 0.761 / 0.744 | Linear z-scoring does **not** remove histogram-shape shortcut |
| **`diag_e_thumb_zscore`** (per-image z-scored `32×32` thumbnail) | HGB | 0.943 / 0.991 | **0.992 / 1.000** | 0.867 / 0.878 | Framing/silhouette & coarse anatomy remain after z-scoring |
| **`diag_d_bg_noise_value_no_strips`** (14 pure bg intensity/noise stats, no L/R/T/B strips) | HGB | 0.940 / 0.986 | **0.987 / 0.999** | 0.822 / 0.806 | Background shortcut is in the noise floor itself, not just padding strips |
| **`diag_f_interior_sharpness_fft_only`** (10 interior HP + Laplacian + FFT features) | HGB | 0.964 / 0.991 | **0.971 / 0.995** | 0.839 / 0.811 | Interior texture/spectral roll-off alone leaks both `no_tumor` & tumor class |
| **`diag_f_blockiness_only`** (6 JPEG 8×8 blockiness features only) | HGB | 0.810 / 0.865 | **0.779 / 0.802** | 0.424 / 0.420 | Prior JPEG quantization grid survives resize & PNG re-save |
| **`[native512]` `b_png_file_size`** (`tr: 1147/1201/1418/131`, `te: 253/186/291/6`) | HGB | 0.550 / 0.578 | 0.413 / 0.611 | 0.412 / 0.363 | `no_tumor` byte-size drop disappears on native-512; `pituitary` stays (`AUC 0.915 CV`) |
| **`[native512]` `d_border_background`** | HGB | 0.879 / 0.962 | **0.999 / 0.999** | 0.835 / 0.817 | Background shortcut persists **even on native-512 only** |
| **`[native512]` `f_noise_compression`** | LogReg | **0.972 / 0.995** | **0.994 / 1.000** | 0.799 / 0.713 | Spectral/noise shortcut persists **even on native-512 only** |
| **`[native512]` `f_noise_compression`** | HGB | 0.938 / 0.996 | **0.916 / 0.999** | 0.852 / 0.816 | Confirms scanner/source difference beyond upsampling |

*(Caution on `[native512]` test binary metrics: test contains only `6` native-512 `no_tumor` images, so CV metrics on `131` native-512 `no_tumor` train images are the more reliable estimate — and those are still `0.972 bAcc / 0.995 AUROC` on Probe `f` and `0.879 bAcc / 0.962 AUROC` on Probe `d`!)*

### 2.3 Root-Cause Feature Breakdown (What Drives the Shortcuts)

![Residual Source Fingerprints and Distribution](figures/10_residual_fingerprints_and_dist.png)

| Feature (median across all `N = 5,642`) | `glioma` | `meningioma` | `pituitary` | `no_tumor` | Mechanism |
|---|---:|---:|---:|---:|---|
| `file_size_bytes` (KB) | 80.2 | 84.2 | **101.3** | **72.7** | Upsampling smoothness (`no_tumor`) + scan noise (`pituitary`) |
| `frac_zero` (whole image `== 0`) | 0.159 | 0.126 | 0.148 | **0.348** | Digital-zero air + side padding in `no_tumor` |
| `g_p50` (global median intensity) | 31.0 | 34.0 | **43.0** | **12.0** | Large zero fraction + contrast curve difference |
| `head_area_frac` | 0.568 | 0.581 | **0.641** | **0.530** | Narrow `216×369` `no_tumor` crops vs wider skull-base `pituitary` slices |
| `bg_frac_zero` (outside dilated head) | 0.401 | 0.310 | 0.461 | **0.846** | **Primary Probe `d` driver:** `no_tumor` background is digital 0 |
| `bg_frac_1_5` (bg pixels in `1..5`) | **0.539** | **0.570** | 0.208 | **0.142** | Scanner Rician/JPEG noise floor in `glioma`/`meningioma` |
| `bg_mean` / `bg_std` | 1.81 / 1.71 | 2.75 / 2.10 | **2.75 / 3.01** | **0.28 / 0.78** | Distinct background noise floor per class/source |
| `bg_hp_std` (exterior HP noise) | 0.250 | 0.279 | **0.375** | **0.137** | High-freq noise in air (`pituitary` 2.7× `no_tumor`) |
| `tb_border_frac_zero` (top/bot 8px) | 0.520 | 0.519 | **0.965** | **0.952** | Top/bottom zero-padding geometry differs by class |
| `hp_frac_zero` (`img == med3`) | 0.754 | 0.748 | **0.657** | **0.807** | Smooth/zero regions vs high-noise `pituitary` |
| `in_hp_std` / `in_lap_norm` (interior) | 1.72 / 0.239 | 1.73 / 0.212 | **2.06 / 0.272** | 1.95 / 0.215 | Interior sharpness/noise differs across sources (native-512 `no_tumor` `in_lap_norm = 0.160`) |
| `fft_mid_frac` (`0.10–0.25 cyc/px`) | 2.04% | 1.43% | **2.71%** | **1.36%** | Mid-freq anatomical/texture energy |
| `fft_high_frac` (`0.25–0.38 cyc/px`) | 0.027% | 0.024% | 0.035% | **0.047%** | High-freq ringing/compression energy |
| `blockiness_maxp` (shifted 8×8 ratio) | 1.026 | 1.027 | 1.028 | **1.054** | Stronger prior JPEG 8×8 blocking in `no_tumor` (even native-512: **1.051**) |

### 2.4 Honest Interpretation: Pure Shortcuts vs Mixed Anatomy

- **Pure shortcuts (`a`, `b`, `d`, `f`):** None of these probes inspects brain pathology. Their near-ceiling scores (`d: 0.998`, `f: 0.997` test binary AUROC; `0.858` and `0.846` 4-class macro-F1) prove **severe residual source confounding** — not only between `no_tumor` (Br35H) and tumors, but **also among `glioma`, `meningioma`, and `pituitary`** (3-class tumor macro-F1 = `0.826` on background `d` and `0.814` on noise/compression `f`; `pituitary` OvR AUROC `> 0.98` in both).
- **Mixed probes (`c`, `e`):**
  - Probe `c` (global intensity) partly reflects real clinical differences (contrast-enhancing tumors raise upper percentiles; skull-base `pituitary` slices have larger `head_area_frac`), **but** is heavily inflated by non-anatomical background zeros (`frac_zero`) and scanner windowing/contrast curves (`diag_c_zscore_shape_only` still hits `0.986` test AUROC).
  - Probe `e` (`32×32` thumbnail) mixes **legitimate coarse anatomy** (pituitary tumors reside at the sella turcica, so `pituitary` axial slices consistently cut lower through the orbits/brainstem, visible in `10_mean_images_by_plane.png`; large enhancing tumors are visible at `32×32`) with **source framing/aspect-ratio shortcuts** (narrower coronal `no_tumor` heads and brighter central intensity).

---

## 3. Distribution After Cleaning (`N = 5,642`)

### 3.1 Split × Class × Plane Counts

| Split | Class | Axial | Coronal | Sagittal | Total | Share (%) | Δ Test − Train (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Train** | `glioma` | 394 | 430 | 323 | 1,147 | 24.05% | — |
| | `meningioma` | 422 | 426 | 480 | 1,328 | 27.84% | — |
| | `pituitary` | 426 | 510 | 521 | 1,457 | 30.55% | — |
| | `no_tumor` | **141** | 303 | 394 | 838 | 17.57% | — |
| | **Train Total** | **1,383 (28.99%)** | **1,669 (34.99%)** | **1,718 (36.02%)** | **4,770** | **100.00%** | — |
| **Test** | `glioma` | 85 | 80 | 88 | 253 | 29.01% | **+4.96 pp** |
| | `meningioma` | 72 | 65 | 67 | 204 | 23.39% | **−4.45 pp** |
| | `pituitary` | **122** | 87 | 86 | 295 | 33.83% | **+3.28 pp** |
| | `no_tumor` | **34** | 46 | 40 | 120 | 13.76% | **−3.81 pp** |
| | **Test Total** | **313 (35.89%)** | **278 (31.88%)** | **281 (32.22%)** | **872** | **100.00%** | `axial +6.90 pp` |
| **All** | **Total** | **1,696 (30.06%)** | **1,947 (34.51%)** | **1,999 (35.43%)** | **5,642** | **100.00%** | — |

### 3.2 Imbalance & Train-vs-Test Shift

- **Imbalance ratios (`max / min`):**
  - **4-class:** Train `1.74×` (`pituitary` 1,457 vs `no_tumor` 838; up from `1.37×` pre-cleaning); Test **`2.46×`** (`pituitary` 295 vs `no_tumor` 120; up from `2.19×`); Overall `1.83×`.
  - **3-class tumor:** Train `1.27×`, Test `1.45×`, Overall `1.25×`.
  - **12-cell (`class × plane`):** Train **`3.70×`** (`521` `pituitary×sagittal` vs **`141`** `no_tumor×axial`); Test **`3.59×`** (`122` `pituitary×axial` vs **`34`** `no_tumor×axial`).
- **Train-to-test shift (all highly significant):**
  - Class margin: `χ² = 21.55`, **`p = 8.08e-5`**, TVD = `0.0825`. (`meningioma` drops `−4.45 pp` after removing 99 leaked test copies; `no_tumor` is `−3.81 pp` lower in test.)
  - Plane margin: `χ² = 16.74`, **`p = 2.32e-4`**, TVD = `0.0690` (`axial` jumps from `28.99%` to `35.89%`).
  - Joint `class × plane` (12 cells): `χ² = 56.53`, **`p = 4.06e-8`**, TVD = `0.1097` (`pituitary×axial` jumps from `8.93%` to `13.99%`; `no_tumor×sagittal` drops from `8.26%` to `4.59%`).
- **Sequence verification coverage (`sequence_check`):** Train: `unchecked` 3,855, `T1` 821, `spot_T1` 77, `T1c` 17; Test: `unchecked` 734, `T1` 119, `spot_T1` 18, `T1c` 1.

### 3.3 Near-Duplicate / Patient-Proxy Groups (`group_id`)

- **Cross-split shared `group_id`s:** **0**.
- **Groups spanning multiple labels:** **0** (train), **0** (test).
- **Groups spanning multiple planes:** **10** in train (`0` in test) — **flag for leave-one-plane-out CV**: verify these 10 train groups before splitting by plane so near-identical slices cannot leak across plane folds.

| Split / Class | Images | Unique Groups | Singletons | Multi-Image Groups | Images in Multi-Groups (%) | Max Group Size | Groups / Img |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Train Total** | **4,770** | **4,321** | **4,017 (92.96%)** | **304** | **753 (15.79%)** | **7** | **0.9059** |
| — `glioma` | 1,147 | 1,051 | 1,000 | 51 | 147 (12.8%) | 6 | 0.9163 |
| — `meningioma` | 1,328 | 1,249 | 1,193 | 56 | 135 (10.2%) | 6 | 0.9405 |
| — `pituitary` | 1,457 | 1,208 | 1,034 | 174 | **423 (29.0%)** | 7 | 0.8291 |
| — `no_tumor` | 838 | 813 | 790 | 23 | 48 (5.7%) | 3 | 0.9702 |
| **Test Total** | **872** | **864** | **856 (99.07%)** | **8** | **16 (1.83%)** | **2** | **0.9908** |

- **Group size histograms:**
  - Train: `{1: 4017, 2: 205, 3: 69, 4: 20, 5: 5, 6: 4, 7: 1}`.
  - Test: `{1: 856, 2: 8}` (4 pairs in `no_tumor`, 2 in `glioma`, 1 in `meningioma`, 1 in `pituitary`).
- **Reminder:** `group_id` only merges near-identical slices (`pHash <= 8` & `thumb_corr >= 0.95` or pixel/MD5 equal), NOT distinct anatomical slices from the same patient; true patient count is unknown.

---

## 4. Visual Check: Random Grid & Mean Images

### 4.1 Four Random Images per Class (`10_sample_grid.png`)

![4 Random Cleaned Images per Class](figures/10_sample_grid.png)

- **Orientation & crop sanity:** All 16 sampled images are anatomically upright (EXIF rotations in `no_tumor` are fixed) and properly centered in `512×512`.
- **Visible residual differences:**
  - `no_tumor` images come from heterogeneous non-512 originals (`216×369`, `369×369`, `237×248`, `236×236`), showing noticeably softer upsampled texture (`train_03004_no_co_t1`), wide pitch-black sidebars, a faint inner bounding box (`train_02842_no_co_t1`), and sharper black corners compared to the faint gray corner noise visible in native-512 tumor images.
  - Non-512 tumor images (e.g., `train_01272_me_ax_t1`, orig `300×412`) also show markedly higher white-matter brightness/contrast than surrounding native-512 scans.

### 4.2 Mean Image per Class & Per Class × Plane (**MAJOR WARNING**)

![Mean Image per Class and Difference vs Pooled Tumor Mean](figures/10_mean_images.png)

![Mean Image per Class x Plane](figures/10_mean_images_by_plane.png)

| Class | Mean Intensity | Max Intensity | MAE vs Pooled Tumor | Correlation `r` vs Pooled Tumor | 8px Border Mean |
|---|---:|---:|---:|---:|---:|
| `glioma` (`n=1,400`) | 38.3 | 103.7 | 5.6 | **0.991** | 0.86 |
| `meningioma` (`n=1,532`) | 46.8 | 106.7 | 4.5 | **0.995** | 1.22 |
| `pituitary` (`n=1,752`) | 45.5 | 90.5 | 4.1 | **0.984** | 0.48 |
| **`no_tumor` (`n=958`)** | **42.5** | **112.2** | **12.3** | **0.881** | **0.18** |

**Within-plane `no_tumor` vs pooled tumor mean (rules out plane imbalance as the cause):**
- **Coronal:** `r = 0.744`, `MAE = 17.8`, mean `33.6` vs `42.0` (`−8.4`) — `no_tumor` coronal is a visibly tall, narrow silhouette with wide black sidebars (from the `216×369` Br35H subset) and a bright central core.
- **Axial:** `r = 0.817`, `MAE = 17.5`, mean `45.8` vs `43.6` (`+2.2`) — `no_tumor` axial is visibly brighter in the central parenchyma with a softer, narrower skull ring.
- **Sagittal:** `r = 0.924`, `MAE = 10.8`, mean `48.4` vs `45.8` (`+2.6`) — brighter central brain and darker inferior face/neck region.
- **Anatomical note on `pituitary`:** In `10_mean_images_by_plane.png`, `pituitary × axial` clearly shows the orbits/eyeballs and brainstem because pituitary adenomas occur at the skull base (sella turcica). That slice-level difference is genuine anatomy, whereas the `no_tumor` brightness/width/border divergence is a source/FOV artifact.

---

## 5. Concrete Fixes Required Before Final Training / Reporting

Because `data_clean/` is read-only for this gate, apply the following deterministic preprocessing + training-time mitigations in `src/` (and re-run Probes `b, c, d, f` on the transformed inputs as a regression check):

1. **Eliminate the Exterior Background Shortcut (Fixes Probe `d`: `0.998` test AUROC → target `~0.50`)**
   - Compute the filled head mask identically at train, validation, and test time (using the same Gaussian-blur threshold + hole-fill, dilated by `~4 px` or soft-feathered so skull edges are never clipped).
   - **Hard-zero all pixels strictly outside the head mask** at **both train and inference** (or during training, randomly fill exterior background with matched synthetic noise `N(0, σ)` / uniform `0–6` so the network cannot rely on exterior air at all).
   - Never feed `orig_width`, `orig_height`, or file size into any model or dataloader branch.

2. **Destroy High-Frequency, Resampling & JPEG Compression Fingerprints (Fixes Probes `f`: `0.997` AUROC & `b`: `0.854` AUROC)**
   - **Option A (recommended — deterministic common-floor + strong augmentation):**
     - Apply a matched mild low-pass / anti-aliasing floor if acceptable for small-tumor segmentation (verify Dice on small tumors first!), **or** keep full `512×512` resolution at eval and apply **aggressive domain-randomization augmentations on every training image**:
       - Random downscale-then-upscale (`scale ∈ [0.45, 1.0]` with random `bilinear` / `bicubic` / `area` interpolation) so tumor scans regularly look like upsampled `216×369`/`369×369` scans;
       - Random JPEG re-compression (`quality ∈ [45, 95]`) **after** random sub-block translation (`±1..7 px`) to destroy fixed 8×8 block phase alignment (`blockiness_mean_p7` / `blockiness_maxp`);
       - Random Gaussian blur (`σ ∈ [0.3, 1.8]`) and random additive Gaussian/Rician noise (`σ ∈ [0.01, 0.05]` of intensity range) inside the head mask to equalize `in_hp_std`, `in_lap_norm`, and `fft_high_frac` across all 4 classes (including `pituitary`).

3. **Non-Linear Intensity Harmonization Beyond Linear Z-Scoring (Fixes Probe `c`: `0.999` AUROC & `diag_c_zscore_shape_only`: `0.986` AUROC)**
   - Compute intensity normalization **strictly over foreground (inside head mask) pixels** (clip `[p1, p99.5]`, then z-score — **never** include background zeros in mean/std, which currently couples `frac_zero` directly into normalized brain intensity!).
   - Because z-scored distribution *shape* still leaks (`0.986` AUROC), either apply **histogram / quantile matching** (Nyul piecewise-linear landmark normalization or empirical CDF matching of foreground pixels to a shared training-set reference CDF) **and/or** strong non-linear training intensity augmentations: random gamma (`γ ∈ [0.6, 1.6]`), random brightness/contrast, random smooth multiplicative MRI bias field, and random monotone tone-curve jitter.

4. **Framing & Aspect-Ratio Invariance (Fixes Mean-Image Silhouette Warning)**
   - Add **anisotropic scaling / aspect-ratio jitter** (`scale_x, scale_y ∈ [0.85, 1.15]` independently), random zoom (`0.85–1.15`), random translation (`±8%`), and random rotation (`±15°`) so the narrow horizontal profile of coronal `no_tumor` scans (`216×369` origin) cannot act as a geometric shortcut. Apply identical transforms to segmentation masks (nearest interpolation).

5. **Evaluation & Verification Safeguards**
   - **Imbalance & shift:** Use class-weighted or `(class, plane)`-balanced loss/sampling (`no_tumor × axial` has only `141` train / `34` test examples); always report **per-class F1**, **per-plane metrics**, and **3-class tumor-only Macro-F1** alongside 4-class Macro-F1 and binary tumor-vs-no_tumor sensitivity at 95% specificity.
   - **Audit the 10 multi-plane train `group_id`s** before running leave-one-plane-out CV.
   - **Mandatory post-mitigation verification:**
     1. Re-run Probes `c, d, f` on the preprocessed/augmented training tensors and confirm Probe `d` drops to chance (`~0.50` bAcc) and Probe `f` drops sharply.
     2. Run a **brain-masked / background-only inference sanity check** on the trained classifier: when brain pixels are masked out, a shortcut-free model must drop to chance (`~0.50` binary bAcc / `~0.25` 4-class accuracy).
     3. Inspect Grad-CAM / attribution overlays on `no_tumor` vs tumor predictions to confirm decisions focus on intracranial anatomy rather than borders, corners, or noise texture.
