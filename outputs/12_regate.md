# Step 12: Post-Mitigation Re-Gate (`data_preproc/` & `src/data.py` Training View)

- **Script:** `src/eda/12_regate.py` (reuses `src/eda/10_eda_clean.py` folds, models, and probe functions; imports `augment` and `preprocess_array` from `src/data.py` via `.venv\Scripts\python`; read-only w.r.t. `src/`, `data_clean/`, `data_preproc/`, and prior reports; seed `42`)
- **Machine-readable output:** `outputs/12_regate.json`
- **Generated figures:**
  - `outputs/12_regate_probes_before_after.png`
  - `outputs/12_head_mask_outliers.png`
  - `outputs/12_mean_images_after.png`
  - `outputs/12_pipeline_triptych.png`

---

## Decision Rule & Verdict: **GO**

> **Decision rule:** **GO** if Probe `d` (outside-head background only) test AUROC **`<= 0.65`** on `data_preproc` **AND** Probe `f` (noise/compression fingerprint) on the `src/data.py` training view is **clearly below the `0.997` before**; otherwise **NO-GO**. Probes `c` (global intensity) and `e` (`32×32` thumbnail) mix real anatomy and are reported without gating.

| Gate Criterion | Before (`data_clean`, Step 10) | After (`data_preproc` / `train_view`) | Threshold / Target | Result |
|---|---:|---:|---|---|
| **1. Probe `d` on `data_preproc` (test AUROC)** | `0.998` HGB / `0.982` LogReg | **`0.508` HGB / `0.512` LogReg** *(pure bg no-strips: **`0.500` / `0.500`**)* | `<= 0.65` | **PASS** (`−0.490` AUROC; random chance) |
| **2. Probe `f` on `train_view` (test AUROC)** | `0.997` HGB / `0.983` LogReg *(CV `0.995` / `0.974`; 4c-F1 `0.846`)* | **`0.839` HGB / `0.861` LogReg** *(CV **`0.737` / `0.764`**; 4c-F1 **`0.458`**; interior-only HGB **`0.744` test / `0.679` CV**; JPEG blockiness **`0.579` test / `0.546` CV**)* | Clearly below `0.997` | **PASS** (`−0.158` HGB test / `−0.258` HGB CV; `−0.388` 4c-F1) |

**Verdict: GO — cleared to proceed with model training on `src/data.py`.**

- **Background shortcut (`d`) is completely eliminated** on `data_preproc` (`0.998 → 0.508` HGB test AUROC; `0.858 → 0.137` 4-class macro-F1; strictly `0.500` on interior-free background).
- **Compression & noise shortcut (`f`) is substantially broken on the training view:** JPEG 8×8 blockiness collapses to near chance (`0.802 → 0.579` HGB test AUROC, `0.865 → 0.546` CV); interior sharpness/FFT drops by `−0.251` on test (`0.995 → 0.744`) and `−0.312` on CV (`0.991 → 0.679`); and the remaining `+0.095` gap in full 22-feature `f` (`0.744 → 0.839`) comes primarily from whole-image `hp_frac_zero` proxying `1 - head_area_frac` (because exterior background is now exact 0 and coronal `no_tumor` scans are narrower).
- **Two monitoring items (do not block GO, but watch during training):**
  1. **Unaugmented test transfer (`trainview_to_preproc_f`):** When Probe `f` is trained on augmented `train_view` and evaluated on unaugmented `data_preproc` test, HGB test AUROC rises to **`0.923`** (LogReg `0.910`), because ~7.5% of training views receive none of the 4 texture degradations (`downscale`, `blur`, `noise`, `jpeg` each run at `p = 0.4–0.5`). Still keep the `mask_brain=True` inference sanity check and Grad-CAM checks in `src/evaluate.py`; if a trained classifier still shows shortcut reliance, applying at least one mild texture augmentation with `p = 0.8–0.9` will close that gap.
  2. **Low head-fraction tail in `no_tumor` (`< 0.40`):** Near-full-frame outliers (`>= 0.85`: 0.32%, `>= 0.95`: **0%**) are **not** a `no_tumor` shortcut, but the **low** tail (`< 0.40`) is **94.5% `no_tumor`** (`154 / 163` images, from narrow `216×369` coronal crops), explaining why `preproc_head_frac` alone reaches `0.878` test AUROC (`0.748` CV).

---

## 1. Before vs After Shortcut Probes (Same 5 Folds & Models as Step 10)

All probes use the exact same `StratifiedGroupKFold(5)` splits by `(label, group_id)` on the 4,770 train images and evaluate on the 872 test images (manifest row order verified 100% identical to `data_clean/manifest_clean.csv`). For `train_view`, each train and test image receives **one** deterministic random draw (`seed = 42 + idx`) of `src/data.py:augment()` followed by `preprocess_array(..., ref)` using the cached train-only reference CDF (`refcdf_83b7174c428c.npy`).

![Before vs After Shortcut Probes](figures/12_regate_probes_before_after.png)

### 1.1 Main Probes (`b`, `c`, `d`, `e`, `f`) — Before (`data_clean`) vs After (`data_preproc` & `train_view`)

| Probe | Dataset / View | Model | CV Bin bAcc | CV Bin AUROC | Test Bin bAcc | Test Bin AUROC | CV 4c-F1 | Test 4c-F1 | Δ Test AUROC vs `data_clean` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **b) PNG file size** *(uint8 proxy)* | `data_clean` (before) | HGB | 0.675 | 0.750 | 0.765 | 0.854 | 0.544 | 0.533 | — |
| | `data_preproc` | LogReg | 0.638 | 0.728 | 0.710 | 0.820 | 0.477 | 0.487 | −0.046 |
| | `data_preproc` | HGB | 0.678 | 0.749 | 0.781 | 0.835 | 0.503 | 0.564 | −0.019 |
| **c) Global intensity** *[mixed]* | `data_clean` (before) | HGB | 0.960 | 0.994 | 0.987 | 0.999 | 0.862 | 0.852 | — |
| | `data_preproc` | LogReg | 0.737 | 0.810 | 0.833 | 0.898 | 0.537 | 0.548 | −0.087 |
| | `data_preproc` | HGB | 0.785 | 0.862 | 0.879 | 0.960 | 0.582 | 0.593 | −0.039 *(4c-F1 −0.259)* |
| **d) Border / BG (23f)** **[GATE]** | `data_clean` (before) | HGB | 0.945 | 0.990 | 0.982 | **0.998** | 0.854 | 0.858 | — |
| | `data_preproc` | LogReg | 0.512 | 0.514 | 0.504 | **0.512** | 0.135 | 0.146 | **−0.470** |
| | `data_preproc` | HGB | 0.513 | 0.515 | 0.499 | **0.508** | 0.138 | 0.137 | **−0.490** |
| | `train_view` | LogReg | 0.556 | 0.577 | 0.598 | 0.648 | 0.292 | 0.280 | −0.334 |
| | `train_view` | HGB | 0.593 | 0.634 | 0.645 | 0.704 | 0.287 | 0.261 | −0.294 |
| | `train_view → preproc` | HGB | 0.593 | 0.634 | 0.509 | **0.509** | 0.287 | 0.070 | **−0.489** |
| **d') BG only, no strips (14f)** | `data_clean` (before) | HGB | 0.940 | 0.986 | 0.987 | 0.999 | 0.822 | 0.806 | — |
| | `data_preproc` | LogReg / HGB | 0.500 | 0.500 | 0.500 | **0.500** | 0.097 / 0.218 | 0.112 / 0.060 | **−0.499** |
| | `train_view` | LogReg / HGB | 0.501 / 0.500 | 0.500 | 0.500 | **0.500** | 0.192 / 0.218 | 0.095 / 0.060 | **−0.499** |
| **e) `32×32` thumbnail** *[mixed]* | `data_clean` (before) | HGB | 0.954 | 0.993 | 0.982 | 0.999 | 0.892 | 0.888 | — |
| | `data_preproc` | LogReg | 0.921 | 0.975 | 0.975 | 0.997 | 0.756 | 0.774 | +0.003 |
| | `data_preproc` | HGB | 0.936 | 0.990 | 0.988 | 1.000 | 0.866 | 0.887 | +0.001 |
| **f) Noise / compression (22f)** **[GATE]** | `data_clean` (before) | HGB | 0.961 | 0.995 | 0.977 | **0.997** | 0.851 | 0.846 | — |
| | `data_preproc` (no aug) | LogReg | 0.911 | 0.961 | 0.944 | 0.976 | 0.721 | 0.675 | −0.007 |
| | `data_preproc` (no aug) | HGB | 0.936 | 0.984 | 0.949 | 0.989 | 0.826 | 0.810 | −0.008 |
| | **`train_view` (uint8)** | **LogReg** | **0.695** | **0.764** | **0.789** | **0.861** | **0.451** | **0.464** | **−0.122** |
| | **`train_view` (uint8)** | **HGB** | **0.670** | **0.737** | **0.775** | **0.839** | **0.448** | **0.458** | **−0.158** *(CV −0.258)* |
| | `train_view` (raw float32) | LogReg / HGB | 0.713 / 0.688 | 0.786 / 0.770 | 0.801 / 0.775 | 0.873 / 0.868 | 0.469 / 0.460 | 0.481 / 0.496 | −0.129 (HGB) |
| | `train_view → preproc` | LogReg / HGB | 0.695 / 0.670 | 0.764 / 0.737 | 0.816 / 0.815 | 0.910 / 0.923 | 0.451 / 0.448 | 0.500 / 0.531 | −0.074 (HGB) |

### 1.2 Diagnostic Decomposition of Probe `f` & Why `train_view` Drops So Sharply

| Sub-Probe | View | Model | CV Bin AUROC | Test Bin AUROC | Test 4c-F1 | Interpretation |
|---|---|---|---:|---:|---:|---|
| **`f_blockiness` (6 JPEG features)** | `data_clean` (before) | HGB | 0.865 | 0.802 | 0.420 | Prior JPEG 8×8 grid leaked source |
| | `data_preproc` | HGB | 0.730 | 0.741 | 0.399 | Deterministic CDF matching alone leaves JPEG grid |
| | **`train_view`** | **HGB** | **0.546** | **0.579** | **0.268** | **Near chance** — `_jpeg()` random `±1..7px` phase shift erased the 8×8 grid |
| **`f_interior_fft` (10 interior HP/Lap/FFT)** | `data_clean` (before) | HGB | 0.991 | 0.995 | 0.811 | Strong scanner/upsampling texture fingerprint |
| | `data_preproc` | HGB | 0.979 | 0.987 | 0.780 | Deterministic preprocessing preserves interior sharpness |
| | **`train_view`** | **HGB** | **0.679** | **0.744** | **0.428** | **Major drop (`−0.312` CV / `−0.251` test)** from blur + downscale + noise |
| **`diag_head_frac_only` (1 scalar)** | `data_preproc` | HGB | 0.748 | 0.878 | 0.501 | Single head-area scalar (`arr > 0`) accounts for the extra `+0.095` in full `f` |

**Key diagnostic takeaways:**
- **Probe `b` (PNG file size on `data_preproc`):** Remains `0.835` HGB test AUROC (`0.749` CV), because PNG compression of rescaled `uint8` images reflects both foreground area (`no_tumor` median `71.2 KB` vs `pituitary` `96.2 KB`, smaller head → more exact-zero pixels → smaller PNG) and unaugmented interior sharpness (`data_preproc` is deterministic, before noise/blur augmentation). PNG file size is never seen by the model and is only a rough proxy on rescaled `uint8` dumps.
- **Probe `c` (Global intensity, mixed):** Dropped substantially after foreground CDF matching — CV AUROC fell from `0.994 → 0.862`, 4-class macro-F1 fell from `0.852 → 0.593`. Because every image now has an identical matched foreground CDF inside `head_mask`, the remaining signal in Probe `c` is driven almost entirely by **`frac_zero = 1 - preproc_head_frac`** (head silhouette area, which shifts global quantiles like `g_p25`/`g_p50` across the whole `512×512` frame!).
- **Probe `d` on `train_view` (`0.704` HGB) vs `train_view → preproc` (`0.509`):** Pure exterior background (`d'` no strips) is **exactly `0.500`** on both `data_preproc` and `train_view`. The small rise in full 23-feature `d` on `train_view` (`0.508 → 0.704`) is **not** background noise — it happens only because random affine zoom/translation (`up to 1.15×1.15 = 1.32×`, `±8%` shift) occasionally pushes larger `pituitary` heads into the fixed 8px frame border strips (`lr_border_mean = 9.99` in `pituitary` vs `4.47` in `no_tumor`), and when tested on `data_preproc`, `trainview_to_preproc_d` collapses right back to **`0.509`**.
- **Probe `f` float32 vs uint8 verification:** Running Probe `f` directly on the unquantized `float32` tensor output of `preprocess_array()` yields nearly identical results (`0.868` HGB / `0.873` LogReg vs `0.839` / `0.861` uint8), confirming the uint8 dump did not hide or distort any high-frequency signal.
- **Probe `e` (`32×32` thumbnail, mixed):** Stays at `0.990` CV / `1.000` test AUROC (4c-F1 `0.887`), reflecting both genuine coarse anatomy (sella/orbits in `pituitary`, large enhancing lesions) and the residual `no_tumor` coronal aspect-ratio silhouette visible in `12_mean_images_after.png`.

---

## 2. Masked-Head Fraction Outliers by Class (`data_preproc/`)

In `data_preproc/`, `src/dump_preprocessed.py` maps outside-head pixels to exact `0` and inside-head pixels to `1..255`, so `preproc_head_frac = (arr > 0).mean()` recovers `src.data.head_mask()` exactly (all 5,642 PNGs verified uniform `512×512` `L`, zero ancillary chunks, `max_strict_bg_mean = 0.0`, `0` background fallbacks).

![Head-Mask Fraction Distribution and Outliers](figures/12_head_mask_outliers.png)

| Class | Count | Mean ± Std | Median | P95 | Max | `>= 0.80` (n, %) | `>= 0.85` (n, %) | `>= 0.90` (n, %) | `>= 0.95` | **`< 0.40` (n, %)** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `glioma` | 1,400 | 0.601 ± 0.054 | 0.599 | 0.691 | 0.792 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 | 2 (0.14%) |
| `meningioma` | 1,532 | 0.612 ± 0.068 | 0.614 | 0.721 | 0.907 | 17 (1.11%) | 6 (0.39%) | 2 (0.13%) | 0 | 7 (0.46%) |
| `pituitary` | 1,752 | 0.689 ± 0.061 | 0.689 | 0.786 | 0.912 | **56 (3.20%)** | 6 (0.34%) | 2 (0.11%) | 0 | 0 (0.00%) |
| `no_tumor` | 958 | 0.546 ± 0.134 | 0.561 | 0.732 | 0.892 | 15 (1.57%) | 6 (0.63%) | 0 (0.00%) | 0 | **154 (16.08%)** |
| **Total** | **5,642** | **0.622 ± 0.093** | **0.627** | **0.760** | **0.912** | **88 (1.56%)** | **18 (0.32%)** | **4 (0.07%)** | **0** | **163 (2.89%)** |

**What visual inspection of the outliers reveals:**
1. **High tail (near-full-frame masks — the `~1.6%` tail Sonnet flagged):**
   - Because Step 9 added a `4%` zero-padded margin around the head bounding box, even when `head_mask()` floods an entire inner rectangular border (visible in the bottom row of `12_head_mask_outliers.png`: `train_03988_pi_co_t1`, `test_00277_me_ax_t1`, `train_01390_me_ax_t1`, `train_03987_pi_co_t1`), the mask area caps at `~0.85–0.91` (so **`>= 0.95` is 0 images**, `>= 0.90` is only `4` images [0.07%, `χ² p = 0.406`], and `>= 0.85` is `18` images [0.32%, `χ² p = 0.055`, split evenly 6/6/6 across meningioma/pituitary/no_tumor]).
   - At `>= 0.80` (`88` images = `1.56%`, `χ² p = 7.70e-12`), the tail is enriched in **`pituitary` (`56 / 88 = 63.6%`, `3.20%` of class)** and non-512 rectangular-bordered scans (`0` glioma, `17` meningioma, `15` no_tumor) — **not** concentrated in `no_tumor`, and affecting `< 2%` of the dataset.
   - On `train_view` (after random affine zoom up to `1.32×`), `>= 0.95` occurs in `26` images (`0.46%`: `18` pituitary, `5` meningioma, `3` glioma, `0` no_tumor).
2. **Low tail (`< 0.40`) — the real class-asymmetric head-fraction outlier:**
   - **`154 / 163 (94.5%)`** of `< 0.40` images are **`no_tumor`** (`16.08%` of all `no_tumor`, bottom examples `0.250–0.282`, all `216×369` / `187×369` narrow coronal Br35H scans).
   - This is not a mask failure — the head masks tightly hug the narrow coronal heads — but it means head-area fraction itself (`diag_head_frac_only`: `0.748` CV / `0.878` test AUROC) carries a framing bias from the `216×369` source. `src/data.py`'s anisotropic scaling (`0.85–1.15` per axis) + zoom (`0.85–1.15`) helps regularize this during training.

---

## 3. Visual Verification: Mean Images & Pipeline Progression

![Post-Mitigation Mean Images](figures/12_mean_images_after.png)

![Pipeline Triptych](figures/12_pipeline_triptych.png)

| Class | `data_clean` Mean Corr `r` (Step 10) | `data_preproc` Mean Corr `r` | `train_view` Mean Corr `r` |
|---|---:|---:|---:|
| `glioma` | 0.991 | 0.992 | 0.997 |
| `meningioma` | 0.995 | 0.997 | 0.999 |
| `pituitary` | 0.984 | 0.986 | 0.994 |
| **`no_tumor`** | **0.881** | **0.916** *(axial `0.873`, coronal `0.780`, sagittal `0.958`)* | **0.953** |

- Foreground z-scoring + CDF matching eliminates the bright central intensity offset in `no_tumor` (`no_tumor` mean corr vs pooled tumor rises from `0.881 → 0.916`, and with training affine/anisotropic jitter rises further to **`0.953`**).
- The remaining blue lateral ring in `no_tumor - tumor_mean` on deterministic `data_preproc` (`coronal r = 0.780`) is purely the narrower horizontal silhouette of the `216×369` coronal `no_tumor` subset, which is visibly smoothed out in the `train_view` mean image (`r = 0.953`).
- The pipeline triptych (`12_pipeline_triptych.png`) confirms clean skull preservation, exact black exterior background, matched foreground contrast across all four classes, and realistic training augmentations without distorting tumors.

---

## 4. Recommendations Going Into Training (Post-GO)

1. **Proceed with training (`GO`)** using the current `src/data.py` pipeline (`data_clean` + `augment()` + deterministic `preprocess_array()` with train-only reference CDF).
2. **Keep mandatory shortcut verification in evaluation:** Run `MRIDataset(..., mask_brain=True)` on every trained classifier (must drop to chance `~0.50` binary AUROC / `~0.25` 4-class accuracy), report **3-class tumor Macro-F1** and **per-plane metrics** alongside 4-class Macro-F1, and inspect Grad-CAM on `no_tumor` vs tumor predictions.
3. **Optional hardening (only if training-time checks show residual texture transfer):** Because `trainview_to_preproc_f` scored `0.923` HGB test AUROC when clean test images are scored against a probe trained on `p = 0.4–0.5` texture augmentations, raising texture-augmentation coverage (e.g., guaranteeing at least one of downscale/blur/noise/JPEG per training image, or adding mild `sigma=0.5` anti-aliasing) is an easy follow-up lever if needed — not a blocker for starting baseline + MTL runs now.
