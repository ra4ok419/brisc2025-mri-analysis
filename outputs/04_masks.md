# BRISC 2025 Segmentation Task — Mask Analysis (`04_masks.md`)

**Source:** `archive.zip` (`brisc2025/segmentation_task/{train,test}/{images,masks}/`), inspected in-memory via Python `zipfile` (`src/eda/analyze_masks.py`).  
**Machine-readable summary:** [04_masks.json](04_masks.json)

## 1. Inventory & Image–Mask Alignment

| Metric | Value |
|---|---|
| Total masks | **4,793** (`train`: 3,933; `test`: 860) |
| Total images | **4,793** (`train`: 3,933; `test`: 860) |
| Masks missing corresponding image | **0** |
| Images missing corresponding mask | **0** |
| Mask image mode | `L` (8-bit grayscale): **4,793 / 4,793** |
| Mask resolution == Image resolution | **4,793 / 4,793** (0 mismatches) |
| Empty (all-zero) masks | **0** |
| Full-foreground (all-255) masks | **0** |

### Resolution Distribution
- `512x512`: **4,504 / 4,793** (93.97%)
- Other resolutions: **289 / 4,793** (6.03%), ranging from `174x230` up to `1365x1365` (full breakdown in `04_masks.json`).

---

## 2. Pixel Value Integrity (Binary vs. Non-Binary)

| Check | Count | % of Masks |
|---|---:|---:|
| Strictly `{0, 255}` | **0** | 0.00% |
| Strictly `{0, 1}` | **0** | 0.00% |
| Contains intermediate values (`not in {0, 255}` and `not in {0, 1}`) | **4,793** | **100.00%** |

- **Global unique pixel values observed across all 4,793 masks (21 values total):**
  `0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255`
- **No values in `11..245` appear anywhere in the dataset.**
- **Interpretation:** Masks are near-binary with small boundary/compression ringing values (`1..10` near background and `246..254` near foreground). Downstream training/evaluation pipelines **must binarize masks** (e.g., `mask >= 128`) rather than using `mask > 0`, because `1..10` edge specks substantially inflate connected-component counts and slightly inflate tumor area.

---

## 3. Tumor Area Fraction (`foreground pixels / total pixels`)

Because masks contain `1..10` edge/ringing values, we report statistics for both `> 0` (any non-zero pixel) and `>= 128` (binarized at midpoint).

### 3.1 Overall & By Split (`> 0` vs. `>= 128`)

| Group | Threshold | Count | Min | p05 | p25 | Median | Mean | p75 | p95 | Max | Std |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | `> 0` | 4,793 | 0.00041 | 0.00374 | 0.00840 | **0.01429** | **0.01885** | 0.02364 | 0.04982 | 0.19609 | 0.01594 |
| **Overall** | `>= 128` | 4,793 | 0.00009 | 0.00291 | 0.00710 | **0.01255** | **0.01694** | 0.02144 | 0.04621 | 0.17347 | 0.01497 |
| **train** | `> 0` | 3,933 | 0.00041 | 0.00376 | 0.00859 | 0.01438 | 0.01835 | 0.02321 | 0.04762 | 0.19609 | 0.01477 |
| **train** | `>= 128` | 3,933 | 0.00009 | 0.00294 | 0.00727 | 0.01258 | 0.01647 | 0.02104 | 0.04385 | 0.17347 | 0.01388 |
| **test** | `> 0` | 860 | 0.00127 | 0.00364 | 0.00780 | 0.01416 | 0.02115 | 0.02751 | 0.06073 | 0.16700 | 0.02033 |
| **test** | `>= 128` | 860 | 0.00082 | 0.00287 | 0.00667 | 0.01240 | 0.01905 | 0.02453 | 0.05629 | 0.15450 | 0.01905 |

### 3.2 By Class (parsed from filename: `gl` = glioma, `me` = meningioma, `pi` = pituitary)

| Class | Threshold | Count | Min | p05 | p25 | Median | Mean | p75 | p95 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **glioma** | `> 0` | 1,401 | 0.00082 | 0.00374 | 0.00949 | 0.01709 | 0.02056 | 0.02680 | 0.05102 | 0.10672 |
| **glioma** | `>= 128` | 1,401 | 0.00053 | 0.00290 | 0.00816 | 0.01521 | 0.01867 | 0.02456 | 0.04811 | 0.09770 |
| **meningioma** | `> 0` | 1,635 | 0.00041 | 0.00505 | 0.01157 | 0.01936 | 0.02478 | 0.03253 | 0.05918 | 0.19609 |
| **meningioma** | `>= 128` | 1,635 | 0.00009 | 0.00395 | 0.00995 | 0.01736 | 0.02245 | 0.02976 | 0.05461 | 0.17347 |
| **pituitary** | `> 0` | 1,757 | 0.00094 | 0.00329 | 0.00654 | 0.01014 | 0.01197 | 0.01540 | 0.02538 | 0.06904 |
| **pituitary** | `>= 128` | 1,757 | 0.00058 | 0.00255 | 0.00544 | 0.00864 | 0.01042 | 0.01354 | 0.02284 | 0.06487 |

*(Note: `no_tumor` has 0 masks in `segmentation_task`, which only contains the 3 tumor classes.)*

### 3.3 By Anatomical Plane (parsed from filename: `ax` = axial, `co` = coronal, `sa` = sagittal)

| Plane | Threshold | Count | Min | p05 | p25 | Median | Mean | p75 | p95 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **axial** | `> 0` | 1,589 | 0.00094 | 0.00374 | 0.00798 | 0.01382 | 0.02042 | 0.02580 | 0.05795 | 0.19609 |
| **axial** | `>= 128` | 1,589 | 0.00058 | 0.00296 | 0.00685 | 0.01200 | 0.01838 | 0.02325 | 0.05290 | 0.17347 |
| **coronal** | `> 0` | 1,623 | 0.00082 | 0.00461 | 0.00971 | 0.01560 | 0.01894 | 0.02373 | 0.04693 | 0.10774 |
| **coronal** | `>= 128` | 1,623 | 0.00053 | 0.00366 | 0.00822 | 0.01369 | 0.01697 | 0.02142 | 0.04373 | 0.10004 |
| **sagittal** | `> 0` | 1,581 | 0.00041 | 0.00331 | 0.00735 | 0.01315 | 0.01718 | 0.02175 | 0.04696 | 0.10672 |
| **sagittal** | `>= 128` | 1,581 | 0.00009 | 0.00261 | 0.00623 | 0.01155 | 0.01545 | 0.01973 | 0.04327 | 0.09770 |

---

## 4. Connected Components per Mask

| Metric | 8-connected (`> 0`) | 4-connected (`> 0`) | 8-connected (`>= 128`) |
|---|---:|---:|---:|
| Min | 3 | 27 | **1** |
| p05 | 11 | 87 | 1 |
| p25 | 18 | 140 | 1 |
| Median | 25 | 190 | **1** |
| Mean | 26.73 | 201.88 | **1.06** |
| p75 | 33 | 250 | 1 |
| p95 | 49 | 358 | 1 |
| Max | 138 | 1,133 | **5** |

Under `>= 128` binarization (8-connected):
- **1 component:** 4,555 masks (95.03%)
- **2 components:** 205 masks (4.28%)
- **3 components:** 29 masks (0.61%)
- **4 components:** 3 masks (0.06%)
- **5 components:** 1 mask (0.02%)

Under `> 0`, every mask has at least 3 components (up to 138 for 8-conn, 1,133 for 4-conn) solely due to isolated `1..10` boundary pixels.

---

## 5. Visualizations

- **Area fraction histogram (overall & by class):** [04_area_fraction_hist.png](figures/04_area_fraction_hist.png)
- **Sample image + mask overlays (6 examples across classes & planes):** [04_overlays_grid.png](figures/04_overlays_grid.png)
