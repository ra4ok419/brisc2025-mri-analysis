# BRISC 2025 — External Context & Provenance (`05_external_context.md`)

**Primary Sources:**
- Kaggle Dataset: [BRISC 2025 (`briscdataset/brisc2025`)](https://www.kaggle.com/datasets/briscdataset/brisc2025)
- Paper: Fateh, A., Rezvani, Y., Moayedi, S., Rezvani, S., Fateh, F., Fateh, M., & Abolghasemi, V. (2025). *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*. arXiv:2506.14318 — [https://arxiv.org/abs/2506.14318](https://arxiv.org/abs/2506.14318)

---

## 1. Data Sources & Composition
- **Modality & Views:** 6,000 contrast-enhanced T1-weighted (T1-CE) 2D brain MRI slices spanning **axial**, **coronal**, and **sagittal** imaging planes.
- **Classes:** 4 classes — **glioma**, **meningioma**, **pituitary**, and **no_tumor** (normal/healthy controls).
- **Upstream Sources:** Compiled and re-processed from multiple public brain MRI collections:
  1. **Figshare** brain tumor MRI dataset (glioma, meningioma, pituitary scans)
  2. **SARTAJ** Brain Tumor Classification MRI dataset
  3. **Br35H** dataset (used for `no_tumor` / normal brain MRI samples)
- **Task Structure:**
  - `classification_task`: 6,000 images (5,000 train / 1,000 test) across all 4 classes.
  - `segmentation_task`: 4,793 image–mask pairs (3,933 train / 860 test) across the 3 tumor classes (`glioma`, `meningioma`, `pituitary`; `no_tumor` has no masks).

---

## 2. Patient IDs
- **Do patient IDs exist?** **No.** The dataset provides 2D MRI slices without patient identifiers or subject-level metadata (filenames follow `brisc2025_<split>_<index>_<class>_<plane>_t1.{jpg,png}`).

---

## 3. Train / Test Split Methodology
- **Split Level:** **Slice-level** stratified split (5,000 train / 1,000 test for classification; 3,933 train / 860 test for segmentation), balanced across tumor classes and imaging planes.
- **Implications / Leakage Risk:** Because patient IDs are not preserved, a true **patient-level split is not supported**. Multiple 2D slices from the same patient may appear in both `train` and `test`, which can inflate benchmark metrics due to subject-level correlation.

---

## 4. Annotation Protocol
- According to the BRISC paper ([arXiv:2506.14318](https://arxiv.org/abs/2506.14318)) and the [Kaggle dataset description](https://www.kaggle.com/datasets/briscdataset/brisc2025), classification labels and pixel-level high-resolution segmentation masks were **curated, reviewed, corrected, and annotated by certified radiologists and physicians**.
- *(Note: Specific inter-annotator agreement statistics or exact annotation software tool names were not determined from the accessible summaries.)*

---

## 5. License
- **License:** **CC BY 4.0** (Creative Commons Attribution 4.0 International), as listed on the dataset repositories ([Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025) / Mendeley Data).

---

## 6. Cited URLs
1. [https://www.kaggle.com/datasets/briscdataset/brisc2025](https://www.kaggle.com/datasets/briscdataset/brisc2025)
2. [https://arxiv.org/abs/2506.14318](https://arxiv.org/abs/2506.14318)
