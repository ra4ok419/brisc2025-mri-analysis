# Code Review: `src/` & `tests/` Before Unattended Overnight Run

**Target hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM), Windows 11, `.venv` (`torch 2.6.0+cu124`, `smp 0.6.0`, `albumentations 2.0.8`, `sklearn 1.9.1`).  
**Checks run:**
- `.venv\Scripts\python -m pytest tests\test_metrics.py` — **4 passed** (2.02s).
- `.venv\Scripts\python tests\smoke_test.py` — **SMOKE OK** (passed, with `lr_scheduler.step()` before `optimizer.step()` `UserWarning` on B and C).
- `.venv\Scripts\python eda_scripts\review_sanity_check.py` — real-data (`data_clean`, `fold=0`, `batch_size=8`, `img_size=512`, `workers=4`, AMP) 20-batch + 1-val-pass benchmark for A, B, C; outputs in `runs\_review\sanity_check.json`.

---

## 1. Findings (Ranked by Severity)

| # | Severity | Location | Issue & Concrete Failure Scenario | Recommended Fix |
|---|---|---|---|---|
| 1 | **Blocker** | `src/models.py:13,24,33` | **HF Hub Xet download failure for `resnet34` weights.** `smp 0.6.0` uses `huggingface_hub` 2.x (`xet_get`) to fetch `smp-hub/resnet34.imagenet`. When uncached, `review_sanity_check.py` crashed on Model A with `RuntimeError: File reconstruction error: CAS Client Error` from `cas-server.xethub.hf.co`. Unattended runs on a fresh cache or flaky network will abort immediately. *(Setting `HF_HUB_DISABLE_XET=1` succeeded and cached the weights.)* | Pre-download weights once before the grid with `HF_HUB_DISABLE_XET=1`, and set `$env:HF_HUB_DISABLE_XET="1"` in the overnight runner script. |
| 2 | **Blocker** | `src/train.py:50-53,89-94` | **No resume / skip-if-done, and crash if `best.pt` is never saved.** `train.py` unconditionally overwrites `config.json` and trains from epoch 0 even if `metrics.json` already exists; re-running the 72-run PowerShell loop (`src/README.md:27-32`) after a crash/reboot restarts from run #1 and destroys completed runs. Additionally, if `val_score` is `NaN` on every epoch (e.g., AMP divergence), `score > best` (`NaN > -1.0`) is always `False`, `best.pt` is never written, and line 94 crashes with `FileNotFoundError`. | Skip training if `(run / "metrics.json").exists()` (unless `--force`), save `last.pt` each epoch for optional `--resume`, guard `np.isfinite(score)` before updating `best.pt` (falling back to `last.pt` if needed), and wrap the PowerShell loop with `$LASTEXITCODE` logging. |
| 3 | **Important** | `src/train.py:84` & `src/evaluate.py:27` | **Windows `spawn` DataLoader respawned every epoch in `ev.predict`.** `train.py:84` calls `ev.predict(..., workers=a.workers)` every epoch, which creates a fresh `DataLoader(ds, bs, num_workers=4)` without `persistent_workers` or `pin_memory`. On Windows, spawning 4 worker processes takes **~29s per epoch** (measured `val_pass_s = 34.3–39.4s` for only 787–954 images), wasting **~15 min/run (~18 hours across 72 runs)**. | Either pass `workers=0` to `ev.predict` during per-epoch validation (or reuse a persistent validation `DataLoader` created once in `train.py`) and add `pin_memory=(device == "cuda")`. |
| 4 | **Important** | `src/train.py:82` | **`OneCycleLR.step()` called when `GradScaler` skips `optimizer.step()`.** `scaler.step(opt), scaler.update(), sched.step()` steps the scheduler unconditionally even when AMP detects `inf`/`nan` gradients and skips `opt.step()`. Observed in both `smoke_test.py` (B, C) and `review_sanity_check.py` (C): `UserWarning: Detected call of lr_scheduler.step() before optimizer.step()`, shifting the LR schedule early. | Check `scale_before = scaler.get_scale()`, call `scaler.step(opt); scaler.update()`, and only call `sched.step()` if `scaler.get_scale() >= scale_before`. |
| 5 | **Important** | `src/evaluate.py:123-126` | **Anti-conservative McNemar test when comparing multi-fold runs.** In `compare()`, passing 5 folds (`f0..f4` as in `src/README.md:38`) pools `5 × 872 = 4,360` test rows via `key = f"{i}\|{filename}"`. While `bootstrap` and `wilcoxon` account for this by grouping on `group_id`, McNemar (`stats.binomtest(n01, n01 + n10, 0.5)`) treats the 5 correlated fold predictions of the same test images as independent trials, inflating `n01 + n10` up to 5×. | Compute McNemar per fold/seed and combine, or aggregate per-image majority/mean correctness before `binomtest` (or document that McNemar in `--compare` is only valid for single-fold / non-overlapping test sets). |
| 6 | **Important** | `src/README.md:25-32` | **Full 72-run grid (~60.5 hours) exceeds one night.** Even without crashes, 45 K-fold + 27 LOPO runs take ~60.5 hours (~20 hours per seed of 24 runs) at current speeds (and ~42 hours even after fixing Finding #3). | Run 1 seed overnight (~14 hours with Finding #3 fixed) or prioritize LOPO + 1–2 K-folds first, rather than launching all 72 runs expecting completion in one night. |
| 7 | **Minor** | `src/metrics.py:63-78` | **Missing plan §4.2 metrics in `summarize()`.** `summarize()` computes `auroc_ovr_macro` and per-class `dice_<class>`, but omits binary AUROC (`tumor vs no_tumor`) and per-class `iou_<class>` / `hd95_<class>`. *(Per-image `dice`, `iou`, `hd95`, `p_3` are saved in `predictions.csv`, so these can be computed post-hoc.)* | Add binary AUROC (`roc_auc_score(yb, score)`) and per-class `iou_<class>` / `hd95_<class>` in `summarize()`. |
| 8 | **Minor** | `src/data.py:72,79` | **Square-image assumption in resize check.** `self.img_size != img.shape[0]` only checks height; if an image were non-square with height `512` and width `!= 512`, resize would be skipped. *(Safe on `data_clean`, where sampled images are 512×512.)* | Check `img.shape[:2] != (self.img_size, self.img_size)`. |
| 9 | **Minor** | `src/metrics.py:37-40` | **Unguarded `np.quantile(neg, spec)` in `threshold_at_spec()`.** If a validation split has zero `no_tumor` images, `neg` is empty and `np.quantile` raises `IndexError` at `src/evaluate.py:71`. | Return `np.nan` if `len(neg) == 0`. |
| 10 | **Minor** | `src/train.py:52,92`, `src/evaluate.py:56,82,156` | **Unclosed file handles.** `json.dump(..., open(...))` and `json.load(open(...))` rely on CPython refcounting instead of `with open(...)`. | Use `with open(...) as f:` context managers. |

---

## 2. Checklist Verification Summary

1. **Leakage (Pass):** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `group_id` with explicit disjointness assertion (`src/data.py:37-39`); `manifest_clean.csv` has 0 shared `group_id` between `train` (4,770) and `test` (872). `test` is never used for epoch selection (`src/train.py:58,84`) or 95%-specificity thresholding (`src/evaluate.py:70-71`). LOPO filters `train` to `train_planes` and `test` to held-out planes (`src/data.py:31-35`). `orig_width`, `orig_height`, `sequence_check`, and `filename` never enter the model (`src/data.py:67-86`).
2. **Models & Budget (Pass):** A, B, and C all use `resnet34` with `imagenet` weights (`src/models.py:13,24,33,41-43`), identical `MRIDataset` augmentations, and identical epoch budget (`n_epoch = len(tr)`, `RandomSampler(..., replacement=True, num_samples=n_epoch)` for B on `mask_path != ""` only, `drop_last=True` -> 477 batches/epoch; `src/train.py:55-62`). `seg_loss` masks by `has_mask` and clamps denominator at 1 (`src/models.py:46-52`), preventing NaN on zero-mask batches.
3. **Augmentations (Pass):** `MRIDataset` binarizes masks `>= 128` before transforms (`src/data.py:71`), uses `cv2.INTER_NEAREST` on mask resize (`src/data.py:74`) and `A.Affine` (`mask_interpolation=0` verified in `albumentations 2.0.8`), and disables all augmentations at eval (`train=False`, `src/data.py:62,76-80`).
4. **`evaluate --compare` Pairing (Not a Bug):** `evaluate.py:86-93,104-106` pairs `--a` and `--b` run directories by CLI list order `i`, and within each pair matches predictions **per image by `key = f"{i}|{filename}"`** via `a.index.intersection(b.index)`, not by raw row order. (See Finding #5 for McNemar pooling across folds.)
5. **Windows & 6 GB VRAM (Pass on memory, see Findings #1–4 for Windows/overnight):** `if __name__ == "__main__":` guards are present, `worker_init` is top-level picklable, `workers=4` with `spawn` works on real data, and peak VRAM is **≤ 2.71 GB reserved** at batch 8 / 512×512 with AMP.

---

## 3. Real-Data Sanity Check: Timing, Memory, and Full-Run Estimates

Measured on `RTX 3060 Laptop GPU (6 GB)`, `data_clean` (`fold=0`: `n_train=3,816` = 477 batches/epoch at `batch_size=8`, `n_val=954` for A/C and `787` for B, `img_size=512`, `workers=4`, AMP enabled):

| Model | Train steady-state | Est. train / epoch | Val pass (`workers=4`) | Total / epoch | Peak GPU Alloc / Reserved |
|---|---:|---:|---:|---:|---:|
| **A** (Classifier) | 0.0860 s/batch | 41.0 s | 34.29 s | **75.3 s** | 1,116 MB / 1,160 MB |
| **B** (U-Net) | 0.1782 s/batch | 85.0 s | 37.86 s | **122.8 s** | 2,257 MB / 2,776 MB |
| **C** (Multi-Task) | 0.1785 s/batch | 85.2 s | 39.35 s | **124.5 s** | 2,263 MB / 2,456 MB |

*(Plus ~29s one-time `DataLoader` worker-spawn warmup on epoch 0, and ~80–90s for final val+test evaluation with HD95 + 500-rep bootstrap.)*

### Estimated Time per Full 30-Epoch Run & Full Grid

| Scope | Model A | Model B | Model C | Notes |
|---|---:|---:|---:|---|
| **1 K-fold run** (477 batches/ep, current code) | **~39.5 min** | **~63.3 min** | **~64.3 min** | Includes ~15 min/run val DataLoader respawn overhead |
| **1 LOPO run** (~305 batches/ep, current code) | **~31.0 min** | **~46.5 min** | **~47.0 min** | `lopo-sagittal`: `tr=2,441`, `va=611`, `te=281` |
| **1 K-fold run** *(if Finding #3 fixed, val ~5–10s)* | ~24.5 min | ~48.0 min | ~49.0 min | Saves ~15 min/run |
| **Full 72-run grid** (45 K-fold + 27 LOPO, current code) | ~14.5 hr | ~22.8 hr | ~23.2 hr | **Total: ~60.5 hours** (~20.2 hr per seed) |
