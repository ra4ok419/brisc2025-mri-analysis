# BRISC 2025: A (classifier) vs B (U-Net) vs C (multi-task), same ResNet34 encoder

Files: `data.py` (manifest, StratifiedGroupKFold, augmentations), `models.py` (A/B/C, losses), `metrics.py` (pure numpy metrics, bootstrap, Holm), `train.py`, `evaluate.py`.
Run everything from the project root with `.venv\Scripts\python`. Input: `data_clean/manifest_clean.csv`.

Setup (already done): `py -3.11 -m venv .venv`, then `.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` and `.venv\Scripts\pip install segmentation_models_pytorch albumentations scikit-learn pandas scipy pytest`. Pinned versions: `requirements.txt`.

Design notes
- **Preprocessing (`data.py`, identical at train/val/test):** filled head mask (blur sigma 2 > max(10, 0.06*p99.5), holes filled, dilated 4 px) -> everything outside is exactly 0 -> clip p1..p99.5 of head pixels -> z-score over head pixels only -> quantile (Nyul-style, 201 landmarks) matching to a reference CDF computed from the TRAIN images of that run only (<=1500 images; cached in `outputs\runs\_cache\refcdf_<hash>.npy`, copied to `<run>\ref_cdf.npy`, used again by evaluate). `preprocess(path, ref=None)` is the deterministic part alone (no reference = no CDF matching). Known limit: ~2% of images have a near-full-frame head mask (noisy background above the threshold), spread over all classes.
- **Train-only augmentation** (raw uint8, before the preprocessing above): rotate +-15, anisotropic scale 0.85-1.15 per axis, zoom 0.85-1.15, translate +-8% (mask nearest, same matrix); random downscale 0.45-1.0 + upscale with random interpolation; smooth bias field; gamma 0.6-1.6; blur sigma 0.3-1.8; Gaussian noise inside the head; JPEG q45-95 after a 1-7 px shift. No flips unless `--flips`. Same for A, B, C.
- Input is gray repeated to 3 channels. Folds: StratifiedGroupKFold(5, by label, group_id) on the `train` split, fixed fold seed 42. Best epoch is picked on that fold's validation part (A: macro-F1, B: Dice, C: mean of both); non-finite scores never become "best" (fallback: last weights). The 95%-specificity threshold is chosen on validation and applied to test.
- Same budget for all models: each epoch = number of images of the full training table. B trains on tumor images only, resampled with replacement to the same count.
- Defaults: 30 epochs, batch 8 at 512 with AMP (peak 2.3 GB; fits 6 GB), AdamW + OneCycle (the LR schedule only advances when AMP did not skip the optimizer step), `--lam 1.0` for C. The validation DataLoader is built once (2 persistent workers).
- **Resume / skip:** `train.py` skips a run whose `metrics.json` exists (`--force` retrains); it writes `last.pt` every epoch and `--resume` continues from it (the LR schedule, optimizer and scaler are restored; augmentation random streams are not).
- Output: `outputs\runs\<model>_<tag>_<seed>\` with `config.json`, `metrics.json` (val, test, `test_ci95` grouped bootstrap, per-plane), `predictions.csv` (val+test rows, `eval_split` column), `best.pt`, `last.pt`, `ref_cdf.npy`, `train_log.json`. Tag is `f<k>` or `lopo-<held-out plane>`. Metrics: macro-F1, per-class recall, AUROC macro OvR, binary tumor-vs-no_tumor AUROC, sensitivity at 95% specificity (val threshold), Dice/IoU/HD95 overall and per tumor class, share of no_tumor images with a non-empty mask (`..._gated` for C also requires the classifier not to say no_tumor).
- HF weights: `models.py` sets `HF_HUB_DISABLE_XET=1` (the Xet download path failed); `src\prefetch_weights.py` caches them once.

## Commands

One run:
```
.venv\Scripts\python src\train.py --model C --fold 0 --seed 0
.venv\Scripts\python src\train.py --model C --planes axial coronal --seed 0   # LOPO: test on sagittal
.venv\Scripts\python src\evaluate.py --run outputs\runs\C_f0_0                         # re-evaluate a checkpoint
.venv\Scripts\python src\evaluate.py --run outputs\runs\C_f0_0 --mask-brain            # shortcut check -> metrics_maskbrain.json
```
`--mask-brain` blanks the head interior of every test image and feeds what is left of the background through the same pipeline. A shortcut-free model must fall to chance (binary AUROC ~0.5, 4-class accuracy ~0.25); because the preprocessing zeroes the exterior, the input is mostly constant, so any clear signal means a leak.

Overnight runner (priority order: LOPO seed 0 -> fold 0 -> LOPO seed 1 -> folds 1-4 -> LOPO seed 2; skips finished runs, resumes interrupted ones, logs to `outputs\runs\overnight_log.csv`, runs `--mask-brain` after each finished run):
```
powershell -ExecutionPolicy Bypass -File src\run_overnight.ps1            # 30 epochs
```
Timing measured on the RTX 3060 (batch 8, 512, AMP, 4 train workers): train A 41 s/epoch, B and C 86-87 s/epoch on a K-fold training set (3816 images; LOPO sets are ~60-80% of that); validation ~12 s/epoch; first epoch +~30 s worker spawn. Estimate for 30 epochs: A ~27 min, B/C ~50 min per K-fold run; LOPO ~35% less. Blocks 1+2 (9 LOPO + 3 K-fold runs) ~ 7 h, the whole 5-block plan ~ 23 h, so expect blocks 1-3 and part of 4 by morning.

Dump what the model sees (deterministic part), for re-running the shortcut probes: `.venv\Scripts\python src\dump_preprocessed.py --out data_preproc` (writes `images\<split>\*.png`, `manifest_preproc.csv`; reference CDF from all train images).

Full grid by hand (3 models x 5 folds x 3 seeds, plus LOPO 3 x 3 x 3), PowerShell:
```
foreach ($s in 0,1,2) { foreach ($m in 'A','B','C') {
  foreach ($f in 0..4) { .venv\Scripts\python src\train.py --model $m --fold $f --seed $s }
  .venv\Scripts\python src\train.py --model $m --planes coronal sagittal --seed $s   # holds out axial
  .venv\Scripts\python src\train.py --model $m --planes axial sagittal --seed $s     # holds out coronal
  .venv\Scripts\python src\train.py --model $m --planes axial coronal --seed $s      # holds out sagittal
}}
```
Add `--flips` for the flip ablation (use a separate `--out outputs/runs_flip`).

Paired comparison (paired by order: `--a` and `--b` list matching runs, same fold/seed):
```
.venv\Scripts\python src\evaluate.py --compare --a outputs\runs\A_f0_0 outputs\runs\A_f1_0 outputs\runs\A_f2_0 outputs\runs\A_f3_0 outputs\runs\A_f4_0 --b outputs\runs\C_f0_0 outputs\runs\C_f1_0 outputs\runs\C_f2_0 outputs\runs\C_f3_0 outputs\runs\C_f4_0 --out cmp_A_vs_C.json
.venv\Scripts\python src\evaluate.py --compare --a outputs\runs\B_f0_0 ... --b outputs\runs\C_f0_0 ... --out cmp_B_vs_C.json
```
Reports group-bootstrap diff with 95% CI (macro-F1, Dice), McNemar (classification, A vs C), Wilcoxon on per-group Dice/HD95 (B vs C), and Holm-adjusted p-values. McNemar is computed once per image: the correctness of an image over all listed pairs (folds/seeds) is reduced to its majority verdict (ties = wrong), so repeated predictions of the same test image are not counted as independent trials. The bootstrap and Wilcoxon tests resample/average by `group_id`.

Checks: `.venv\Scripts\python -m pytest tests\test_metrics.py tests\test_preprocess.py` and `.venv\Scripts\python tests\smoke_test.py` (synthetic data in a temp folder, 1 epoch of A/B/C on GPU, LOPO, re-evaluation, mask-brain, skip-if-done, crash + resume, compare); timing on real data: `.venv\Scripts\python src\bench.py`.
