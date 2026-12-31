"""Step 10: Post-cleaning EDA & shortcut-probe gate on data_clean/.

Read-only w.r.t. data_clean/, archive.zip, and prior reports.
Run from the project root:
    python -I src/eda/10_eda_clean.py
"""

from __future__ import annotations

import io
import json
import os
import struct
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import fft as sp_fft, ndimage, stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]  # project root; paths work from any folder
DATA_DIR = ROOT / "data_clean"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
TUMOR_CLASSES = ["glioma", "meningioma", "pituitary"]
PLANES = ["axial", "coronal", "sagittal"]
PNG_SIG = b"\x89PNG\r\n\x1a\n"
SEED = 42


def parse_png_chunks(raw: bytes) -> dict:
    """Parse PNG binary signature, IHDR fields, and all chunk types."""
    if not raw.startswith(PNG_SIG):
        return {"valid_sig": False}
    pos = 8
    chunks = []
    ihdr = None
    n = len(raw)
    while pos + 8 <= n:
        length, ctype_b = struct.unpack(">I4s", raw[pos : pos + 8])
        ctype = ctype_b.decode("latin1")
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > n:
            return {"valid_sig": True, "truncated": True, "chunks": chunks}
        chunks.append(ctype)
        if ctype == "IHDR" and length == 13:
            w, h, bd, ct, comp, filt, interl = struct.unpack(
                ">IIBBBBB", raw[data_start:data_end]
            )
            ihdr = {
                "width": w,
                "height": h,
                "bit_depth": bd,
                "color_type": ct,
                "compression": comp,
                "filter": filt,
                "interlace": interl,
            }
        pos = data_end + 4
        if ctype == "IEND":
            break
    trailing = n - pos
    return {
        "valid_sig": True,
        "truncated": False,
        "trailing_bytes": trailing,
        "chunks": chunks,
        "unique_chunks": sorted(set(chunks)),
        "ancillary_chunks": sorted(set(chunks) - {"IHDR", "IDAT", "IEND"}),
        "ihdr": ihdr,
    }


def make_radial_fft_masks(size: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute radial frequency band masks for rfft2 of (size, size)."""
    fy = np.fft.fftfreq(size)[:, None]  # [-0.5, 0.5)
    fx = np.fft.rfftfreq(size)[None, :]  # [0, 0.5]
    r = np.hypot(fy, fx)
    m_mid = (r >= 0.10) & (r < 0.25)
    m_high = (r >= 0.25) & (r < 0.38)
    m_vhigh = r >= 0.38
    return m_mid, m_high, m_vhigh


def compute_blockiness(arr_f: np.ndarray) -> dict[str, float]:
    """JPEG 8x8 blockiness ratios: fixed phase-7 (aligned) and max over phases 0..7."""
    dh = np.abs(np.diff(arr_f, axis=1))  # (512, 511)
    dv = np.abs(np.diff(arr_f, axis=0))  # (511, 512)
    eps = 1e-6

    mean_dh = float(dh.mean()) + eps
    mean_dv = float(dv.mean()) + eps

    # Fixed phase 7: boundary between pixel 7 and 8, 15 and 16, ...
    bh_7 = float(dh[:, 7::8].mean())
    ih_7 = float((dh.sum() - dh[:, 7::8].sum()) / (dh.size - dh[:, 7::8].size)) + eps
    bv_7 = float(dv[7::8, :].mean())
    iv_7 = float((dv.sum() - dv[7::8, :].sum()) / (dv.size - dv[7::8, :].size)) + eps

    ratio_h_p7 = bh_7 / ih_7
    ratio_v_p7 = bv_7 / iv_7

    # Max over all 8 phases (handles shifted grids after cropping)
    ph_ratios = [float(dh[:, p::8].mean()) / mean_dh for p in range(8)]
    pv_ratios = [float(dv[p::8, :].mean()) / mean_dv for p in range(8)]

    return {
        "blockiness_h_p7": ratio_h_p7,
        "blockiness_v_p7": ratio_v_p7,
        "blockiness_mean_p7": 0.5 * (ratio_h_p7 + ratio_v_p7),
        "blockiness_h_maxp": max(ph_ratios),
        "blockiness_v_maxp": max(pv_ratios),
        "blockiness_maxp": 0.5 * (max(ph_ratios) + max(pv_ratios)),
    }


def evaluate_probe(
    X_train: np.ndarray,
    y_train_4: np.ndarray,
    groups_train: np.ndarray,
    X_test: np.ndarray,
    y_test_4: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    model_kind: str,
) -> dict:
    """Evaluate a feature matrix with StratifiedGroupKFold(5) CV + full-train -> test.

    Reports binary (tumor vs no_tumor) balanced accuracy & AUROC,
    plus 4-class macro-F1, per-class F1, per-class OvR AUROC, and 3-class tumor macro-F1.
    """
    no_idx = CLASSES.index("no_tumor")
    y_train_bin = (y_train_4 == no_idx).astype(int)
    y_test_bin = (y_test_4 == no_idx).astype(int)

    def make_clf(is_binary: bool):
        if model_kind == "logreg":
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            )
        elif model_kind == "hgb":
            hgb = HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=5,
                learning_rate=0.08,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=SEED,
            )
            if X_train.shape[1] > 100:
                return make_pipeline(
                    StandardScaler(),
                    PCA(n_components=64, random_state=SEED),
                    hgb,
                )
            return hgb
        raise ValueError(model_kind)

    # --- Binary task (tumor vs no_tumor) ---
    oof_bin_prob = np.zeros(len(y_train_bin), dtype=np.float64)
    oof_bin_pred = np.zeros(len(y_train_bin), dtype=int)
    fold_bin_bacc = []
    fold_bin_auc = []

    for tr_i, va_i in splits:
        clf = make_clf(is_binary=True)
        clf.fit(X_train[tr_i], y_train_bin[tr_i])
        prob = clf.predict_proba(X_train[va_i])[:, 1]
        pred = (prob >= 0.5).astype(int)
        oof_bin_prob[va_i] = prob
        oof_bin_pred[va_i] = pred
        fold_bin_bacc.append(float(balanced_accuracy_score(y_train_bin[va_i], pred)))
        fold_bin_auc.append(float(roc_auc_score(y_train_bin[va_i], prob)))

    clf_bin_full = make_clf(is_binary=True)
    clf_bin_full.fit(X_train, y_train_bin)
    test_bin_prob = clf_bin_full.predict_proba(X_test)[:, 1]
    test_bin_pred = (test_bin_prob >= 0.5).astype(int)

    # --- 4-class task ---
    oof_4_prob = np.zeros((len(y_train_4), len(CLASSES)), dtype=np.float64)
    oof_4_pred = np.zeros(len(y_train_4), dtype=int)
    fold_4_mf1 = []
    fold_4_bacc = []

    for tr_i, va_i in splits:
        clf = make_clf(is_binary=False)
        clf.fit(X_train[tr_i], y_train_4[tr_i])
        prob = clf.predict_proba(X_train[va_i])
        pred = np.argmax(prob, axis=1)
        oof_4_prob[va_i] = prob
        oof_4_pred[va_i] = pred
        fold_4_mf1.append(float(f1_score(y_train_4[va_i], pred, average="macro")))
        fold_4_bacc.append(float(balanced_accuracy_score(y_train_4[va_i], pred)))

    clf_4_full = make_clf(is_binary=False)
    clf_4_full.fit(X_train, y_train_4)
    test_4_prob = clf_4_full.predict_proba(X_test)
    test_4_pred = np.argmax(test_4_prob, axis=1)

    def class_breakdown(y_true, y_pred, y_prob):
        f1s = f1_score(y_true, y_pred, labels=list(range(len(CLASSES))), average=None)
        per_cls = {}
        for i, cname in enumerate(CLASSES):
            y_bin_c = (y_true == i).astype(int)
            auc_c = float(roc_auc_score(y_bin_c, y_prob[:, i]))
            per_cls[cname] = {
                "f1": float(f1s[i]),
                "ovr_auroc": auc_c,
            }
        return per_cls

    # Also compute 3-class tumor-only macro-F1 (does this probe also separate tumor types?)
    tr_tum = y_train_4 != no_idx
    te_tum = y_test_4 != no_idx
    oof_tum_pred = np.argmax(oof_4_prob[tr_tum, :3], axis=1)
    test_tum_pred = np.argmax(test_4_prob[te_tum, :3], axis=1)

    return {
        "cv": {
            "bin_bal_acc_oof": float(balanced_accuracy_score(y_train_bin, oof_bin_pred)),
            "bin_bal_acc_mean": float(np.mean(fold_bin_bacc)),
            "bin_bal_acc_std": float(np.std(fold_bin_bacc)),
            "bin_auroc_oof": float(roc_auc_score(y_train_bin, oof_bin_prob)),
            "bin_auroc_mean": float(np.mean(fold_bin_auc)),
            "bin_auroc_std": float(np.std(fold_bin_auc)),
            "macro_f1_4c_oof": float(f1_score(y_train_4, oof_4_pred, average="macro")),
            "macro_f1_4c_mean": float(np.mean(fold_4_mf1)),
            "macro_f1_4c_std": float(np.std(fold_4_mf1)),
            "bal_acc_4c_oof": float(balanced_accuracy_score(y_train_4, oof_4_pred)),
            "tumor3_macro_f1_oof": float(
                f1_score(y_train_4[tr_tum], oof_tum_pred, labels=[0, 1, 2], average="macro")
            ),
            "per_class": class_breakdown(y_train_4, oof_4_pred, oof_4_prob),
        },
        "test": {
            "bin_bal_acc": float(balanced_accuracy_score(y_test_bin, test_bin_pred)),
            "bin_auroc": float(roc_auc_score(y_test_bin, test_bin_prob)),
            "macro_f1_4c": float(f1_score(y_test_4, test_4_pred, average="macro")),
            "bal_acc_4c": float(balanced_accuracy_score(y_test_4, test_4_pred)),
            "tumor3_macro_f1": float(
                f1_score(y_test_4[te_tum], test_tum_pred, labels=[0, 1, 2], average="macro")
            ),
            "per_class": class_breakdown(y_test_4, test_4_pred, test_4_prob),
        },
    }


def _fast_fill_holes(fg_raw: np.ndarray) -> np.ndarray:
    """Exact equivalent of ndimage.binary_fill_holes using 4-connected border labeling."""
    lbl, n = ndimage.label(~fg_raw)
    if n == 0:
        return np.ones_like(fg_raw, dtype=bool)
    border_lbls = np.unique(
        np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]])
    )
    border_lbls = border_lbls[border_lbls != 0]
    lut = np.zeros(n + 1, dtype=bool)
    lut[border_lbls] = True
    return ~lut[lbl]


def _process_chunk(records: list[tuple]) -> dict:
    """Worker function: inspect PNGs/masks and extract all features for a chunk of rows."""
    m_mid, m_high, m_vhigh = make_radial_fft_masks(512)

    img_chunk_counter = Counter()
    img_ancillary_counter = Counter()
    img_ihdr_counter = Counter()
    img_pil_mode_counter = Counter()
    img_pil_size_counter = Counter()
    img_pil_info_counter = Counter()
    img_exif_nonempty = 0
    img_invalid_sig = 0
    img_truncated = 0
    img_trailing = 0

    mask_ihdr_counter = Counter()
    mask_ancillary_counter = Counter()
    mask_nonbinary = 0
    mask_empty = 0

    bg_fallback_count = 0
    ero_fallback_count = 0
    fg_low_count = 0

    mean_by_class = {c: np.zeros((512, 512), dtype=np.float64) for c in CLASSES}
    count_by_class = Counter()
    mean_by_class_plane = {
        (c, p): np.zeros((512, 512), dtype=np.float64) for c in CLASSES for p in PLANES
    }
    count_by_class_plane = Counter()
    mean_by_split_class = {
        (sp, c): np.zeros((512, 512), dtype=np.float64)
        for sp in ("train", "test")
        for c in CLASSES
    }
    count_by_split_class = Counter()

    n_chunk = len(records)
    feat_rows = []
    thumbs = np.zeros((n_chunk, 1024), dtype=np.float32)
    thumbs_z = np.zeros((n_chunk, 1024), dtype=np.float32)

    for local_idx, rec in enumerate(records):
        (
            filename,
            split,
            label,
            plane,
            image_path,
            mask_path,
            group_id,
            orig_width,
            orig_height,
            sequence_check,
        ) = rec

        p = DATA_DIR / image_path
        raw = p.read_bytes()
        fsize = len(raw)

        pinfo = parse_png_chunks(raw)
        if not pinfo.get("valid_sig"):
            img_invalid_sig += 1
        if pinfo.get("truncated"):
            img_truncated += 1
        if pinfo.get("trailing_bytes", 0) > 0:
            img_trailing += 1
        img_chunk_counter[tuple(pinfo["unique_chunks"])] += 1
        for ac in pinfo["ancillary_chunks"]:
            img_ancillary_counter[ac] += 1
        ih = pinfo["ihdr"]
        ih_key = (
            ih["width"],
            ih["height"],
            ih["bit_depth"],
            ih["color_type"],
            ih["compression"],
            ih["filter"],
            ih["interlace"],
        )
        img_ihdr_counter[ih_key] += 1

        with Image.open(io.BytesIO(raw)) as im:
            img_pil_mode_counter[im.mode] += 1
            img_pil_size_counter[im.size] += 1
            img_pil_info_counter[tuple(sorted(im.info.keys()))] += 1
            if len(im.getexif()) > 0:
                img_exif_nonempty += 1
            arr = np.asarray(im, dtype=np.uint8)
            blur = np.asarray(im.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)
            med3 = np.asarray(im.filter(ImageFilter.MedianFilter(3)), dtype=np.float32)

        # Mask audit
        if label != "no_tumor":
            mp = DATA_DIR / mask_path
            mraw = mp.read_bytes()
            mpinfo = parse_png_chunks(mraw)
            mih = mpinfo["ihdr"]
            mask_ihdr_counter[
                (mih["width"], mih["height"], mih["bit_depth"], mih["color_type"])
            ] += 1
            for ac in mpinfo["ancillary_chunks"]:
                mask_ancillary_counter[ac] += 1
            with Image.open(io.BytesIO(mraw)) as mim:
                marr = np.asarray(mim, dtype=np.uint8)
            u = set(np.unique(marr).tolist())
            if not (u <= {0, 255}):
                mask_nonbinary += 1
            if 255 not in u:
                mask_empty += 1

        arr_f = arr.astype(np.float32)

        # Accumulate mean images
        mean_by_class[label] += arr_f
        count_by_class[label] += 1
        mean_by_class_plane[(label, plane)] += arr_f
        count_by_class_plane[(label, plane)] += 1
        mean_by_split_class[(split, label)] += arr_f
        count_by_split_class[(split, label)] += 1

        # Head mask (matching 09_prepare.py threshold + exact hole filling)
        thr = max(10.0, 0.06 * float(np.percentile(blur, 99.5)))
        fg_raw = blur > thr
        if fg_raw.mean() < 0.01:
            fg_low_count += 1
        head_mask = _fast_fill_holes(fg_raw)
        head_area_frac = float(head_mask.mean())

        # Exact separable 9x9 dilation / erosion (bit-identical to binary_dilation/erosion with ones(9,9))
        hm_u8 = head_mask.astype(np.uint8)
        head_dil = ndimage.maximum_filter1d(
            ndimage.maximum_filter1d(hm_u8, 9, axis=0, mode="constant", cval=0),
            9,
            axis=1,
            mode="constant",
            cval=0,
        ).astype(bool)
        bg_mask = ~head_dil
        if int(bg_mask.sum()) < 64:
            bg_fallback_count += 1
            bg_mask = np.zeros((512, 512), dtype=bool)
            bg_mask[:4, :] = True
            bg_mask[-4:, :] = True
            bg_mask[:, :4] = True
            bg_mask[:, -4:] = True

        head_ero = ndimage.minimum_filter1d(
            ndimage.minimum_filter1d(hm_u8, 9, axis=0, mode="constant", cval=0),
            9,
            axis=1,
            mode="constant",
            cval=0,
        ).astype(bool)
        if int(head_ero.sum()) < 256:
            ero_fallback_count += 1
            head_ero = head_mask if int(head_mask.sum()) >= 64 else np.ones((512, 512), dtype=bool)

        # --- Probe (c): Global intensity stats ---
        pcts = np.percentile(arr_f, [1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5])
        g_mean = float(arr_f.mean())
        g_std = float(arr_f.std())
        g_min = float(arr_f.min())
        g_max = float(arr_f.max())
        frac_zero = float((arr == 0).mean())
        frac_le5 = float((arr <= 5).mean())
        frac_255 = float((arr == 255).mean())

        # Diagnostic: z-scored non-zero foreground distribution shape
        nz = arr_f[arr > 0]
        if len(nz) > 10 and nz.std() > 1e-6:
            nz_z = (nz - nz.mean()) / nz.std()
            nz_z_pcts = np.percentile(nz_z, [5, 25, 50, 75, 95, 99])
            nz_skew = float(stats.skew(nz_z))
            nz_kurt = float(stats.kurtosis(nz_z))
        else:
            nz_z_pcts = np.zeros(6)
            nz_skew = 0.0
            nz_kurt = 0.0

        # --- High-pass residual (used in both Probe d and Probe f) ---
        hp = arr_f - med3
        hp_abs = np.abs(hp)

        # --- Probe (d): Border / background only ---
        bg_vals = arr_f[bg_mask]
        bg_u8 = arr[bg_mask]
        bg_pcts = np.percentile(bg_vals, [50, 75, 90, 95, 99])
        bg_hp = hp[bg_mask]
        bg_hp_abs = hp_abs[bg_mask]

        # Outer 8-pixel strips (left/right vs top/bottom) and 16x16 corners
        lr_strip = np.concatenate([arr[:, :8].ravel(), arr[:, -8:].ravel()])
        tb_strip = np.concatenate([arr[:8, :].ravel(), arr[-8:, :].ravel()])
        corners = np.concatenate(
            [
                arr[:16, :16].ravel(),
                arr[:16, -16:].ravel(),
                arr[-16:, :16].ravel(),
                arr[-16:, -16:].ravel(),
            ]
        )

        # --- Probe (e): 32x32 thumbnail ---
        th = arr_f.reshape(32, 16, 32, 16).mean(axis=(1, 3)).ravel()
        thumbs[local_idx] = th
        th_std = float(th.std())
        thumbs_z[local_idx] = (th - float(th.mean())) / (th_std + 1e-6)

        # --- Probe (f): Noise / compression fingerprint ---
        in_hp = hp[head_ero]
        in_hp_abs = hp_abs[head_ero]
        in_vals = arr_f[head_ero]
        in_std = float(in_vals.std()) + 1e-6

        # Laplacian (interior)
        lap = (
            4.0 * arr_f[1:-1, 1:-1]
            - arr_f[:-2, 1:-1]
            - arr_f[2:, 1:-1]
            - arr_f[1:-1, :-2]
            - arr_f[1:-1, 2:]
        )
        in_lap = lap[head_ero[1:-1, 1:-1]]
        in_lap_std = float(in_lap.std()) if len(in_lap) > 0 else 0.0
        in_lap_norm = in_lap_std / in_std

        # 2D FFT radial spectral energy fractions (DC removed)
        spec = np.abs(sp_fft.rfft2(arr_f - g_mean)) ** 2
        spec[0, 0] = 0.0
        tot_e = float(spec.sum()) + 1e-12
        fft_mid_frac = float(spec[m_mid].sum() / tot_e)
        fft_high_frac = float(spec[m_high].sum() / tot_e)
        fft_vhigh_frac = float(spec[m_vhigh].sum() / tot_e)

        # JPEG 8x8 blockiness
        blk = compute_blockiness(arr_f)

        feat_rows.append(
            {
                "filename": filename,
                "split": split,
                "label": label,
                "plane": plane,
                "image_path": image_path,
                "group_id": group_id,
                "orig_width": int(orig_width),
                "orig_height": int(orig_height),
                "sequence_check": sequence_check,
                "file_size_bytes": fsize,
                # Probe (c) global intensity
                "g_mean": g_mean,
                "g_std": g_std,
                "g_min": g_min,
                "g_max": g_max,
                "g_p1": float(pcts[0]),
                "g_p5": float(pcts[1]),
                "g_p10": float(pcts[2]),
                "g_p25": float(pcts[3]),
                "g_p50": float(pcts[4]),
                "g_p75": float(pcts[5]),
                "g_p90": float(pcts[6]),
                "g_p95": float(pcts[7]),
                "g_p99": float(pcts[8]),
                "g_p99_5": float(pcts[9]),
                "frac_zero": frac_zero,
                "frac_le5": frac_le5,
                "frac_255": frac_255,
                "head_area_frac": head_area_frac,
                # Diagnostic z-scored non-zero shape
                "nz_z_p5": float(nz_z_pcts[0]),
                "nz_z_p25": float(nz_z_pcts[1]),
                "nz_z_p50": float(nz_z_pcts[2]),
                "nz_z_p75": float(nz_z_pcts[3]),
                "nz_z_p95": float(nz_z_pcts[4]),
                "nz_z_p99": float(nz_z_pcts[5]),
                "nz_skew": nz_skew,
                "nz_kurt": nz_kurt,
                # Probe (d) border/background only
                "bg_pixel_count": int(bg_mask.sum()),
                "bg_mean": float(bg_vals.mean()),
                "bg_std": float(bg_vals.std()),
                "bg_p50": float(bg_pcts[0]),
                "bg_p75": float(bg_pcts[1]),
                "bg_p90": float(bg_pcts[2]),
                "bg_p95": float(bg_pcts[3]),
                "bg_p99": float(bg_pcts[4]),
                "bg_max": float(bg_vals.max()),
                "bg_frac_zero": float((bg_u8 == 0).mean()),
                "bg_frac_1_5": float(((bg_u8 >= 1) & (bg_u8 <= 5)).mean()),
                "bg_frac_gt5": float((bg_u8 > 5).mean()),
                "bg_hp_std": float(bg_hp.std()),
                "bg_hp_mad": float(np.median(bg_hp_abs)),
                "bg_hp_frac_nonzero": float((bg_hp_abs > 0).mean()),
                "lr_border_frac_zero": float((lr_strip == 0).mean()),
                "tb_border_frac_zero": float((tb_strip == 0).mean()),
                "lr_border_mean": float(lr_strip.mean()),
                "tb_border_mean": float(tb_strip.mean()),
                "lr_border_std": float(lr_strip.std()),
                "tb_border_std": float(tb_strip.std()),
                "corner_frac_zero": float((corners == 0).mean()),
                "corner_mean": float(corners.mean()),
                "corner_std": float(corners.std()),
                # Probe (f) noise/compression fingerprint
                "hp_std": float(hp.std()),
                "hp_mean_abs": float(hp_abs.mean()),
                "hp_mad": float(np.median(hp_abs)),
                "hp_p90_abs": float(np.percentile(hp_abs, 90)),
                "hp_p99_abs": float(np.percentile(hp_abs, 99)),
                "hp_frac_zero": float((hp_abs == 0).mean()),
                "in_hp_std": float(in_hp.std()),
                "in_hp_mean_abs": float(in_hp_abs.mean()),
                "in_hp_mad": float(np.median(in_hp_abs)),
                "in_hp_p90_abs": float(np.percentile(in_hp_abs, 90)),
                "in_hp_frac_zero": float((in_hp_abs == 0).mean()),
                "in_lap_std": in_lap_std,
                "in_lap_norm": in_lap_norm,
                "fft_mid_frac": fft_mid_frac,
                "fft_high_frac": fft_high_frac,
                "fft_vhigh_frac": fft_vhigh_frac,
                **blk,
            }
        )

    return {
        "feat_rows": feat_rows,
        "thumbs": thumbs,
        "thumbs_z": thumbs_z,
        "img_chunk_counter": img_chunk_counter,
        "img_ancillary_counter": img_ancillary_counter,
        "img_ihdr_counter": img_ihdr_counter,
        "img_pil_mode_counter": img_pil_mode_counter,
        "img_pil_size_counter": img_pil_size_counter,
        "img_pil_info_counter": img_pil_info_counter,
        "img_exif_nonempty": img_exif_nonempty,
        "img_invalid_sig": img_invalid_sig,
        "img_truncated": img_truncated,
        "img_trailing": img_trailing,
        "mask_ihdr_counter": mask_ihdr_counter,
        "mask_ancillary_counter": mask_ancillary_counter,
        "mask_nonbinary": mask_nonbinary,
        "mask_empty": mask_empty,
        "bg_fallback_count": bg_fallback_count,
        "ero_fallback_count": ero_fallback_count,
        "fg_low_count": fg_low_count,
        "mean_by_class": mean_by_class,
        "count_by_class": count_by_class,
        "mean_by_class_plane": mean_by_class_plane,
        "count_by_class_plane": count_by_class_plane,
        "mean_by_split_class": mean_by_split_class,
        "count_by_split_class": count_by_split_class,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(DATA_DIR / "manifest_clean.csv")
    n_total = len(man)
    print(f"Loaded manifest_clean.csv: {n_total} rows")

    # Verify disk file counts match manifest (read-only)
    disk_images = sorted(p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.glob("*/images/*.png"))
    disk_masks = sorted(p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.glob("*/masks/*.png"))
    man_images = sorted(man["image_path"].tolist())
    man_masks = sorted(man["mask_path"].dropna().loc[lambda s: s != ""].tolist())
    assert disk_images == man_images, "Disk images do not match manifest!"
    assert disk_masks == man_masks, "Disk masks do not match manifest!"

    # Accumulators
    img_chunk_counter = Counter()
    img_ancillary_counter = Counter()
    img_ihdr_counter = Counter()
    img_pil_mode_counter = Counter()
    img_pil_size_counter = Counter()
    img_pil_info_counter = Counter()
    img_exif_nonempty = 0
    img_invalid_sig = 0
    img_truncated = 0
    img_trailing = 0

    mask_ihdr_counter = Counter()
    mask_ancillary_counter = Counter()
    mask_nonbinary = 0
    mask_empty = 0

    bg_fallback_count = 0
    ero_fallback_count = 0
    fg_low_count = 0

    mean_by_class = {c: np.zeros((512, 512), dtype=np.float64) for c in CLASSES}
    count_by_class = Counter()
    mean_by_class_plane = {
        (c, p): np.zeros((512, 512), dtype=np.float64) for c in CLASSES for p in PLANES
    }
    count_by_class_plane = Counter()
    mean_by_split_class = {
        (sp, c): np.zeros((512, 512), dtype=np.float64)
        for sp in ("train", "test")
        for c in CLASSES
    }
    count_by_split_class = Counter()

    records = [
        (
            r.filename,
            r.split,
            r.label,
            r.plane,
            r.image_path,
            "" if pd.isna(r.mask_path) else str(r.mask_path),
            r.group_id,
            int(r.orig_width),
            int(r.orig_height),
            r.sequence_check,
        )
        for r in man.itertuples(index=False)
    ]

    n_workers = min(8, max(1, (os.cpu_count() or 4) // 2))
    chunk_size = (n_total + n_workers - 1) // n_workers
    chunks = [records[i : i + chunk_size] for i in range(0, n_total, chunk_size)]

    print(
        f"Scanning all {n_total} images + {len(man_masks)} masks across {len(chunks)} worker processes..."
    )
    feat_rows = []
    thumb_parts = []
    thumb_z_parts = []

    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        for part in ex.map(_process_chunk, chunks):
            feat_rows.extend(part["feat_rows"])
            thumb_parts.append(part["thumbs"])
            thumb_z_parts.append(part["thumbs_z"])
            img_chunk_counter += part["img_chunk_counter"]
            img_ancillary_counter += part["img_ancillary_counter"]
            img_ihdr_counter += part["img_ihdr_counter"]
            img_pil_mode_counter += part["img_pil_mode_counter"]
            img_pil_size_counter += part["img_pil_size_counter"]
            img_pil_info_counter += part["img_pil_info_counter"]
            img_exif_nonempty += part["img_exif_nonempty"]
            img_invalid_sig += part["img_invalid_sig"]
            img_truncated += part["img_truncated"]
            img_trailing += part["img_trailing"]
            mask_ihdr_counter += part["mask_ihdr_counter"]
            mask_ancillary_counter += part["mask_ancillary_counter"]
            mask_nonbinary += part["mask_nonbinary"]
            mask_empty += part["mask_empty"]
            bg_fallback_count += part["bg_fallback_count"]
            ero_fallback_count += part["ero_fallback_count"]
            fg_low_count += part["fg_low_count"]
            for c in CLASSES:
                mean_by_class[c] += part["mean_by_class"][c]
            count_by_class += part["count_by_class"]
            for k in mean_by_class_plane:
                mean_by_class_plane[k] += part["mean_by_class_plane"][k]
            count_by_class_plane += part["count_by_class_plane"]
            for k in mean_by_split_class:
                mean_by_split_class[k] += part["mean_by_split_class"][k]
            count_by_split_class += part["count_by_split_class"]

    thumbs = np.vstack(thumb_parts)
    thumbs_z = np.vstack(thumb_z_parts)
    print(f"  Finished scanning all {n_total} images in {time.time() - t0:.1f}s")

    df = pd.DataFrame(feat_rows)
    df["is_native_512"] = (df["orig_width"] == 512) & (df["orig_height"] == 512)

    # =========================================================================
    # 1. UNIFORMITY AUDIT
    # =========================================================================
    def summarize_series(s: pd.Series) -> dict:
        return {
            "count": int(len(s)),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "p5": float(s.quantile(0.05)),
            "p25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "p75": float(s.quantile(0.75)),
            "p95": float(s.quantile(0.95)),
            "max": float(s.max()),
        }

    file_size_by_class = {
        c: summarize_series(df.loc[df.label == c, "file_size_bytes"]) for c in CLASSES
    }
    file_size_by_split_class = {
        sp: {
            c: summarize_series(df.loc[(df.split == sp) & (df.label == c), "file_size_bytes"])
            for c in CLASSES
        }
        for sp in ("train", "test")
    }
    file_size_native512_by_class = {
        c: summarize_series(df.loc[(df.label == c) & df.is_native_512, "file_size_bytes"])
        for c in CLASSES
    }
    file_size_non512_by_class = {
        c: summarize_series(df.loc[(df.label == c) & (~df.is_native_512), "file_size_bytes"])
        for c in CLASSES
        if ((df.label == c) & (~df.is_native_512)).sum() > 0
    }

    uniformity = {
        "n_images": n_total,
        "n_masks": int((df.label != "no_tumor").sum()),
        "images": {
            "invalid_png_sig": img_invalid_sig,
            "truncated": img_truncated,
            "trailing_bytes_nonzero": img_trailing,
            "ihdr_specs": {str(k): v for k, v in img_ihdr_counter.items()},
            "pil_modes": dict(img_pil_mode_counter),
            "pil_sizes": {f"{k[0]}x{k[1]}": v for k, v in img_pil_size_counter.items()},
            "pil_info_keys": {str(k): v for k, v in img_pil_info_counter.items()},
            "exif_nonempty_count": img_exif_nonempty,
            "png_chunk_sets": {str(k): v for k, v in img_chunk_counter.items()},
            "ancillary_chunks": dict(img_ancillary_counter),
            "all_uniform_512x512_8bit_gray_clean_chunks": (
                img_invalid_sig == 0
                and img_truncated == 0
                and img_trailing == 0
                and img_exif_nonempty == 0
                and len(img_ancillary_counter) == 0
                and img_ihdr_counter == Counter({(512, 512, 8, 0, 0, 0, 0): n_total})
                and img_pil_mode_counter == Counter({"L": n_total})
                and img_pil_size_counter == Counter({(512, 512): n_total})
            ),
        },
        "masks": {
            "ihdr_specs": {str(k): v for k, v in mask_ihdr_counter.items()},
            "ancillary_chunks": dict(mask_ancillary_counter),
            "nonbinary_count": mask_nonbinary,
            "empty_count": mask_empty,
            "all_uniform_binary_nonempty": (
                mask_nonbinary == 0
                and mask_empty == 0
                and len(mask_ancillary_counter) == 0
                and mask_ihdr_counter == Counter({(512, 512, 8, 0): int((df.label != "no_tumor").sum())})
            ),
        },
        "file_size_bytes": {
            "overall": summarize_series(df["file_size_bytes"]),
            "by_class": file_size_by_class,
            "by_split_class": file_size_by_split_class,
            "native_512_by_class": file_size_native512_by_class,
            "non_512_by_class": file_size_non512_by_class,
            "kruskal_wallis_4class_p": float(
                stats.kruskal(*(df.loc[df.label == c, "file_size_bytes"] for c in CLASSES)).pvalue
            ),
            "mannwhitney_tumor_vs_notumor_p": float(
                stats.mannwhitneyu(
                    df.loc[df.label != "no_tumor", "file_size_bytes"],
                    df.loc[df.label == "no_tumor", "file_size_bytes"],
                ).pvalue
            ),
        },
        "mask_extraction_diagnostics": {
            "fg_below_1pct_count": fg_low_count,
            "bg_fallback_count": bg_fallback_count,
            "ero_fallback_count": ero_fallback_count,
            "bg_pixel_frac_summary": summarize_series(df["bg_pixel_count"] / (512.0 * 512.0)),
        },
    }

    # =========================================================================
    # 2. SHORTCUT PROBES
    # =========================================================================
    print("Running shortcut probes (StratifiedGroupKFold=5 on train, then test)...")
    train_mask = (df["split"] == "train").values
    test_mask = (df["split"] == "test").values

    class_to_id = {c: i for i, c in enumerate(CLASSES)}
    y_all = df["label"].map(class_to_id).values
    y_train = y_all[train_mask]
    y_test = y_all[test_mask]
    groups_train = df.loc[train_mask, "group_id"].values

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.zeros(len(y_train)), y_train, groups_train))

    # Verify zero group overlap across folds
    for fi, (tr_i, va_i) in enumerate(splits):
        assert not (set(groups_train[tr_i]) & set(groups_train[va_i])), f"Group leak in fold {fi}"

    probe_cols = {
        "a_metadata_orig_size": ["orig_width", "orig_height"],
        "b_png_file_size": ["file_size_bytes"],
        "c_global_intensity": [
            "g_mean", "g_std", "g_min", "g_max",
            "g_p1", "g_p5", "g_p10", "g_p25", "g_p50", "g_p75", "g_p90", "g_p95", "g_p99", "g_p99_5",
            "frac_zero", "frac_le5", "frac_255", "head_area_frac",
        ],
        "d_border_background": [
            "bg_mean", "bg_std", "bg_p50", "bg_p75", "bg_p90", "bg_p95", "bg_p99", "bg_max",
            "bg_frac_zero", "bg_frac_1_5", "bg_frac_gt5",
            "bg_hp_std", "bg_hp_mad", "bg_hp_frac_nonzero",
            "lr_border_frac_zero", "tb_border_frac_zero",
            "lr_border_mean", "tb_border_mean", "lr_border_std", "tb_border_std",
            "corner_frac_zero", "corner_mean", "corner_std",
        ],
        "e_thumbnail_32x32": None,  # special array
        "f_noise_compression": [
            "hp_std", "hp_mean_abs", "hp_mad", "hp_p90_abs", "hp_p99_abs", "hp_frac_zero",
            "in_hp_std", "in_hp_mean_abs", "in_hp_mad", "in_hp_p90_abs", "in_hp_frac_zero",
            "in_lap_std", "in_lap_norm",
            "fft_mid_frac", "fft_high_frac", "fft_vhigh_frac",
            "blockiness_h_p7", "blockiness_v_p7", "blockiness_mean_p7",
            "blockiness_h_maxp", "blockiness_v_maxp", "blockiness_maxp",
        ],
    }

    # Diagnostic / ablation probes to pinpoint exact shortcut mechanisms & fixes
    diag_cols = {
        "diag_c_zscore_shape_only": [
            "nz_z_p5", "nz_z_p25", "nz_z_p50", "nz_z_p75", "nz_z_p95", "nz_z_p99",
            "nz_skew", "nz_kurt",
        ],
        "diag_e_thumb_zscore": None,
        "diag_f_interior_sharpness_fft_only": [
            "in_hp_std", "in_hp_mean_abs", "in_hp_mad", "in_hp_p90_abs", "in_hp_frac_zero",
            "in_lap_std", "in_lap_norm",
            "fft_mid_frac", "fft_high_frac", "fft_vhigh_frac",
        ],
        "diag_f_blockiness_only": [
            "blockiness_h_p7", "blockiness_v_p7", "blockiness_mean_p7",
            "blockiness_h_maxp", "blockiness_v_maxp", "blockiness_maxp",
        ],
        "diag_d_bg_noise_value_no_strips": [
            "bg_mean", "bg_std", "bg_p50", "bg_p75", "bg_p90", "bg_p95", "bg_p99", "bg_max",
            "bg_frac_zero", "bg_frac_1_5", "bg_frac_gt5",
            "bg_hp_std", "bg_hp_mad", "bg_hp_frac_nonzero",
        ],
    }

    probe_results = {}
    for pname, cols in probe_cols.items():
        if pname == "e_thumbnail_32x32":
            X_tr, X_te = thumbs[train_mask], thumbs[test_mask]
            n_feat = X_tr.shape[1]
        else:
            X_tr = df.loc[train_mask, cols].values.astype(np.float64)
            X_te = df.loc[test_mask, cols].values.astype(np.float64)
            n_feat = len(cols)
        probe_results[pname] = {"n_features": n_feat, "features": cols if cols else "32x32_flattened"}
        for mkind in ("logreg", "hgb"):
            res = evaluate_probe(X_tr, y_train, groups_train, X_te, y_test, splits, mkind)
            probe_results[pname][mkind] = res
            print(
                f"  {pname:24s} [{mkind:6s}] | "
                f"CV bin bAcc={res['cv']['bin_bal_acc_oof']:.3f} AUC={res['cv']['bin_auroc_oof']:.3f} 4c-F1={res['cv']['macro_f1_4c_oof']:.3f} | "
                f"Test bin bAcc={res['test']['bin_bal_acc']:.3f} AUC={res['test']['bin_auroc']:.3f} 4c-F1={res['test']['macro_f1_4c']:.3f}"
            )

    diag_results = {}
    for pname, cols in diag_cols.items():
        if pname == "diag_e_thumb_zscore":
            X_tr, X_te = thumbs_z[train_mask], thumbs_z[test_mask]
            n_feat = X_tr.shape[1]
        else:
            X_tr = df.loc[train_mask, cols].values.astype(np.float64)
            X_te = df.loc[test_mask, cols].values.astype(np.float64)
            n_feat = len(cols)
        diag_results[pname] = {"n_features": n_feat}
        for mkind in ("logreg", "hgb"):
            res = evaluate_probe(X_tr, y_train, groups_train, X_te, y_test, splits, mkind)
            diag_results[pname][mkind] = res
            print(
                f"  {pname:35s} [{mkind:6s}] | "
                f"CV bin bAcc={res['cv']['bin_bal_acc_oof']:.3f} AUC={res['cv']['bin_auroc_oof']:.3f} 4c-F1={res['cv']['macro_f1_4c_oof']:.3f} | "
                f"Test bin bAcc={res['test']['bin_bal_acc']:.3f} AUC={res['test']['bin_auroc']:.3f} 4c-F1={res['test']['macro_f1_4c']:.3f}"
            )

    # Extra diagnostic: Native 512x512 ONLY subset (removes all upsampled 216x369 / 369x369 images!)
    nat_tr = train_mask & df["is_native_512"].values
    nat_te = test_mask & df["is_native_512"].values
    y_nat_tr = y_all[nat_tr]
    y_nat_te = y_all[nat_te]
    g_nat_tr = df.loc[nat_tr, "group_id"].values
    splits_nat = list(StratifiedGroupKFold(n_splits=5).split(np.zeros(len(y_nat_tr)), y_nat_tr, g_nat_tr))
    native512_probes = {
        "counts": {
            "train": {c: int((df.loc[nat_tr, "label"] == c).sum()) for c in CLASSES},
            "test": {c: int((df.loc[nat_te, "label"] == c).sum()) for c in CLASSES},
        }
    }
    print("Running native-512x512-only diagnostics...")
    for pname in ("b_png_file_size", "c_global_intensity", "d_border_background", "f_noise_compression"):
        cols = probe_cols[pname]
        X_tr = df.loc[nat_tr, cols].values.astype(np.float64)
        X_te = df.loc[nat_te, cols].values.astype(np.float64)
        native512_probes[pname] = {}
        for mkind in ("logreg", "hgb"):
            res = evaluate_probe(X_tr, y_nat_tr, g_nat_tr, X_te, y_nat_te, splits_nat, mkind)
            native512_probes[pname][mkind] = res
            print(
                f"  [native512] {pname:22s} [{mkind:6s}] | "
                f"CV bin bAcc={res['cv']['bin_bal_acc_oof']:.3f} AUC={res['cv']['bin_auroc_oof']:.3f} 4c-F1={res['cv']['macro_f1_4c_oof']:.3f} | "
                f"Test bin bAcc={res['test']['bin_bal_acc']:.3f} AUC={res['test']['bin_auroc']:.3f} 4c-F1={res['test']['macro_f1_4c']:.3f}"
            )

    # Key per-class feature summaries (to explain WHAT drives each probe!)
    key_feats = [
        "file_size_bytes", "g_mean", "g_std", "g_p50", "g_p99", "frac_zero", "frac_le5", "head_area_frac",
        "bg_mean", "bg_std", "bg_frac_zero", "bg_frac_1_5", "bg_hp_std",
        "lr_border_frac_zero", "tb_border_frac_zero", "corner_frac_zero", "corner_mean",
        "hp_std", "hp_mad", "hp_frac_zero", "in_hp_std", "in_hp_mad", "in_hp_frac_zero",
        "in_lap_std", "in_lap_norm", "fft_mid_frac", "fft_high_frac", "fft_vhigh_frac",
        "blockiness_mean_p7", "blockiness_maxp",
    ]
    feature_summary_by_class = {}
    for feat in key_feats:
        feature_summary_by_class[feat] = {
            c: {
                "mean": float(df.loc[df.label == c, feat].mean()),
                "std": float(df.loc[df.label == c, feat].std()),
                "median": float(df.loc[df.label == c, feat].median()),
            }
            for c in CLASSES
        }

    # Feature summary on native 512x512 only
    feature_summary_native512 = {}
    for feat in ["file_size_bytes", "g_mean", "g_std", "bg_frac_zero", "bg_hp_std", "in_hp_std", "in_lap_norm", "fft_high_frac", "fft_vhigh_frac", "blockiness_mean_p7", "blockiness_maxp"]:
        feature_summary_native512[feat] = {
            c: {
                "mean": float(df.loc[(df.label == c) & df.is_native_512, feat].mean()),
                "median": float(df.loc[(df.label == c) & df.is_native_512, feat].median()),
            }
            for c in CLASSES
        }

    # =========================================================================
    # 3. DISTRIBUTION AFTER CLEANING
    # =========================================================================
    dist = {"splits": {}, "imbalance": {}, "train_test_shift": {}, "groups": {}, "sequence_check": {}}

    for sp in ("train", "test", "all"):
        sub = df if sp == "all" else df[df.split == sp]
        ct = pd.crosstab(sub["label"], sub["plane"]).reindex(index=CLASSES, columns=PLANES, fill_value=0)
        class_counts = {c: int(ct.loc[c].sum()) for c in CLASSES}
        plane_counts = {p: int(ct[p].sum()) for p in PLANES}
        n_sp = int(len(sub))
        dist["splits"][sp] = {
            "total": n_sp,
            "class_counts": class_counts,
            "class_pct": {c: round(100.0 * v / n_sp, 2) for c, v in class_counts.items()},
            "plane_counts": plane_counts,
            "plane_pct": {p: round(100.0 * v / n_sp, 2) for p, v in plane_counts.items()},
            "class_x_plane": {
                c: {p: int(ct.loc[c, p]) for p in PLANES} for c in CLASSES
            },
        }
        c_vals = list(class_counts.values())
        t_vals = [class_counts[c] for c in TUMOR_CLASSES]
        cell_vals = ct.values.ravel().tolist()
        dist["imbalance"][sp] = {
            "4class_max_min_ratio": round(max(c_vals) / min(c_vals), 4),
            "4class_max": max(class_counts, key=class_counts.get),
            "4class_min": min(class_counts, key=class_counts.get),
            "3class_tumor_max_min_ratio": round(max(t_vals) / min(t_vals), 4),
            "12cell_max_min_ratio": round(max(cell_vals) / min(cell_vals), 4),
            "12cell_min_value": int(min(cell_vals)),
            "12cell_max_value": int(max(cell_vals)),
        }

    # Train vs test shift tests
    tr_cls = np.array([dist["splits"]["train"]["class_counts"][c] for c in CLASSES])
    te_cls = np.array([dist["splits"]["test"]["class_counts"][c] for c in CLASSES])
    chi2_cls, p_cls, _, _ = stats.chi2_contingency(np.vstack([tr_cls, te_cls]))
    p_tr_cls = tr_cls / tr_cls.sum()
    p_te_cls = te_cls / te_cls.sum()
    tvd_cls = float(0.5 * np.abs(p_tr_cls - p_te_cls).sum())

    tr_pl = np.array([dist["splits"]["train"]["plane_counts"][p] for p in PLANES])
    te_pl = np.array([dist["splits"]["test"]["plane_counts"][p] for p in PLANES])
    chi2_pl, p_pl, _, _ = stats.chi2_contingency(np.vstack([tr_pl, te_pl]))
    p_tr_pl = tr_pl / tr_pl.sum()
    p_te_pl = te_pl / te_pl.sum()
    tvd_pl = float(0.5 * np.abs(p_tr_pl - p_te_pl).sum())

    # 12-cell shift
    tr_12 = np.array([dist["splits"]["train"]["class_x_plane"][c][p] for c in CLASSES for p in PLANES])
    te_12 = np.array([dist["splits"]["test"]["class_x_plane"][c][p] for c in CLASSES for p in PLANES])
    chi2_12, p_12, _, _ = stats.chi2_contingency(np.vstack([tr_12, te_12]))
    tvd_12 = float(0.5 * np.abs(tr_12 / tr_12.sum() - te_12 / te_12.sum()).sum())

    dist["train_test_shift"] = {
        "class_delta_pp": {
            c: round(dist["splits"]["test"]["class_pct"][c] - dist["splits"]["train"]["class_pct"][c], 2)
            for c in CLASSES
        },
        "class_chi2": float(chi2_cls),
        "class_chi2_p": float(p_cls),
        "class_tvd": tvd_cls,
        "plane_delta_pp": {
            p: round(dist["splits"]["test"]["plane_pct"][p] - dist["splits"]["train"]["plane_pct"][p], 2)
            for p in PLANES
        },
        "plane_chi2": float(chi2_pl),
        "plane_chi2_p": float(p_pl),
        "plane_tvd": tvd_pl,
        "class_x_plane_chi2": float(chi2_12),
        "class_x_plane_chi2_p": float(p_12),
        "class_x_plane_tvd": tvd_12,
    }

    # Group analysis
    for sp in ("train", "test"):
        sub = df[df.split == sp]
        vc = sub["group_id"].value_counts()
        size_hist = {int(k): int(v) for k, v in vc.value_counts().sort_index().items()}
        multi_groups = vc[vc > 1]
        imgs_in_multi = int(multi_groups.sum())
        n_multi_label_groups = int((sub.groupby("group_id")["label"].nunique() > 1).sum())
        n_multi_plane_groups = int((sub.groupby("group_id")["plane"].nunique() > 1).sum())

        per_class_grp = {}
        for c in CLASSES:
            sc = sub[sub.label == c]
            cvc = sc["group_id"].value_counts()
            per_class_grp[c] = {
                "images": int(len(sc)),
                "groups": int(len(cvc)),
                "singletons": int((cvc == 1).sum()),
                "multi_image_groups": int((cvc > 1).sum()),
                "images_in_multi_groups": int(cvc[cvc > 1].sum()),
                "max_group_size": int(cvc.max()),
                "effective_ratio_groups_per_img": round(len(cvc) / len(sc), 4),
            }

        dist["groups"][sp] = {
            "total_images": int(len(sub)),
            "unique_groups": int(len(vc)),
            "singletons": int((vc == 1).sum()),
            "singleton_pct_of_groups": round(100.0 * (vc == 1).sum() / len(vc), 2),
            "multi_image_groups": int(len(multi_groups)),
            "images_in_multi_groups": imgs_in_multi,
            "images_in_multi_groups_pct": round(100.0 * imgs_in_multi / len(sub), 2),
            "max_group_size": int(vc.max()),
            "size_histogram": size_hist,
            "groups_spanning_multiple_labels": n_multi_label_groups,
            "groups_spanning_multiple_planes": n_multi_plane_groups,
            "by_class": per_class_grp,
        }

    # Verify zero cross-split group IDs
    cross_split_groups = set(df.loc[train_mask, "group_id"]) & set(df.loc[test_mask, "group_id"])
    dist["groups"]["cross_split_shared_group_ids"] = len(cross_split_groups)
    dist["sequence_check"] = {
        sp: df.loc[df.split == sp, "sequence_check"].value_counts().to_dict()
        for sp in ("train", "test")
    }
    dist["orig_size_composition"] = {
        c: {
            "native_512_count": int(((df.label == c) & df.is_native_512).sum()),
            "native_512_pct": round(100.0 * ((df.label == c) & df.is_native_512).mean() / (df.label == c).mean(), 2),
            "non_512_count": int(((df.label == c) & (~df.is_native_512)).sum()),
        }
        for c in CLASSES
    }

    # =========================================================================
    # 4. MEAN IMAGES & VISUAL CHECKS
    # =========================================================================
    for c in CLASSES:
        mean_by_class[c] /= count_by_class[c]
    for k in list(mean_by_class_plane.keys()):
        mean_by_class_plane[k] /= count_by_class_plane[k]
    for k in list(mean_by_split_class.keys()):
        mean_by_split_class[k] /= count_by_split_class[k]

    # Quantify pairwise correlations and L1 differences between mean images!
    tumor_mean_all = sum(
        mean_by_class[c] * count_by_class[c] for c in TUMOR_CLASSES
    ) / sum(count_by_class[c] for c in TUMOR_CLASSES)

    mean_img_metrics = {"overall_vs_tumor_pooled": {}, "pairwise_corr": {}, "by_plane_notumor_vs_tumor": {}}
    for c in CLASSES:
        m = mean_by_class[c]
        diff = m - tumor_mean_all
        mean_img_metrics["overall_vs_tumor_pooled"][c] = {
            "mean_intensity": float(m.mean()),
            "max_intensity": float(m.max()),
            "mean_abs_diff_vs_tumor_pool": float(np.abs(diff).mean()),
            "signed_diff_vs_tumor_pool": float(diff.mean()),
            "corr_with_tumor_pool": float(np.corrcoef(m.ravel(), tumor_mean_all.ravel())[0, 1]),
            "border_8px_mean": float(
                np.concatenate([m[:8, :].ravel(), m[-8:, :].ravel(), m[:, :8].ravel(), m[:, -8:].ravel()]).mean()
            ),
        }
    for c1 in CLASSES:
        mean_img_metrics["pairwise_corr"][c1] = {}
        for c2 in CLASSES:
            mean_img_metrics["pairwise_corr"][c1][c2] = round(
                float(np.corrcoef(mean_by_class[c1].ravel(), mean_by_class[c2].ravel())[0, 1]), 4
            )
    for p in PLANES:
        tum_p = sum(
            mean_by_class_plane[(c, p)] * count_by_class_plane[(c, p)] for c in TUMOR_CLASSES
        ) / sum(count_by_class_plane[(c, p)] for c in TUMOR_CLASSES)
        nt_p = mean_by_class_plane[("no_tumor", p)]
        mean_img_metrics["by_plane_notumor_vs_tumor"][p] = {
            "no_tumor_mean": float(nt_p.mean()),
            "tumor_mean": float(tum_p.mean()),
            "mean_abs_diff": float(np.abs(nt_p - tum_p).mean()),
            "signed_diff": float((nt_p - tum_p).mean()),
            "corr": float(np.corrcoef(nt_p.ravel(), tum_p.ravel())[0, 1]),
        }

    # --- Figure 1: 4 random images per class after cleaning ---
    rng = np.random.default_rng(SEED)
    sampled_records = {}
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 14.0), dpi=140)
    for row_i, c in enumerate(CLASSES):
        sub = df[(df.split == "train") & (df.label == c)].reset_index(drop=True)
        chosen_idx = rng.choice(len(sub), size=4, replace=False)
        sampled_records[c] = []
        for col_i, ci in enumerate(chosen_idx):
            rec = sub.iloc[ci]
            sampled_records[c].append(rec["filename"])
            with Image.open(DATA_DIR / rec["image_path"]) as im:
                arr = np.asarray(im)
            ax = axes[row_i, col_i]
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            short_name = rec["filename"].replace("brisc2025_", "").replace(".png", "")
            ax.set_title(
                f"{short_name}\n{rec['plane']} | orig {rec['orig_width']}x{rec['orig_height']} | "
                f"{rec['file_size_bytes']/1024:.0f} KB",
                fontsize=8.5,
            )
            if col_i == 0:
                ax.set_ylabel(c, fontsize=12, fontweight="bold")
    fig.suptitle(
        "Cleaned Dataset (data_clean/train): 4 Random Images per Class (512x512 L PNG, seed=42)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(FIG_DIR / "10_sample_grid.png")
    plt.close(fig)

    # --- Figure 2: Mean image per class + difference vs tumor mean ---
    vmax_mean = max(float(mean_by_class[c].max()) for c in CLASSES)
    diffs = {c: mean_by_class[c] - tumor_mean_all for c in CLASSES}
    vmax_diff = max(float(np.abs(diffs[c]).max()) for c in CLASSES)

    fig, axes = plt.subplots(2, 4, figsize=(15.0, 8.2), dpi=140)
    for i, c in enumerate(CLASSES):
        ax0 = axes[0, i]
        im0 = ax0.imshow(mean_by_class[c], cmap="gray", vmin=0, vmax=vmax_mean)
        ax0.set_title(
            f"{c} (n={count_by_class[c]})\nmean={mean_by_class[c].mean():.1f}, max={mean_by_class[c].max():.1f}",
            fontsize=10,
            fontweight="bold" if c == "no_tumor" else "normal",
        )
        ax0.set_xticks([])
        ax0.set_yticks([])

        ax1 = axes[1, i]
        im1 = ax1.imshow(diffs[c], cmap="RdBu_r", vmin=-vmax_diff, vmax=vmax_diff)
        ax1.set_title(
            f"{c} - tumor_mean\nMAE={np.abs(diffs[c]).mean():.1f}, r={mean_img_metrics['overall_vs_tumor_pooled'][c]['corr_with_tumor_pool']:.3f}",
            fontsize=9.5,
        )
        ax1.set_xticks([])
        ax1.set_yticks([])

    axes[0, 0].set_ylabel("Mean Image\n(shared 0..max scale)", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Difference vs\nPooled Tumor Mean", fontsize=10, fontweight="bold")
    fig.colorbar(im0, ax=axes[0, :], fraction=0.015, pad=0.02, label="Intensity (0-255)")
    fig.colorbar(im1, ax=axes[1, :], fraction=0.015, pad=0.02, label="Diff (class - tumor)")
    fig.suptitle(
        "Mean Image per Class Across All Cleaned Images (N=5,642) & Difference vs Pooled Tumor Mean",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(FIG_DIR / "10_mean_images.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Mean image per class x plane (controls for plane imbalance) ---
    vmax_cp = max(float(m.max()) for m in mean_by_class_plane.values())
    fig, axes = plt.subplots(4, 3, figsize=(11.0, 14.0), dpi=140)
    for r_i, c in enumerate(CLASSES):
        for c_i, p in enumerate(PLANES):
            ax = axes[r_i, c_i]
            m = mean_by_class_plane[(c, p)]
            im_cp = ax.imshow(m, cmap="gray", vmin=0, vmax=vmax_cp)
            ax.set_title(
                f"{c} | {p} (n={count_by_class_plane[(c, p)]}, mean={m.mean():.1f})",
                fontsize=9.5,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if c_i == 0:
                ax.set_ylabel(c, fontsize=11, fontweight="bold")
    fig.colorbar(im_cp, ax=axes[:, :], fraction=0.018, pad=0.02, label="Intensity (0-255)")
    fig.suptitle(
        "Mean Image per Class x Plane (Shared Intensity Scale; Controls for Plane Imbalance)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.savefig(FIG_DIR / "10_mean_images_by_plane.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Shortcut probes comparison chart ---
    probe_order = [
        ("a_metadata_orig_size", "a) Metadata\n(orig W,H)\n[FORBIDDEN]"),
        ("b_png_file_size", "b) PNG File\nSize (bytes)"),
        ("c_global_intensity", "c) Global\nIntensity\n[mixed]"),
        ("d_border_background", "d) Border /\nBackground\nOnly"),
        ("e_thumbnail_32x32", "e) 32x32\nThumbnail\n[mixed]"),
        ("f_noise_compression", "f) Noise /\nCompression\nFingerprint"),
    ]
    x = np.arange(len(probe_order))
    w = 0.20

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.6), dpi=140)
    metric_specs = [
        ("Binary: Tumor vs No-Tumor\nBalanced Accuracy", "bin_bal_acc_oof", "bin_bal_acc", 0.50),
        ("Binary: Tumor vs No-Tumor\nAUROC", "bin_auroc_oof", "bin_auroc", 0.50),
        ("4-Class Classification\nMacro-F1", "macro_f1_4c_oof", "macro_f1_4c", 0.25),
    ]
    colors = ["#4c78a8", "#9ecae9", "#e45756", "#ff9d9a"]
    labels = ["LogReg (5-fold CV)", "LogReg (Test)", "HGB (5-fold CV)", "HGB (Test)"]

    for ax, (title, cv_key, te_key, chance) in zip(axes, metric_specs):
        vals = [
            [probe_results[k]["logreg"]["cv"][cv_key] for k, _ in probe_order],
            [probe_results[k]["logreg"]["test"][te_key] for k, _ in probe_order],
            [probe_results[k]["hgb"]["cv"][cv_key] for k, _ in probe_order],
            [probe_results[k]["hgb"]["test"][te_key] for k, _ in probe_order],
        ]
        for j in range(4):
            bars = ax.bar(x + (j - 1.5) * w, vals[j], width=w, color=colors[j], label=labels[j], edgecolor="black", linewidth=0.4)
            for b, v in zip(bars, vals[j]):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
        ax.axhline(chance, color="gray", linestyle="--", linewidth=1.2, label=f"Chance ({chance:.2f})")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in probe_order], fontsize=8.5)
        ax.set_ylim(0.0, 1.12)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    fig.suptitle(
        "Post-Cleaning Shortcut Probes on data_clean/ (StratifiedGroupKFold-5 CV & Test)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "10_shortcut_probes.png")
    plt.close(fig)

    # --- Figure 5: Residual shortcut mechanisms (file size, bg zero, sharpness/FFT, distributions) ---
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=140)
    cls_colors = {"glioma": "#4c78a8", "meningioma": "#f58518", "pituitary": "#54a24b", "no_tumor": "#e45756"}

    # Panel A: PNG file size distribution per class
    ax = axes[0, 0]
    for c in CLASSES:
        vals_kb = df.loc[df.label == c, "file_size_bytes"].values / 1024.0
        ax.hist(vals_kb, bins=40, density=True, alpha=0.45, color=cls_colors[c], label=f"{c} (med={np.median(vals_kb):.0f} KB)", histtype="stepfilled", edgecolor=cls_colors[c], linewidth=1.2)
    ax.set_title("PNG File Size Distribution per Class (512x512 L)", fontsize=11, fontweight="bold")
    ax.set_xlabel("File Size (KB)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel B: High-frequency FFT energy fraction vs Interior High-Pass Std (scatter sample)
    ax = axes[0, 1]
    for c in CLASSES:
        sub = df[df.label == c]
        ax.scatter(
            sub["in_hp_std"],
            sub["fft_high_frac"] * 100.0,
            s=8,
            alpha=0.35,
            color=cls_colors[c],
            label=c,
        )
    ax.set_title("Noise / Upsampling Blur Fingerprint (Interior HP Std vs High-Freq FFT)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Interior Head High-Pass Residual Std (px - med3)")
    ax.set_ylabel("High-Freq FFT Energy (0.25-0.38 cyc/px, %)")
    ax.set_xlim(0, np.percentile(df["in_hp_std"], 99.5))
    ax.set_ylim(0, np.percentile(df["fft_high_frac"] * 100.0, 99.5))
    ax.legend(fontsize=8.5, markerscale=2.5)
    ax.grid(alpha=0.25)

    # Panel C: Background exact-zero fraction & background noise per class (boxplots)
    ax = axes[1, 0]
    bp_data = [df.loc[df.label == c, "bg_frac_zero"].values for c in CLASSES]
    bp = ax.boxplot(bp_data, tick_labels=CLASSES, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], CLASSES):
        patch.set_facecolor(cls_colors[c])
        patch.set_alpha(0.65)
    ax.set_title("Exterior Background Exact-Zero Pixel Fraction (Outside Head Mask)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Fraction of Exterior Background Pixels == 0")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Train vs Test Class x Plane proportions after cleaning
    ax = axes[1, 1]
    cell_labels = [f"{c[:2]}-{p[:2]}" for c in CLASSES for p in PLANES]
    tr_shares = [100.0 * dist["splits"]["train"]["class_x_plane"][c][p] / dist["splits"]["train"]["total"] for c in CLASSES for p in PLANES]
    te_shares = [100.0 * dist["splits"]["test"]["class_x_plane"][c][p] / dist["splits"]["test"]["total"] for c in CLASSES for p in PLANES]
    cx = np.arange(len(cell_labels))
    ax.bar(cx - 0.19, tr_shares, width=0.38, color="#4c78a8", label=f"Train (N={dist['splits']['train']['total']})")
    ax.bar(cx + 0.19, te_shares, width=0.38, color="#e45756", label=f"Test (N={dist['splits']['test']['total']})")
    ax.set_xticks(cx)
    ax.set_xticklabels(cell_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("Share of Split (%)")
    ax.set_title("Post-Cleaning Train vs Test Distribution (Class x Plane)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Residual Source Fingerprints & Post-Cleaning Class/Plane Distribution",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "10_residual_fingerprints_and_dist.png")
    plt.close(fig)

    # Save full JSON
    report = {
        "meta": {
            "script": "src/eda/10_eda_clean.py",
            "data_dir": str(DATA_DIR),
            "seed": SEED,
            "hgb_highdim_note": "For >100-feature thumbnail probes, HGB runs on in-fold StandardScaler + PCA(n_components=64); LogReg runs on all 1,024 raw pixels.",
            "runtime_sec": round(time.time() - t0, 2),
            "sampled_grid_files": sampled_records,
        },
        "uniformity": uniformity,
        "shortcut_probes": probe_results,
        "diagnostic_probes": diag_results,
        "native512_probes": native512_probes,
        "feature_summary_by_class": feature_summary_by_class,
        "feature_summary_native512": feature_summary_native512,
        "distribution": dist,
        "mean_image_metrics": mean_img_metrics,
    }
    json_path = OUT_DIR / "10_eda_clean.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {json_path} and 5 PNG figures in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
