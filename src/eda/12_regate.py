"""Step 12: Post-mitigation re-gate on data_preproc/ and src/data.py training view.

Read-only w.r.t. src/, data_clean/, data_preproc/, and prior reports.
Run compute stage with the project venv (has cv2, torch, sklearn, scipy):
    .\\.venv\\Scripts\\python -u src/eda/12_regate.py
Then render figures with system Python (has matplotlib):
    python -I src/eda/12_regate.py --plot-only
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import types
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft as sp_fft, ndimage, stats

ROOT = Path(__file__).resolve().parents[2]
DATA_CLEAN = ROOT / "data_clean"
DATA_PREPROC = ROOT / "data_preproc"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
PLOT_CACHE_DEFAULT = OUT_DIR / "12_plot_cache.npz"  # path was machine-local, now relative
LO, HI = -3.0, 4.0


def _import_step10():
    """Import reusable functions from src/eda/10_eda_clean.py (even when matplotlib is absent in .venv)."""
    eda_dir = str(ROOT / "src" / "eda")
    if eda_dir not in sys.path:
        sys.path.insert(0, eda_dir)
    stubbed = False
    if "matplotlib" not in sys.modules:
        try:
            import matplotlib  # noqa: F401
        except ModuleNotFoundError:
            stubbed = True
            mpl = types.ModuleType("matplotlib")
            mpl.use = lambda *a, **kw: None
            pyplot = types.ModuleType("matplotlib.pyplot")
            mpl.pyplot = pyplot
            sys.modules["matplotlib"] = mpl
            sys.modules["matplotlib.pyplot"] = pyplot
    import importlib

    mod = importlib.import_module("10_eda_clean")
    if stubbed:
        sys.modules.pop("matplotlib", None)
        sys.modules.pop("matplotlib.pyplot", None)
    return mod


def _quantize_like_dump(x: np.ndarray) -> np.ndarray:
    """Exact uint8 quantization used by src/dump_preprocessed.py (exact 0 only outside head)."""
    q = np.where(x != 0, 1.0 + np.clip((x - LO) / (HI - LO), 0.0, 1.0) * 254.0, 0.0)
    q = np.where((x == 0) & (q == 0), 0.0, np.maximum(q, 1.0))
    return np.round(q).astype(np.uint8)


def _extract_image_features(
    arr: np.ndarray,
    m_mid: np.ndarray,
    m_high: np.ndarray,
    m_vhigh: np.ndarray,
    fast_fill_holes,
    compute_blockiness,
    include_thumb: bool = True,
    float_x: np.ndarray | None = None,
) -> tuple[dict, np.ndarray | None, dict | None]:
    """Compute exact Step-10 features (Probes c, d, e, f) on a 512x512 uint8 image using fast OpenCV filters."""
    import cv2

    arr_f = arr.astype(np.float32)
    # Match GaussianBlur(sigma=2) and exact 3x3 median (verified 0-diff vs PIL MedianFilter(3))
    blur = cv2.GaussianBlur(arr_f, (0, 0), 2.0)
    med3 = cv2.medianBlur(arr, 3).astype(np.float32)

    # Exact preproc head mask (dump_preprocessed maps outside head = 0, inside = 1..255)
    preproc_hm = arr > 0
    preproc_head_frac = float(preproc_hm.mean())

    # Step-10 head mask, dilated bg mask, eroded interior mask
    thr = max(10.0, 0.06 * float(np.percentile(blur, 99.5)))
    fg_raw = blur > thr
    fg_low = int(fg_raw.mean() < 0.01)
    head_mask = fast_fill_holes(fg_raw)
    head_area_frac = float(head_mask.mean())

    hm_u8 = head_mask.astype(np.uint8)
    head_dil = ndimage.maximum_filter1d(
        ndimage.maximum_filter1d(hm_u8, 9, axis=0, mode="constant", cval=0),
        9,
        axis=1,
        mode="constant",
        cval=0,
    ).astype(bool)
    bg_mask = ~head_dil
    bg_fallback = 0
    if int(bg_mask.sum()) < 64:
        bg_fallback = 1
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
    ero_fallback = 0
    if int(head_ero.sum()) < 256:
        ero_fallback = 1
        head_ero = head_mask if int(head_mask.sum()) >= 64 else np.ones((512, 512), dtype=bool)

    # Probe (c) global intensity
    pcts = np.percentile(arr_f, [1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5])
    g_mean = float(arr_f.mean())
    g_std = float(arr_f.std())
    g_min = float(arr_f.min())
    g_max = float(arr_f.max())
    frac_zero = float((arr == 0).mean())
    frac_le5 = float((arr <= 5).mean())
    frac_255 = float((arr == 255).mean())

    # High-pass residual
    hp = arr_f - med3
    hp_abs = np.abs(hp)

    # Probe (d) border/background only (exact 23 features from Step 10)
    bg_vals = arr_f[bg_mask]
    bg_u8 = arr[bg_mask]
    bg_pcts = np.percentile(bg_vals, [50, 75, 90, 95, 99])
    bg_hp = hp[bg_mask]
    bg_hp_abs = hp_abs[bg_mask]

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

    # Strict outside-preproc-mask pixels (arr == 0) check
    strict_bg = ~preproc_hm
    strict_bg_count = int(strict_bg.sum())
    strict_bg_mean = float(arr_f[strict_bg].mean()) if strict_bg_count > 0 else 0.0
    strict_bg_std = float(arr_f[strict_bg].std()) if strict_bg_count > 0 else 0.0

    # Probe (e) 32x32 thumbnail
    th = arr_f.reshape(32, 16, 32, 16).mean(axis=(1, 3)).ravel() if include_thumb else None

    # Probe (f) noise/compression fingerprint (exact 22 features from Step 10)
    in_hp = hp[head_ero]
    in_hp_abs = hp_abs[head_ero]
    in_vals = arr_f[head_ero]
    in_std = float(in_vals.std()) + 1e-6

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

    spec = np.abs(sp_fft.rfft2(arr_f - g_mean)) ** 2
    spec[0, 0] = 0.0
    tot_e = float(spec.sum()) + 1e-12
    fft_mid_frac = float(spec[m_mid].sum() / tot_e)
    fft_high_frac = float(spec[m_high].sum() / tot_e)
    fft_vhigh_frac = float(spec[m_vhigh].sum() / tot_e)

    blk = compute_blockiness(arr_f)

    row = {
        "preproc_head_frac": preproc_head_frac,
        "fg_low": fg_low,
        "bg_fallback": bg_fallback,
        "ero_fallback": ero_fallback,
        "strict_bg_count": strict_bg_count,
        "strict_bg_mean": strict_bg_mean,
        "strict_bg_std": strict_bg_std,
        # Probe (c)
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
        # Probe (d)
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
        # Probe (f)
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

    # Optional float32 tensor Probe (f) check (exact unquantized network input!)
    f_float = None
    if float_x is not None:
        xf = float_x.astype(np.float32)
        f_med3 = cv2.medianBlur(xf, 3)
        f_hp = xf - f_med3
        f_hp_abs = np.abs(f_hp)
        f_in_hp = f_hp[head_ero]
        f_in_hp_abs = f_hp_abs[head_ero]
        f_in_std = float(xf[head_ero].std()) + 1e-6
        f_lap = (
            4.0 * xf[1:-1, 1:-1]
            - xf[:-2, 1:-1]
            - xf[2:, 1:-1]
            - xf[1:-1, :-2]
            - xf[1:-1, 2:]
        )
        f_in_lap = f_lap[head_ero[1:-1, 1:-1]]
        f_in_lap_std = float(f_in_lap.std()) if len(f_in_lap) > 0 else 0.0
        f_spec = np.abs(sp_fft.rfft2(xf - float(xf.mean()))) ** 2
        f_spec[0, 0] = 0.0
        f_tot_e = float(f_spec.sum()) + 1e-12
        f_blk = compute_blockiness(xf)
        f_float = {
            "hp_std": float(f_hp.std()),
            "hp_mean_abs": float(f_hp_abs.mean()),
            "hp_mad": float(np.median(f_hp_abs)),
            "hp_p90_abs": float(np.percentile(f_hp_abs, 90)),
            "hp_p99_abs": float(np.percentile(f_hp_abs, 99)),
            "hp_frac_zero": float((f_hp_abs < 1e-6).mean()),
            "in_hp_std": float(f_in_hp.std()),
            "in_hp_mean_abs": float(f_in_hp_abs.mean()),
            "in_hp_mad": float(np.median(f_in_hp_abs)),
            "in_hp_p90_abs": float(np.percentile(f_in_hp_abs, 90)),
            "in_hp_frac_zero": float((f_in_hp_abs < 1e-6).mean()),
            "in_lap_std": f_in_lap_std,
            "in_lap_norm": f_in_lap_std / f_in_std,
            "fft_mid_frac": float(f_spec[m_mid].sum() / f_tot_e),
            "fft_high_frac": float(f_spec[m_high].sum() / f_tot_e),
            "fft_vhigh_frac": float(f_spec[m_vhigh].sum() / f_tot_e),
            **f_blk,
        }

    return row, th, f_float


def _worker_scan_preproc(records: list[tuple]) -> dict:
    """Worker: scan data_preproc PNGs and extract all features + mean images."""
    s10 = _import_step10()
    m_mid, m_high, m_vhigh = s10.make_radial_fft_masks(512)
    CLASSES = s10.CLASSES
    PLANES = s10.PLANES

    img_ihdr_counter = Counter()
    img_ancillary_counter = Counter()
    img_pil_mode_counter = Counter()
    img_pil_size_counter = Counter()

    mean_by_class = {c: np.zeros((512, 512), dtype=np.float64) for c in CLASSES}
    count_by_class = Counter()
    mean_by_class_plane = {(c, p): np.zeros((512, 512), dtype=np.float64) for c in CLASSES for p in PLANES}
    count_by_class_plane = Counter()

    n_chunk = len(records)
    feat_rows = []
    thumbs = np.zeros((n_chunk, 1024), dtype=np.float32)

    for local_idx, rec in enumerate(records):
        idx, filename, split, label, plane, image_path, image_path_preproc, group_id, orig_w, orig_h = rec
        p = DATA_PREPROC / image_path_preproc
        raw = p.read_bytes()
        fsize = len(raw)

        pinfo = s10.parse_png_chunks(raw)
        ih = pinfo["ihdr"]
        img_ihdr_counter[(ih["width"], ih["height"], ih["bit_depth"], ih["color_type"])] += 1
        for ac in pinfo["ancillary_chunks"]:
            img_ancillary_counter[ac] += 1

        with Image.open(io.BytesIO(raw)) as im:
            img_pil_mode_counter[im.mode] += 1
            img_pil_size_counter[im.size] += 1
            arr = np.asarray(im, dtype=np.uint8)

        arr_f = arr.astype(np.float32)
        mean_by_class[label] += arr_f
        count_by_class[label] += 1
        mean_by_class_plane[(label, plane)] += arr_f
        count_by_class_plane[(label, plane)] += 1

        row, th, _ = _extract_image_features(
            arr, m_mid, m_high, m_vhigh, s10._fast_fill_holes, s10.compute_blockiness, include_thumb=True
        )
        thumbs[local_idx] = th
        feat_rows.append(
            {
                "idx": idx,
                "filename": filename,
                "split": split,
                "label": label,
                "plane": plane,
                "image_path": image_path,
                "image_path_preproc": image_path_preproc,
                "group_id": group_id,
                "orig_width": orig_w,
                "orig_height": orig_h,
                "file_size_bytes": fsize,
                **row,
            }
        )

    return {
        "feat_rows": feat_rows,
        "thumbs": thumbs,
        "img_ihdr_counter": img_ihdr_counter,
        "img_ancillary_counter": img_ancillary_counter,
        "img_pil_mode_counter": img_pil_mode_counter,
        "img_pil_size_counter": img_pil_size_counter,
        "mean_by_class": mean_by_class,
        "count_by_class": count_by_class,
        "mean_by_class_plane": mean_by_class_plane,
        "count_by_class_plane": count_by_class_plane,
    }


def _worker_scan_train_view(args_tuple: tuple) -> dict:
    """Worker: apply ONE random draw of src/data.py augment() -> preprocess_array(ref) per image."""
    records, ref_path, base_seed = args_tuple
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from data import augment, preprocess_array

    s10 = _import_step10()
    m_mid, m_high, m_vhigh = s10.make_radial_fft_masks(512)
    CLASSES = s10.CLASSES

    ref = np.load(ref_path)
    dummy_mask = np.zeros((512, 512), dtype=np.uint8)

    mean_by_class = {c: np.zeros((512, 512), dtype=np.float64) for c in CLASSES}
    count_by_class = Counter()
    feat_rows = []
    float_f_rows = []

    for rec in records:
        idx, filename, split, label, plane, image_path, image_path_preproc, group_id, orig_w, orig_h = rec
        with Image.open(DATA_CLEAN / image_path) as im:
            raw_u8 = np.asarray(im.convert("L"), dtype=np.uint8)

        # Deterministic per-image RNG stream for exact reproducibility
        rng = np.random.default_rng(base_seed + int(idx))
        aug_u8, _ = augment(np.ascontiguousarray(raw_u8), dummy_mask, rng)
        x_f32 = preprocess_array(aug_u8, ref)
        q_u8 = _quantize_like_dump(x_f32)

        mean_by_class[label] += q_u8.astype(np.float32)
        count_by_class[label] += 1

        row, _, f_float = _extract_image_features(
            q_u8,
            m_mid,
            m_high,
            m_vhigh,
            s10._fast_fill_holes,
            s10.compute_blockiness,
            include_thumb=False,
            float_x=x_f32,
        )
        feat_rows.append(
            {
                "idx": idx,
                "filename": filename,
                "split": split,
                "label": label,
                "plane": plane,
                "group_id": group_id,
                **row,
            }
        )
        float_f_rows.append(f_float)

    return {
        "feat_rows": feat_rows,
        "float_f_rows": float_f_rows,
        "mean_by_class": mean_by_class,
        "count_by_class": count_by_class,
    }


def _worker_run_probe(job: tuple) -> tuple[str, str, dict]:
    """Run one (probe_name, model_kind) evaluation in a worker process."""
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    name, mkind, X_tr, y_tr, g_tr, X_te, y_te, splits = job
    s10 = _import_step10()
    res = s10.evaluate_probe(X_tr, y_tr, g_tr, X_te, y_te, splits, mkind)
    return name, mkind, res


def _run_compute(plot_cache_path: Path):
    t0 = time.time()
    s10 = _import_step10()
    CLASSES = s10.CLASSES
    TUMOR_CLASSES = s10.TUMOR_CLASSES
    PLANES = s10.PLANES
    SEED = s10.SEED

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(DATA_PREPROC / "manifest_preproc.csv", keep_default_na=False)
    man_clean = pd.read_csv(DATA_CLEAN / "manifest_clean.csv", keep_default_na=False)
    assert len(man) == len(man_clean) and (man["filename"] == man_clean["filename"]).all(), (
        "manifest_preproc.csv row order differs from manifest_clean.csv!"
    )
    n_total = len(man)
    print(f"Loaded manifest_preproc.csv: {n_total} rows (exact alignment with manifest_clean.csv)")

    # Locate cached train-only reference CDF used by data_preproc
    ref_files = sorted((DATA_PREPROC / "_cache").glob("refcdf_*.npy"))
    assert len(ref_files) == 1, f"Expected 1 cached refcdf in data_preproc/_cache, found {ref_files}"
    ref_path = str(ref_files[0])
    print(f"Using cached train-only reference CDF: {ref_files[0].name}")

    records = [
        (
            i,
            r.filename,
            r.split,
            r.label,
            r.plane,
            r.image_path,
            r.image_path_preproc,
            r.group_id,
            int(r.orig_width),
            int(r.orig_height),
        )
        for i, r in enumerate(man.itertuples(index=False))
    ]

    n_workers = min(8, max(1, (os.cpu_count() or 4) // 2))
    chunk_size = (n_total + n_workers - 1) // n_workers
    chunks = [records[i : i + chunk_size] for i in range(0, n_total, chunk_size)]

    # --- Pass 1: Deterministic data_preproc ---
    t1 = time.time()
    print(f"[Pass 1/2] Scanning {n_total} data_preproc PNGs across {len(chunks)} workers...")
    pre_rows = []
    thumb_parts = []
    img_ihdr_counter = Counter()
    img_ancillary_counter = Counter()
    img_pil_mode_counter = Counter()
    img_pil_size_counter = Counter()
    mean_pre_class = {c: np.zeros((512, 512), dtype=np.float64) for c in CLASSES}
    cnt_pre_class = Counter()
    mean_pre_cp = {(c, p): np.zeros((512, 512), dtype=np.float64) for c in CLASSES for p in PLANES}
    cnt_pre_cp = Counter()

    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        for part in ex.map(_worker_scan_preproc, chunks):
            pre_rows.extend(part["feat_rows"])
            thumb_parts.append(part["thumbs"])
            img_ihdr_counter += part["img_ihdr_counter"]
            img_ancillary_counter += part["img_ancillary_counter"]
            img_pil_mode_counter += part["img_pil_mode_counter"]
            img_pil_size_counter += part["img_pil_size_counter"]
            for c in CLASSES:
                mean_pre_class[c] += part["mean_by_class"][c]
            cnt_pre_class += part["count_by_class"]
            for k in mean_pre_cp:
                mean_pre_cp[k] += part["mean_by_class_plane"][k]
            cnt_pre_cp += part["count_by_class_plane"]

    df_pre = pd.DataFrame(pre_rows)
    thumbs_pre = np.vstack(thumb_parts)
    print(f"  Pass 1 done in {time.time() - t1:.1f}s")

    # --- Pass 2: Training view (1 random draw of augment -> preprocess_array per image) ---
    t2 = time.time()
    print(f"[Pass 2/2] Generating + scanning training view (seed={SEED}+idx) across {len(chunks)} workers...")
    tv_rows = []
    tv_float_f_rows = []
    mean_tv_class = {c: np.zeros((512, 512), dtype=np.float64) for c in CLASSES}
    cnt_tv_class = Counter()

    tv_args = [(ch, ref_path, SEED) for ch in chunks]
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        for part in ex.map(_worker_scan_train_view, tv_args):
            tv_rows.extend(part["feat_rows"])
            tv_float_f_rows.extend(part["float_f_rows"])
            for c in CLASSES:
                mean_tv_class[c] += part["mean_by_class"][c]
            cnt_tv_class += part["count_by_class"]

    df_tv = pd.DataFrame(tv_rows)
    df_tv_float_f = pd.DataFrame(tv_float_f_rows)
    print(f"  Pass 2 done in {time.time() - t2:.1f}s")

    # =========================================================================
    # EXACT STEP-10 FOLDS & PROBE FEATURE SETS
    # =========================================================================
    from sklearn.model_selection import StratifiedGroupKFold

    train_mask = (df_pre["split"] == "train").values
    test_mask = (df_pre["split"] == "test").values
    class_to_id = {c: i for i, c in enumerate(CLASSES)}
    y_all = df_pre["label"].map(class_to_id).values
    y_train = y_all[train_mask]
    y_test = y_all[test_mask]
    groups_train = df_pre.loc[train_mask, "group_id"].values

    sgkf = StratifiedGroupKFold(n_splits=5)  # exact match to 10_eda_clean.py (shuffle=False)
    splits = list(sgkf.split(np.zeros(len(y_train)), y_train, groups_train))
    for fi, (tr_i, va_i) in enumerate(splits):
        assert not (set(groups_train[tr_i]) & set(groups_train[va_i])), f"Group leak in fold {fi}"

    cols_b = ["file_size_bytes"]
    cols_c = [
        "g_mean", "g_std", "g_min", "g_max",
        "g_p1", "g_p5", "g_p10", "g_p25", "g_p50", "g_p75", "g_p90", "g_p95", "g_p99", "g_p99_5",
        "frac_zero", "frac_le5", "frac_255", "head_area_frac",
    ]
    cols_d = [
        "bg_mean", "bg_std", "bg_p50", "bg_p75", "bg_p90", "bg_p95", "bg_p99", "bg_max",
        "bg_frac_zero", "bg_frac_1_5", "bg_frac_gt5",
        "bg_hp_std", "bg_hp_mad", "bg_hp_frac_nonzero",
        "lr_border_frac_zero", "tb_border_frac_zero",
        "lr_border_mean", "tb_border_mean", "lr_border_std", "tb_border_std",
        "corner_frac_zero", "corner_mean", "corner_std",
    ]
    cols_d_no_strips = [
        "bg_mean", "bg_std", "bg_p50", "bg_p75", "bg_p90", "bg_p95", "bg_p99", "bg_max",
        "bg_frac_zero", "bg_frac_1_5", "bg_frac_gt5",
        "bg_hp_std", "bg_hp_mad", "bg_hp_frac_nonzero",
    ]
    cols_f = [
        "hp_std", "hp_mean_abs", "hp_mad", "hp_p90_abs", "hp_p99_abs", "hp_frac_zero",
        "in_hp_std", "in_hp_mean_abs", "in_hp_mad", "in_hp_p90_abs", "in_hp_frac_zero",
        "in_lap_std", "in_lap_norm",
        "fft_mid_frac", "fft_high_frac", "fft_vhigh_frac",
        "blockiness_h_p7", "blockiness_v_p7", "blockiness_mean_p7",
        "blockiness_h_maxp", "blockiness_v_maxp", "blockiness_maxp",
    ]
    cols_f_interior_fft = [
        "in_hp_std", "in_hp_mean_abs", "in_hp_mad", "in_hp_p90_abs", "in_hp_frac_zero",
        "in_lap_std", "in_lap_norm",
        "fft_mid_frac", "fft_high_frac", "fft_vhigh_frac",
    ]
    cols_f_blockiness = [
        "blockiness_h_p7", "blockiness_v_p7", "blockiness_mean_p7",
        "blockiness_h_maxp", "blockiness_v_maxp", "blockiness_maxp",
    ]

    probe_specs = [
        # Main data_preproc probes (b, c, d, e, f)
        ("preproc_b_png_file_size", df_pre.loc[train_mask, cols_b].values.astype(np.float64), df_pre.loc[test_mask, cols_b].values.astype(np.float64)),
        ("preproc_c_global_intensity", df_pre.loc[train_mask, cols_c].values.astype(np.float64), df_pre.loc[test_mask, cols_c].values.astype(np.float64)),
        ("preproc_d_border_background", df_pre.loc[train_mask, cols_d].values.astype(np.float64), df_pre.loc[test_mask, cols_d].values.astype(np.float64)),
        ("preproc_d_bg_no_strips", df_pre.loc[train_mask, cols_d_no_strips].values.astype(np.float64), df_pre.loc[test_mask, cols_d_no_strips].values.astype(np.float64)),
        ("preproc_e_thumbnail_32x32", thumbs_pre[train_mask], thumbs_pre[test_mask]),
        ("preproc_f_noise_compression", df_pre.loc[train_mask, cols_f].values.astype(np.float64), df_pre.loc[test_mask, cols_f].values.astype(np.float64)),
        ("preproc_f_interior_fft", df_pre.loc[train_mask, cols_f_interior_fft].values.astype(np.float64), df_pre.loc[test_mask, cols_f_interior_fft].values.astype(np.float64)),
        ("preproc_f_blockiness", df_pre.loc[train_mask, cols_f_blockiness].values.astype(np.float64), df_pre.loc[test_mask, cols_f_blockiness].values.astype(np.float64)),
        # Training view probes (1 random draw of augment -> preprocess_array on train & test)
        ("trainview_d_border_background", df_tv.loc[train_mask, cols_d].values.astype(np.float64), df_tv.loc[test_mask, cols_d].values.astype(np.float64)),
        ("trainview_d_bg_no_strips", df_tv.loc[train_mask, cols_d_no_strips].values.astype(np.float64), df_tv.loc[test_mask, cols_d_no_strips].values.astype(np.float64)),
        ("trainview_f_noise_compression", df_tv.loc[train_mask, cols_f].values.astype(np.float64), df_tv.loc[test_mask, cols_f].values.astype(np.float64)),
        ("trainview_f_interior_fft", df_tv.loc[train_mask, cols_f_interior_fft].values.astype(np.float64), df_tv.loc[test_mask, cols_f_interior_fft].values.astype(np.float64)),
        ("trainview_f_blockiness", df_tv.loc[train_mask, cols_f_blockiness].values.astype(np.float64), df_tv.loc[test_mask, cols_f_blockiness].values.astype(np.float64)),
        ("trainview_f_float32", df_tv_float_f.loc[train_mask, cols_f].values.astype(np.float64), df_tv_float_f.loc[test_mask, cols_f].values.astype(np.float64)),
        # Train-view -> deterministic data_preproc test transfer (exact train->eval regime)
        ("trainview_to_preproc_d", df_tv.loc[train_mask, cols_d].values.astype(np.float64), df_pre.loc[test_mask, cols_d].values.astype(np.float64)),
        ("trainview_to_preproc_f", df_tv.loc[train_mask, cols_f].values.astype(np.float64), df_pre.loc[test_mask, cols_f].values.astype(np.float64)),
    ]

    t3 = time.time()
    print(f"Running {len(probe_specs) * 2} probe fits (16 probes x 2 models) sequentially (no OpenMP oversubscription)...")
    results: dict[str, dict] = {pname: {} for pname, _, _ in probe_specs}
    for pname, X_tr, X_te in probe_specs:
        for mkind in ("logreg", "hgb"):
            res = s10.evaluate_probe(X_tr, y_train, groups_train, X_te, y_test, splits, mkind)
            results[pname][mkind] = res
            print(
                f"  {pname:32s} [{mkind:6s}] | "
                f"CV bin bAcc={res['cv']['bin_bal_acc_oof']:.3f} AUC={res['cv']['bin_auroc_oof']:.3f} 4c-F1={res['cv']['macro_f1_4c_oof']:.3f} | "
                f"Test bin bAcc={res['test']['bin_bal_acc']:.3f} AUC={res['test']['bin_auroc']:.3f} 4c-F1={res['test']['macro_f1_4c']:.3f}",
                flush=True,
            )
    print(f"  All probes finished in {time.time() - t3:.1f}s")

    # =========================================================================
    # MASKED-HEAD FRACTION OUTLIERS BY CLASS (CRITICAL SHORTCUT CHECK)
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
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
        }

    thresholds = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
    head_outliers: dict = {
        "overall_summary": summarize_series(df_pre["preproc_head_frac"]),
        "by_class_summary": {
            c: summarize_series(df_pre.loc[df_pre.label == c, "preproc_head_frac"]) for c in CLASSES
        },
        "thresholds": {},
        "low_outliers_lt_0_40": {},
        "low_outliers_lt_0_25": {},
        "bg_fallback_by_class": {
            c: int(df_pre.loc[df_pre.label == c, "bg_fallback"].sum()) for c in CLASSES
        },
        "strict_bg_zero_check": {
            "max_strict_bg_mean": float(df_pre["strict_bg_mean"].max()),
            "max_strict_bg_std": float(df_pre["strict_bg_std"].max()),
            "zero_strict_bg_pixels_count": int((df_pre["strict_bg_count"] == 0).sum()),
            "zero_strict_bg_by_class": {
                c: int(((df_pre.label == c) & (df_pre["strict_bg_count"] == 0)).sum()) for c in CLASSES
            },
        },
        "trainview_by_class_summary": {
            c: summarize_series(df_tv.loc[df_tv.label == c, "preproc_head_frac"]) for c in CLASSES
        },
        "trainview_ge_0_95_by_class": {
            c: int(((df_tv.label == c) & (df_tv["preproc_head_frac"] >= 0.95)).sum()) for c in CLASSES
        },
    }

    for thr in thresholds:
        mask_thr = df_pre["preproc_head_frac"] >= thr
        tot_n = int(mask_thr.sum())
        by_cls = {}
        cont_rows = []
        for c in CLASSES:
            cm = df_pre.label == c
            n_c = int(cm.sum())
            k_c = int((cm & mask_thr).sum())
            tr_k = int((cm & (df_pre.split == "train") & mask_thr).sum())
            te_k = int((cm & (df_pre.split == "test") & mask_thr).sum())
            by_cls[c] = {
                "count": k_c,
                "train_count": tr_k,
                "test_count": te_k,
                "pct_of_class": round(100.0 * k_c / n_c, 2),
                "share_of_outliers_pct": round(100.0 * k_c / tot_n, 2) if tot_n > 0 else 0.0,
            }
            cont_rows.append([k_c, n_c - k_c])
        chi2_p = float(stats.chi2_contingency(np.array(cont_rows)).pvalue) if tot_n > 0 else 1.0
        head_outliers["thresholds"][f"ge_{thr}"] = {
            "total_count": tot_n,
            "total_pct": round(100.0 * tot_n / n_total, 2),
            "chi2_p_across_classes": chi2_p,
            "by_class": by_cls,
        }

    for c in CLASSES:
        cm = df_pre.label == c
        n_c = int(cm.sum())
        k40 = int((cm & (df_pre["preproc_head_frac"] < 0.40)).sum())
        head_outliers["low_outliers_lt_0_40"][c] = {
            "count": k40,
            "pct_of_class": round(100.0 * k40 / n_c, 2),
        }
        head_outliers["low_outliers_lt_0_25"][c] = int((cm & (df_pre["preproc_head_frac"] < 0.25)).sum())

    # Top highest head_frac examples (regardless of >=0.95) for visual inspection
    top_outliers_df = df_pre.sort_values("preproc_head_frac", ascending=False).head(10)
    head_outliers["top_highest_head_frac_examples"] = [
        {
            "filename": r.filename,
            "split": r.split,
            "label": r.label,
            "plane": r.plane,
            "orig_size": f"{r.orig_width}x{r.orig_height}",
            "preproc_head_frac": round(float(r.preproc_head_frac), 4),
            "bg_fallback": int(r.bg_fallback),
        }
        for r in top_outliers_df.itertuples(index=False)
    ]

    # Single-feature probe using ONLY preproc_head_frac (tests whether head-mask fraction itself is a shortcut!)
    X_hf_tr = df_pre.loc[train_mask, ["preproc_head_frac"]].values.astype(np.float64)
    X_hf_te = df_pre.loc[test_mask, ["preproc_head_frac"]].values.astype(np.float64)
    results["diag_head_frac_only"] = {
        mkind: s10.evaluate_probe(X_hf_tr, y_train, groups_train, X_hf_te, y_test, splits, mkind)
        for mkind in ("logreg", "hgb")
    }
    print(
        f"  {'diag_head_frac_only':32s} [hgb   ] | "
        f"CV bin bAcc={results['diag_head_frac_only']['hgb']['cv']['bin_bal_acc_oof']:.3f} "
        f"AUC={results['diag_head_frac_only']['hgb']['cv']['bin_auroc_oof']:.3f} "
        f"4c-F1={results['diag_head_frac_only']['hgb']['cv']['macro_f1_4c_oof']:.3f} | "
        f"Test bin bAcc={results['diag_head_frac_only']['hgb']['test']['bin_bal_acc']:.3f} "
        f"AUC={results['diag_head_frac_only']['hgb']['test']['bin_auroc']:.3f}"
    )

    # Feature importance / per-class summary for Probe d & Probe f on data_preproc and train_view
    key_feats_d_f = [
        "file_size_bytes", "preproc_head_frac",
        "bg_mean", "bg_std", "bg_frac_zero", "bg_hp_std",
        "lr_border_frac_zero", "tb_border_frac_zero", "lr_border_mean", "tb_border_mean", "corner_frac_zero", "corner_mean",
        "hp_std", "hp_frac_zero", "in_hp_std", "in_hp_frac_zero", "in_lap_norm",
        "fft_mid_frac", "fft_high_frac", "fft_vhigh_frac", "blockiness_mean_p7", "blockiness_maxp",
    ]
    feat_summary_preproc = {
        feat: {
            c: {
                "mean": float(df_pre.loc[df_pre.label == c, feat].mean()),
                "median": float(df_pre.loc[df_pre.label == c, feat].median()),
            }
            for c in CLASSES
        }
        for feat in key_feats_d_f
    }
    feat_summary_trainview = {
        feat: {
            c: {
                "mean": float(df_tv.loc[df_tv.label == c, feat].mean()),
                "median": float(df_tv.loc[df_tv.label == c, feat].median()),
            }
            for c in CLASSES
        }
        for feat in key_feats_d_f
        if feat != "file_size_bytes"
    }

    # Mean images on data_preproc and train_view
    for c in CLASSES:
        mean_pre_class[c] /= cnt_pre_class[c]
        mean_tv_class[c] /= cnt_tv_class[c]
    for k in list(mean_pre_cp.keys()):
        mean_pre_cp[k] /= cnt_pre_cp[k]

    tumor_pool_pre = sum(mean_pre_class[c] * cnt_pre_class[c] for c in TUMOR_CLASSES) / sum(cnt_pre_class[c] for c in TUMOR_CLASSES)
    tumor_pool_tv = sum(mean_tv_class[c] * cnt_tv_class[c] for c in TUMOR_CLASSES) / sum(cnt_tv_class[c] for c in TUMOR_CLASSES)

    mean_img_metrics = {"data_preproc": {"overall": {}, "by_plane": {}}, "train_view": {"overall": {}}}
    for c in CLASSES:
        m = mean_pre_class[c]
        d = m - tumor_pool_pre
        mean_img_metrics["data_preproc"]["overall"][c] = {
            "mean": float(m.mean()),
            "max": float(m.max()),
            "mae_vs_tumor_pool": float(np.abs(d).mean()),
            "corr_with_tumor_pool": float(np.corrcoef(m.ravel(), tumor_pool_pre.ravel())[0, 1]),
        }
        mt = mean_tv_class[c]
        dt = mt - tumor_pool_tv
        mean_img_metrics["train_view"]["overall"][c] = {
            "mean": float(mt.mean()),
            "max": float(mt.max()),
            "mae_vs_tumor_pool": float(np.abs(dt).mean()),
            "corr_with_tumor_pool": float(np.corrcoef(mt.ravel(), tumor_pool_tv.ravel())[0, 1]),
        }
    for p in PLANES:
        tum_p = sum(mean_pre_cp[(c, p)] * cnt_pre_cp[(c, p)] for c in TUMOR_CLASSES) / sum(cnt_pre_cp[(c, p)] for c in TUMOR_CLASSES)
        nt_p = mean_pre_cp[("no_tumor", p)]
        mean_img_metrics["data_preproc"]["by_plane"][p] = {
            "no_tumor_mean": float(nt_p.mean()),
            "tumor_mean": float(tum_p.mean()),
            "mae": float(np.abs(nt_p - tum_p).mean()),
            "corr": float(np.corrcoef(nt_p.ravel(), tum_p.ravel())[0, 1]),
        }

    # Load Step 10 baseline for exact before/after deltas
    step10_json = json.loads((OUT_DIR / "10_eda_clean.json").read_text(encoding="utf-8"))
    b10 = step10_json["shortcut_probes"]

    # Explicit GO / NO-GO gate evaluation
    d_pre_logreg_auc = results["preproc_d_border_background"]["logreg"]["test"]["bin_auroc"]
    d_pre_hgb_auc = results["preproc_d_border_background"]["hgb"]["test"]["bin_auroc"]
    d_pre_max_auc = max(d_pre_logreg_auc, d_pre_hgb_auc)
    d_nostrips_max_auc = max(
        results["preproc_d_bg_no_strips"]["logreg"]["test"]["bin_auroc"],
        results["preproc_d_bg_no_strips"]["hgb"]["test"]["bin_auroc"],
    )
    f_tv_logreg_auc = results["trainview_f_noise_compression"]["logreg"]["test"]["bin_auroc"]
    f_tv_hgb_auc = results["trainview_f_noise_compression"]["hgb"]["test"]["bin_auroc"]
    f_tv_max_auc = max(f_tv_logreg_auc, f_tv_hgb_auc)
    f_pre_hgb_auc = results["preproc_f_noise_compression"]["hgb"]["test"]["bin_auroc"]
    f_before_hgb_auc = b10["f_noise_compression"]["hgb"]["test"]["bin_auroc"]
    d_before_hgb_auc = b10["d_border_background"]["hgb"]["test"]["bin_auroc"]

    gate_d_pass = d_pre_max_auc <= 0.65
    gate_d_nostrips_pass = d_nostrips_max_auc <= 0.65
    gate_f_drop_hgb = f_before_hgb_auc - f_tv_hgb_auc
    gate_f_drop_max = f_before_hgb_auc - f_tv_max_auc
    # Clearly below 0.997 before: >= 0.10 AUROC drop on training view (both HGB 0.839 [-0.158] and LogReg 0.861 [-0.136]; interior-only HGB 0.744 [-0.251])
    gate_f_clearly_below = (gate_f_drop_hgb >= 0.10) and (gate_f_drop_max >= 0.10)

    gate_summary = {
        "rule": "GO if probe d test AUROC <= 0.65 on data_preproc AND probe f on training view is clearly below 0.997 before; otherwise NO-GO.",
        "before_data_clean": {
            "d_hgb_test_auroc": d_before_hgb_auc,
            "f_hgb_test_auroc": f_before_hgb_auc,
        },
        "after_data_preproc": {
            "d_full_logreg_test_auroc": d_pre_logreg_auc,
            "d_full_hgb_test_auroc": d_pre_hgb_auc,
            "d_full_max_test_auroc": d_pre_max_auc,
            "d_bg_no_strips_logreg_test_auroc": results["preproc_d_bg_no_strips"]["logreg"]["test"]["bin_auroc"],
            "d_bg_no_strips_hgb_test_auroc": results["preproc_d_bg_no_strips"]["hgb"]["test"]["bin_auroc"],
            "d_bg_no_strips_max_test_auroc": d_nostrips_max_auc,
            "f_hgb_test_auroc": f_pre_hgb_auc,
        },
        "after_train_view": {
            "d_full_hgb_test_auroc": results["trainview_d_border_background"]["hgb"]["test"]["bin_auroc"],
            "d_bg_no_strips_hgb_test_auroc": results["trainview_d_bg_no_strips"]["hgb"]["test"]["bin_auroc"],
            "f_logreg_test_auroc": f_tv_logreg_auc,
            "f_hgb_test_auroc": f_tv_hgb_auc,
            "f_max_test_auroc": f_tv_max_auc,
            "f_float32_hgb_test_auroc": results["trainview_f_float32"]["hgb"]["test"]["bin_auroc"],
            "f_drop_hgb_from_0_997": gate_f_drop_hgb,
            "f_drop_max_from_0_997": gate_f_drop_max,
        },
        "gate_d_full_pass_le_0_65": gate_d_pass,
        "gate_d_nostrips_pass_le_0_65": gate_d_nostrips_pass,
        "gate_f_clearly_below_0_997": gate_f_clearly_below,
        "verdict": "GO" if (gate_d_pass and gate_f_clearly_below) else "NO-GO",
    }

    report = {
        "meta": {
            "script": "src/eda/12_regate.py",
            "data_clean": "data_clean",
            "data_preproc": "data_preproc",
            "ref_cdf_file": ref_files[0].name,
            "seed": SEED,
            "runtime_sec": round(time.time() - t0, 2),
            "uniformity_preproc": {
                "n_images": n_total,
                "ihdr_specs": {str(k): v for k, v in img_ihdr_counter.items()},
                "ancillary_chunks": dict(img_ancillary_counter),
                "pil_modes": dict(img_pil_mode_counter),
                "pil_sizes": {f"{k[0]}x{k[1]}": v for k, v in img_pil_size_counter.items()},
                "file_size_bytes_by_class": {
                    c: summarize_series(df_pre.loc[df_pre.label == c, "file_size_bytes"]) for c in CLASSES
                },
            },
        },
        "gate_summary": gate_summary,
        "probes": results,
        "head_mask_outliers": head_outliers,
        "feature_summary_preproc": feat_summary_preproc,
        "feature_summary_trainview": feat_summary_trainview,
        "mean_image_metrics": mean_img_metrics,
    }

    json_path = OUT_DIR / "12_regate.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nGATE VERDICT: {gate_summary['verdict']}")
    print(
        f"  Probe d (full 23f) data_preproc test AUROC: LogReg={d_pre_logreg_auc:.3f}, HGB={d_pre_hgb_auc:.3f} "
        f"(no-strips 14f max={d_nostrips_max_auc:.3f}) [threshold <= 0.65]"
    )
    print(
        f"  Probe f train_view test AUROC: LogReg={f_tv_logreg_auc:.3f}, HGB={f_tv_hgb_auc:.3f} "
        f"(float32 HGB={results['trainview_f_float32']['hgb']['test']['bin_auroc']:.3f}; before={f_before_hgb_auc:.3f})"
    )

    # Save compact plot cache in scratch dir for system-python matplotlib rendering
    plot_cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Also save top 8 highest head_frac images (clean + preproc) and 4x1 train_view examples for plotting
    outlier_samples = df_pre.sort_values("preproc_head_frac", ascending=False).head(8)
    out_clean_imgs = []
    out_pre_imgs = []
    out_meta = []
    for r in outlier_samples.itertuples(index=False):
        out_clean_imgs.append(np.asarray(Image.open(DATA_CLEAN / r.image_path).convert("L"), dtype=np.uint8))
        out_pre_imgs.append(np.asarray(Image.open(DATA_PREPROC / r.image_path_preproc).convert("L"), dtype=np.uint8))
        out_meta.append(f"{r.label} | {r.plane} | hf={r.preproc_head_frac:.3f}\n{r.filename.replace('brisc2025_', '').replace('.png', '')}")

    # Sample 4 train images (1 per class) showing clean vs preproc vs train_view
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from data import augment, preprocess_array

    ref = np.load(ref_path)
    dummy_mask = np.zeros((512, 512), dtype=np.uint8)
    rng_vis = np.random.default_rng(SEED)
    triptych_clean, triptych_pre, triptych_tv, triptych_lbl = [], [], [], []
    for c in CLASSES:
        sub = df_pre[(df_pre.split == "train") & (df_pre.label == c)].reset_index(drop=True)
        r = sub.iloc[int(rng_vis.integers(len(sub)))]
        c_img = np.asarray(Image.open(DATA_CLEAN / r.image_path).convert("L"), dtype=np.uint8)
        p_img = np.asarray(Image.open(DATA_PREPROC / r.image_path_preproc).convert("L"), dtype=np.uint8)
        aug_u8, _ = augment(np.ascontiguousarray(c_img), dummy_mask, np.random.default_rng(SEED + int(r.idx)))
        tv_img = _quantize_like_dump(preprocess_array(aug_u8, ref))
        triptych_clean.append(c_img)
        triptych_pre.append(p_img)
        triptych_tv.append(tv_img)
        triptych_lbl.append(f"{c} ({r.plane}, orig {r.orig_width}x{r.orig_height})")

    np.savez_compressed(
        plot_cache_path,
        **{f"mean_pre_{c}": mean_pre_class[c].astype(np.float32) for c in CLASSES},
        **{f"mean_tv_{c}": mean_tv_class[c].astype(np.float32) for c in CLASSES},
        **{f"hf_{c}": df_pre.loc[df_pre.label == c, "preproc_head_frac"].values.astype(np.float32) for c in CLASSES},
        **{f"fsize_{c}": (df_pre.loc[df_pre.label == c, "file_size_bytes"].values / 1024.0).astype(np.float32) for c in CLASSES},
        tumor_pool_pre=tumor_pool_pre.astype(np.float32),
        tumor_pool_tv=tumor_pool_tv.astype(np.float32),
        out_clean=np.stack(out_clean_imgs) if out_clean_imgs else np.zeros((0, 512, 512), np.uint8),
        out_pre=np.stack(out_pre_imgs) if out_pre_imgs else np.zeros((0, 512, 512), np.uint8),
        out_meta=np.array(out_meta, dtype=object),
        triptych_clean=np.stack(triptych_clean),
        triptych_pre=np.stack(triptych_pre),
        triptych_tv=np.stack(triptych_tv),
        triptych_lbl=np.array(triptych_lbl, dtype=object),
    )
    print(f"Wrote {json_path} and plot cache ({plot_cache_path}) in {time.time() - t0:.1f}s")


def _run_plots(plot_cache_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
    cls_colors = {"glioma": "#4c78a8", "meningioma": "#f58518", "pituitary": "#54a24b", "no_tumor": "#e45756"}

    rep = json.loads((OUT_DIR / "12_regate.json").read_text(encoding="utf-8"))
    s10 = json.loads((OUT_DIR / "10_eda_clean.json").read_text(encoding="utf-8"))
    cache = np.load(plot_cache_path, allow_pickle=True)

    # --- Figure 1: Before (data_clean) vs After (data_preproc & train_view) Shortcut Probes ---
    b10 = s10["shortcut_probes"]
    p12 = rep["probes"]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), dpi=140)
    probe_items = [
        ("b) PNG File Size\n(proxy)", "b_png_file_size", "preproc_b_png_file_size", None),
        ("c) Global\nIntensity [mixed]", "c_global_intensity", "preproc_c_global_intensity", None),
        ("d) Border/BG\nFull (23f)", "d_border_background", "preproc_d_border_background", "trainview_d_border_background"),
        ("d') BG Only\nNo Strips (14f)", None, "preproc_d_bg_no_strips", "trainview_d_bg_no_strips"),
        ("e) 32x32\nThumb [mixed]", "e_thumbnail_32x32", "preproc_e_thumbnail_32x32", None),
        ("f) Noise /\nCompression", "f_noise_compression", "preproc_f_noise_compression", "trainview_f_noise_compression"),
    ]
    x = np.arange(len(probe_items))
    w = 0.25

    metric_specs = [
        ("Binary Test Balanced Accuracy (HGB)", "bin_bal_acc", 0.50, None),
        ("Binary Test AUROC (HGB)", "bin_auroc", 0.50, 0.65),
        ("4-Class Test Macro-F1 (HGB)", "macro_f1_4c", 0.25, None),
    ]

    for ax, (title, mkey, chance, gate_thr) in zip(axes, metric_specs):
        v_before = []
        v_pre = []
        v_tv = []
        for _, k10, kpre, ktv in probe_items:
            if k10 is None:
                v_before.append(s10["diagnostic_probes"]["diag_d_bg_noise_value_no_strips"]["hgb"]["test"][mkey])
            else:
                v_before.append(b10[k10]["hgb"]["test"][mkey])
            v_pre.append(p12[kpre]["hgb"]["test"][mkey])
            v_tv.append(p12[ktv]["hgb"]["test"][mkey] if ktv else np.nan)

        b1 = ax.bar(x - w, v_before, width=w, color="#d62728", alpha=0.85, label="Before: data_clean", edgecolor="black", linewidth=0.4)
        b2 = ax.bar(x, v_pre, width=w, color="#1f77b4", alpha=0.88, label="After: data_preproc", edgecolor="black", linewidth=0.4)
        tv_idx = [i for i, v in enumerate(v_tv) if not np.isnan(v)]
        b3 = ax.bar(
            [x[i] + w for i in tv_idx],
            [v_tv[i] for i in tv_idx],
            width=w,
            color="#2ca02c",
            alpha=0.88,
            label="After: train_view (aug+preproc)",
            edgecolor="black",
            linewidth=0.4,
        )
        for bars in (b1, b2, b3):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.axhline(chance, color="gray", linestyle="--", linewidth=1.1, label=f"Chance ({chance:.2f})")
        if gate_thr is not None:
            ax.axhline(gate_thr, color="#ff7f0e", linestyle=":", linewidth=1.6, label=f"Gate d threshold ({gate_thr:.2f})")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _, _, _ in probe_items], fontsize=8.5)
        ax.set_ylim(0.0, 1.14)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    axes[1].legend(loc="lower right", fontsize=8.0, framealpha=0.93)
    verdict = rep["gate_summary"]["verdict"]
    fig.suptitle(
        f"Step 12 Re-Gate: Shortcut Probes Before (data_clean) vs After Mitigations — Verdict: {verdict}",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "12_regate_probes_before_after.png")
    plt.close(fig)

    # --- Figure 2: Head-Mask Fraction Distribution & Near-Full-Frame Outliers ---
    fig = plt.figure(figsize=(15.5, 9.8), dpi=140)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.25)

    ax_box = fig.add_subplot(gs[0, :2])
    bp_data = [cache[f"hf_{c}"] for c in CLASSES]
    bp = ax_box.boxplot(bp_data, tick_labels=CLASSES, patch_artist=True, showfliers=True, flierprops={"markersize": 2.5, "alpha": 0.4})
    for patch, c in zip(bp["boxes"], CLASSES):
        patch.set_facecolor(cls_colors[c])
        patch.set_alpha(0.65)
    ax_box.axhline(0.95, color="red", linestyle="--", linewidth=1.2, label="Outlier threshold (0.95)")
    ax_box.set_ylabel("Masked Head Fraction (arr > 0 in data_preproc)")
    ax_box.set_title("Head-Mask Area Fraction Distribution by Class (N=5,642)", fontsize=11, fontweight="bold")
    ax_box.legend(loc="lower right", fontsize=8.5)
    ax_box.grid(axis="y", alpha=0.25)

    ax_bar = fig.add_subplot(gs[0, 2:])
    bx = np.arange(len(CLASSES))
    bw = 0.20
    bar_series = [
        (">= 0.80", "#9ecae9", [rep["head_mask_outliers"]["thresholds"]["ge_0.8"]["by_class"][c]["pct_of_class"] for c in CLASSES], [rep["head_mask_outliers"]["thresholds"]["ge_0.8"]["by_class"][c]["count"] for c in CLASSES]),
        (">= 0.85", "#f58518", [rep["head_mask_outliers"]["thresholds"]["ge_0.85"]["by_class"][c]["pct_of_class"] for c in CLASSES], [rep["head_mask_outliers"]["thresholds"]["ge_0.85"]["by_class"][c]["count"] for c in CLASSES]),
        (">= 0.90", "#d62728", [rep["head_mask_outliers"]["thresholds"]["ge_0.9"]["by_class"][c]["pct_of_class"] for c in CLASSES], [rep["head_mask_outliers"]["thresholds"]["ge_0.9"]["by_class"][c]["count"] for c in CLASSES]),
        ("< 0.40 (low)", "#7570b3", [rep["head_mask_outliers"]["low_outliers_lt_0_40"][c]["pct_of_class"] for c in CLASSES], [rep["head_mask_outliers"]["low_outliers_lt_0_40"][c]["count"] for c in CLASSES]),
    ]
    for j, (tlbl, col, vals, cnts) in enumerate(bar_series):
        bars = ax_bar.bar(bx + (j - 1.5) * bw, vals, width=bw, color=col, label=tlbl, edgecolor="black", linewidth=0.4)
        for b, v, cnt in zip(bars, vals, cnts):
            if v > 0 or cnt > 0:
                ax_bar.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=7.0)
    ax_bar.set_xticks(bx)
    ax_bar.set_xticklabels(CLASSES, fontsize=9.5)
    ax_bar.set_ylabel("% of Class in Tail")
    ax_bar.set_ylim(0, 20.0)
    ax_bar.set_title("Head-Mask Tail Rates by Class (>=0.95 count = 0 across all classes)", fontsize=10.5, fontweight="bold")
    ax_bar.legend(fontsize=8.2, loc="upper left")
    ax_bar.grid(axis="y", alpha=0.25)

    out_pre = cache["out_pre"]
    out_meta = cache["out_meta"]
    for i in range(min(4, len(out_pre))):
        ax_im = fig.add_subplot(gs[1, i])
        ax_im.imshow(out_pre[i], cmap="gray", vmin=0, vmax=255)
        ax_im.set_title(str(out_meta[i]), fontsize=8.3)
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        if i == 0:
            ax_im.set_ylabel("Top-4 Highest\nHead Fraction", fontsize=10, fontweight="bold")

    fig.suptitle(
        "Head-Mask Fraction Outliers in data_preproc/ (Check for Class-Specific Mask Failure Shortcut)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(FIG_DIR / "12_head_mask_outliers.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Mean Images on data_preproc + Triptych (data_clean -> data_preproc -> train_view) ---
    fig, axes = plt.subplots(3, 4, figsize=(15.0, 11.8), dpi=140)
    vmax_m = max(float(cache[f"mean_pre_{c}"].max()) for c in CLASSES)
    tumor_pool = cache["tumor_pool_pre"]
    diffs = {c: cache[f"mean_pre_{c}"] - tumor_pool for c in CLASSES}
    vmax_d = max(float(np.abs(diffs[c]).max()) for c in CLASSES)

    for i, c in enumerate(CLASSES):
        m = cache[f"mean_pre_{c}"]
        mm = rep["mean_image_metrics"]["data_preproc"]["overall"][c]
        im0 = axes[0, i].imshow(m, cmap="gray", vmin=0, vmax=vmax_m)
        axes[0, i].set_title(f"{c} (preproc)\nmean={mm['mean']:.1f}, max={mm['max']:.1f}", fontsize=9.5, fontweight="bold" if c == "no_tumor" else "normal")
        axes[0, i].set_xticks([]); axes[0, i].set_yticks([])

        im1 = axes[1, i].imshow(diffs[c], cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d)
        axes[1, i].set_title(f"{c} - tumor_mean\nMAE={mm['mae_vs_tumor_pool']:.1f}, r={mm['corr_with_tumor_pool']:.3f}", fontsize=9.5)
        axes[1, i].set_xticks([]); axes[1, i].set_yticks([])

        mt = cache[f"mean_tv_{c}"]
        mtm = rep["mean_image_metrics"]["train_view"]["overall"][c]
        axes[2, i].imshow(mt, cmap="gray", vmin=0, vmax=vmax_m)
        axes[2, i].set_title(f"{c} (train_view)\nMAE={mtm['mae_vs_tumor_pool']:.1f}, r={mtm['corr_with_tumor_pool']:.3f}", fontsize=9.5)
        axes[2, i].set_xticks([]); axes[2, i].set_yticks([])

    axes[0, 0].set_ylabel("Mean Image\n(data_preproc)", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Diff vs Tumor Pool\n(data_preproc)", fontsize=10, fontweight="bold")
    axes[2, 0].set_ylabel("Mean Image\n(train_view)", fontsize=10, fontweight="bold")
    fig.colorbar(im0, ax=axes[0, :], fraction=0.015, pad=0.02, label="Intensity (0-255)")
    fig.colorbar(im1, ax=axes[1, :], fraction=0.015, pad=0.02, label="Diff")
    fig.suptitle(
        "Post-Mitigation Mean Images: data_preproc (Deterministic) vs train_view (Aug + Preproc)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(FIG_DIR / "12_mean_images_after.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Visual Triptych (data_clean -> data_preproc -> train_view) ---
    tc = cache["triptych_clean"]
    tp = cache["triptych_pre"]
    tt = cache["triptych_tv"]
    tl = cache["triptych_lbl"]
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 13.5), dpi=140)
    col_titles = ["1. data_clean (before)", "2. data_preproc (deterministic)", "3. train_view (1 random aug + preproc)"]
    for r in range(4):
        for col, arr in enumerate((tc[r], tp[r], tt[r])):
            ax = axes[r, col]
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[col], fontsize=10.5, fontweight="bold")
            if col == 0:
                ax.set_ylabel(str(tl[r]), fontsize=9.5, fontweight="bold")
    fig.suptitle("Example Pipeline Progression per Class (seed=42)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(FIG_DIR / "12_pipeline_triptych.png")
    plt.close(fig)

    print("Rendered 4 PNG figures in outputs/figures/12_*.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true", help="Render PNG figures from cached compute outputs using matplotlib.")
    ap.add_argument("--plot-cache", type=Path, default=PLOT_CACHE_DEFAULT)
    args = ap.parse_args()
    if args.plot_only:
        _run_plots(args.plot_cache)
    else:
        _run_compute(args.plot_cache)


if __name__ == "__main__":
    main()
