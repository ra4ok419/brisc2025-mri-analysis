"""Step 2 - Image Profile EDA for BRISC 2025 (archive.zip, in-memory only).

Reads archive.zip via Python zipfile in memory without extracting.
Analyzes classification_task and segmentation_task images and generates:
  - outputs/03_profile.json
  - outputs/03_class_plane_distribution.png
  - outputs/03_resolutions.png
  - outputs/03_intensity_histograms.png
  - outputs/03_sample_grid.png
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

# Ensure UTF-8 stdout on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]  # project root; paths work from any folder
ZIP_PATH = ROOT / "archive.zip"
REPORT_DIR = ROOT / "outputs"
FIG_DIR = REPORT_DIR / "figures"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_ORDER = ["glioma", "meningioma", "pituitary", "no_tumor"]
SEG_CLASS_ORDER = ["glioma", "meningioma", "pituitary"]
PLANE_ORDER = ["axial", "coronal", "sagittal"]

CLASS_CODE_MAP = {
    "gl": "glioma",
    "me": "meningioma",
    "pi": "pituitary",
    "no": "no_tumor",
}
PLANE_CODE_MAP = {
    "ax": "axial",
    "co": "coronal",
    "sa": "sagittal",
}

CLASS_COLORS = {
    "glioma": "#1f77b4",
    "meningioma": "#ff7f0e",
    "pituitary": "#2ca02c",
    "no_tumor": "#d62728",
}
PLANE_COLORS = {
    "axial": "#4c78a8",
    "coronal": "#f58518",
    "sagittal": "#54a24b",
}


def parse_filename(zip_path: str) -> dict:
    """Parse brisc2025_<split>_<index>_<tumor>_<view>_<sequence>.<ext>."""
    basename = zip_path.rsplit("/", 1)[-1]
    stem, ext = basename.rsplit(".", 1)
    parts = stem.split("_")
    if len(parts) != 6:
        return {"parsed": False, "basename": basename, "ext": ext.lower()}
    prefix, fn_split, fn_idx, fn_cls_code, fn_plane_code, fn_seq = parts
    return {
        "parsed": True,
        "basename": basename,
        "ext": ext.lower(),
        "prefix": prefix,
        "fn_split": fn_split,
        "fn_index": fn_idx,
        "fn_class_code": fn_cls_code,
        "fn_class": CLASS_CODE_MAP.get(fn_cls_code, f"unknown:{fn_cls_code}"),
        "fn_plane_code": fn_plane_code,
        "fn_plane": PLANE_CODE_MAP.get(fn_plane_code, f"unknown:{fn_plane_code}"),
        "fn_sequence": fn_seq,
    }


def load_manifest_csv(zf: zipfile.ZipFile) -> dict[str, dict]:
    """Load brisc2025/manifest.csv keyed by normalized zip path (brisc2025/...)."""
    manifest: dict[str, dict] = {}
    if "brisc2025/manifest.csv" not in zf.namelist():
        return manifest
    text = zf.read("brisc2025/manifest.csv").decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        rel = row["relative_path"].replace("\\", "/")
        key = f"brisc2025/{rel}" if not rel.startswith("brisc2025/") else rel
        manifest[key] = row
    return manifest


def hist_stats(hist: np.ndarray) -> dict:
    """Compute exact statistics from a 256-bin uint8 pixel histogram."""
    total = int(hist.sum())
    if total == 0:
        return {"pixel_count": 0}
    vals = np.arange(256, dtype=np.float64)
    mean = float((hist * vals).sum() / total)
    var = float((hist * (vals - mean) ** 2).sum() / total)
    std = float(np.sqrt(var))

    nonzero_bins = np.flatnonzero(hist)
    vmin = int(nonzero_bins[0])
    vmax = int(nonzero_bins[-1])

    cdf = np.cumsum(hist)
    pct_points = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    percentiles = {}
    for p in pct_points:
        # Exact discrete quantile (first bin where CDF >= p% of total)
        target = (p / 100.0) * total
        idx = int(np.searchsorted(cdf, target, side="left"))
        idx = min(idx, 255)
        percentiles[f"p{p}"] = idx

    zero_count = int(hist[0])
    near_zero_count = int(hist[:6].sum())  # <= 5
    sat_count = int(hist[255])

    # Non-zero pixel stats
    nz_hist = hist.copy()
    nz_hist[0] = 0
    nz_total = int(nz_hist.sum())
    if nz_total > 0:
        nz_mean = float((nz_hist * vals).sum() / nz_total)
        nz_var = float((nz_hist * (vals - nz_mean) ** 2).sum() / nz_total)
        nz_std = float(np.sqrt(nz_var))
        nz_cdf = np.cumsum(nz_hist)
        nz_p25 = int(min(np.searchsorted(nz_cdf, 0.25 * nz_total, side="left"), 255))
        nz_p50 = int(min(np.searchsorted(nz_cdf, 0.50 * nz_total, side="left"), 255))
        nz_p75 = int(min(np.searchsorted(nz_cdf, 0.75 * nz_total, side="left"), 255))
        nz_p95 = int(min(np.searchsorted(nz_cdf, 0.95 * nz_total, side="left"), 255))
        nz_p99 = int(min(np.searchsorted(nz_cdf, 0.99 * nz_total, side="left"), 255))
    else:
        nz_mean = nz_std = 0.0
        nz_p25 = nz_p50 = nz_p75 = nz_p95 = nz_p99 = 0

    return {
        "pixel_count": total,
        "min": vmin,
        "max": vmax,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "mean_norm_0_1": round(mean / 255.0, 6),
        "std_norm_0_1": round(std / 255.0, 6),
        "percentiles": percentiles,
        "pct_zero_eq_0": round(100.0 * zero_count / total, 4),
        "pct_near_zero_le_5": round(100.0 * near_zero_count / total, 4),
        "pct_saturated_eq_255": round(100.0 * sat_count / total, 4),
        "nonzero_pixels": {
            "pixel_count": nz_total,
            "mean": round(nz_mean, 4),
            "std": round(nz_std, 4),
            "p25": nz_p25,
            "p50": nz_p50,
            "p75": nz_p75,
            "p95": nz_p95,
            "p99": nz_p99,
        },
    }


def summarize_numeric(arr: list[float | int]) -> dict:
    if not arr:
        return {}
    a = np.asarray(arr, dtype=np.float64)
    return {
        "count": int(a.size),
        "min": float(np.min(a)),
        "p5": float(np.percentile(a, 5)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "mean": round(float(np.mean(a)), 4),
        "std": round(float(np.std(a)), 4),
        "p75": float(np.percentile(a, 75)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }


def class_dist_summary(counts: Counter, class_order: list[str]) -> dict:
    total = sum(counts.values())
    by_class = {}
    nonzero_counts = []
    for cls in class_order:
        c = int(counts.get(cls, 0))
        by_class[cls] = {
            "count": c,
            "pct": round(100.0 * c / total, 4) if total > 0 else 0.0,
        }
        if c > 0:
            nonzero_counts.append((cls, c))
    # Include any unexpected classes if present
    for cls, c in sorted(counts.items()):
        if cls not in by_class:
            by_class[cls] = {
                "count": int(c),
                "pct": round(100.0 * c / total, 4) if total > 0 else 0.0,
            }
            if c > 0:
                nonzero_counts.append((cls, int(c)))

    if nonzero_counts:
        max_cls, max_c = max(nonzero_counts, key=lambda x: x[1])
        min_cls, min_c = min(nonzero_counts, key=lambda x: x[1])
        imbalance_ratio = round(max_c / min_c, 4)
    else:
        max_cls = min_cls = None
        max_c = min_c = 0
        imbalance_ratio = None

    return {
        "total": total,
        "classes": by_class,
        "majority_class": {"class": max_cls, "count": max_c},
        "minority_class": {"class": min_cls, "count": min_c},
        "imbalance_ratio_max_over_min": imbalance_ratio,
    }


def plane_dist_summary(records: list[dict], class_order: list[str]) -> dict:
    """Plane distribution overall and per class."""
    overall_counts = Counter(r["plane"] for r in records)
    total = len(records)
    overall = {
        p: {
            "count": int(overall_counts.get(p, 0)),
            "pct": round(100.0 * overall_counts.get(p, 0) / total, 4) if total else 0.0,
        }
        for p in PLANE_ORDER
    }
    by_class = {}
    for cls in class_order:
        sub = [r for r in records if r["class"] == cls]
        sub_total = len(sub)
        c_counts = Counter(r["plane"] for r in sub)
        by_class[cls] = {
            "total": sub_total,
            "planes": {
                p: {
                    "count": int(c_counts.get(p, 0)),
                    "pct_within_class": round(100.0 * c_counts.get(p, 0) / sub_total, 4) if sub_total else 0.0,
                }
                for p in PLANE_ORDER
            },
        }
    return {"total": total, "overall": overall, "by_class": by_class}


def resolution_summary(records: list[dict]) -> dict:
    widths = [r["width"] for r in records]
    heights = [r["height"] for r in records]
    aspects = [r["width"] / r["height"] for r in records if r["height"] > 0]
    res_counter = Counter((r["width"], r["height"]) for r in records)
    total = len(records)
    top10 = [
        {
            "resolution": f"{w}x{h}",
            "width": w,
            "height": h,
            "count": c,
            "pct": round(100.0 * c / total, 4) if total else 0.0,
        }
        for (w, h), c in res_counter.most_common(10)
    ]
    square_count = sum(1 for r in records if r["width"] == r["height"])
    portrait_count = sum(1 for r in records if r["height"] > r["width"])
    landscape_count = sum(1 for r in records if r["width"] > r["height"])
    return {
        "image_count": total,
        "unique_resolutions": len(res_counter),
        "width": {
            "min": int(min(widths)) if widths else None,
            "max": int(max(widths)) if widths else None,
            "median": float(np.median(widths)) if widths else None,
            "mean": round(float(np.mean(widths)), 2) if widths else None,
            "p5": float(np.percentile(widths, 5)) if widths else None,
            "p25": float(np.percentile(widths, 25)) if widths else None,
            "p75": float(np.percentile(widths, 75)) if widths else None,
            "p95": float(np.percentile(widths, 95)) if widths else None,
        },
        "height": {
            "min": int(min(heights)) if heights else None,
            "max": int(max(heights)) if heights else None,
            "median": float(np.median(heights)) if heights else None,
            "mean": round(float(np.mean(heights)), 2) if heights else None,
            "p5": float(np.percentile(heights, 5)) if heights else None,
            "p25": float(np.percentile(heights, 25)) if heights else None,
            "p75": float(np.percentile(heights, 75)) if heights else None,
            "p95": float(np.percentile(heights, 95)) if heights else None,
        },
        "aspect_ratio_w_over_h": summarize_numeric(aspects),
        "orientation_counts": {
            "square_w_eq_h": {"count": square_count, "pct": round(100.0 * square_count / total, 4) if total else 0.0},
            "landscape_w_gt_h": {"count": landscape_count, "pct": round(100.0 * landscape_count / total, 4) if total else 0.0},
            "portrait_h_gt_w": {"count": portrait_count, "pct": round(100.0 * portrait_count / total, 4) if total else 0.0},
        },
        "top_10_resolutions": top10,
    }


def mode_summary(records: list[dict]) -> dict:
    total = len(records)
    mode_counts = Counter(r["mode"] for r in records)
    format_counts = Counter(r["format"] for r in records)
    rgb_recs = [r for r in records if r["mode"] == "RGB"]
    rgb_exact_identical = sum(1 for r in rgb_recs if r["rgb_channels_identical"])
    rgb_not_identical = len(rgb_recs) - rgb_exact_identical
    rgb_max_diffs = [r["rgb_max_channel_diff"] for r in rgb_recs]
    rgb_diff_buckets = {
        "diff_0_exact_pseudo_grayscale": sum(1 for d in rgb_max_diffs if d == 0),
        "diff_1_to_2": sum(1 for d in rgb_max_diffs if 1 <= d <= 2),
        "diff_3_to_5": sum(1 for d in rgb_max_diffs if 3 <= d <= 5),
        "diff_6_to_15": sum(1 for d in rgb_max_diffs if 6 <= d <= 15),
        "diff_gt_15": sum(1 for d in rgb_max_diffs if d > 15),
    }
    non_identical_examples = [
        {
            "zip_path": r["zip_path"],
            "class": r["class"],
            "split": r["split"],
            "max_channel_diff": r["rgb_max_channel_diff"],
            "mean_channel_diff": round(r["rgb_mean_channel_diff"], 4),
        }
        for r in sorted(
            [r for r in rgb_recs if not r["rgb_channels_identical"]],
            key=lambda x: (-x["rgb_max_channel_diff"], x["zip_path"]),
        )[:10]
    ]

    return {
        "image_count": total,
        "modes": {
            m: {"count": int(c), "pct": round(100.0 * c / total, 4) if total else 0.0}
            for m, c in sorted(mode_counts.items())
        },
        "formats": {
            f: {"count": int(c), "pct": round(100.0 * c / total, 4) if total else 0.0}
            for f, c in sorted(format_counts.items())
        },
        "rgb_pseudo_grayscale_check": {
            "rgb_total": len(rgb_recs),
            "exact_identical_channels_count": rgb_exact_identical,
            "exact_identical_channels_pct_of_rgb": round(100.0 * rgb_exact_identical / len(rgb_recs), 4) if rgb_recs else None,
            "non_identical_channels_count": rgb_not_identical,
            "non_identical_channels_pct_of_rgb": round(100.0 * rgb_not_identical / len(rgb_recs), 4) if rgb_recs else None,
            "max_channel_diff_overall": int(max(rgb_max_diffs)) if rgb_max_diffs else None,
            "max_channel_diff_buckets": rgb_diff_buckets,
            "top_non_identical_examples": non_identical_examples,
        },
    }


def analyze_zip() -> tuple[dict, dict, dict]:
    """Scan archive.zip in memory and collect all image profiling metrics."""
    records_cls: list[dict] = []
    records_seg: list[dict] = []
    errors: list[dict] = []

    # Exact 256-bin histograms
    hists_cls_by_class: dict[str, np.ndarray] = {c: np.zeros(256, dtype=np.int64) for c in CLASS_ORDER}
    hists_cls_by_split_class: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(256, dtype=np.int64))
    hists_seg_by_class: dict[str, np.ndarray] = {c: np.zeros(256, dtype=np.int64) for c in SEG_CLASS_ORDER}
    hists_seg_by_split_class: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(256, dtype=np.int64))

    per_img_stats_cls: dict[str, dict[str, list[float]]] = {c: {"mean": [], "std": []} for c in CLASS_ORDER}
    per_img_stats_seg: dict[str, dict[str, list[float]]] = {c: {"mean": [], "std": []} for c in SEG_CLASS_ORDER}

    manifest_checks = {
        "manifest_present": False,
        "cls_manifest_matches": 0,
        "cls_manifest_missing": 0,
        "cls_width_height_mismatches": 0,
        "cls_class_mismatches": 0,
        "cls_plane_mismatches": 0,
        "cls_sha256_mismatches": 0,
        "seg_manifest_matches": 0,
        "seg_manifest_missing": 0,
        "seg_width_height_mismatches": 0,
        "seg_class_mismatches": 0,
        "seg_plane_mismatches": 0,
        "seg_sha256_mismatches": 0,
    }
    folder_vs_fn_class_mismatches = 0
    folder_vs_fn_split_mismatches = 0
    exif_orientation_counts = Counter()
    exif_orientation_by_task_class_plane = Counter()

    # Keep bytes for sample grid (selected deterministically)
    sample_candidates: dict[tuple[str, str], list[dict]] = defaultdict(list)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        manifest = load_manifest_csv(zf)
        manifest_checks["manifest_present"] = len(manifest) > 0

        all_names = zf.namelist()
        cls_paths = sorted(
            n for n in all_names
            if n.startswith("brisc2025/classification_task/") and not n.endswith("/")
        )
        seg_img_paths = sorted(
            n for n in all_names
            if n.startswith("brisc2025/segmentation_task/") and "/images/" in n and not n.endswith("/")
        )
        seg_mask_paths = sorted(
            n for n in all_names
            if n.startswith("brisc2025/segmentation_task/") and "/masks/" in n and not n.endswith("/")
        )

        print(f"Found {len(cls_paths)} classification images, {len(seg_img_paths)} segmentation images, {len(seg_mask_paths)} segmentation masks.")

        def process_image(zip_path: str, task: str) -> dict | None:
            nonlocal folder_vs_fn_class_mismatches, folder_vs_fn_split_mismatches
            parts = zip_path.split("/")
            if task == "classification":
                # brisc2025/classification_task/<split>/<class>/<file>
                split = parts[2]
                folder_class = parts[3]
            else:
                # brisc2025/segmentation_task/<split>/images/<file>
                split = parts[2]
                folder_class = None

            fn_info = parse_filename(zip_path)
            cls = folder_class if folder_class is not None else fn_info.get("fn_class", "unknown")
            plane = fn_info.get("fn_plane", "unknown")

            if folder_class is not None and fn_info.get("parsed"):
                if fn_info["fn_class"] != folder_class:
                    folder_vs_fn_class_mismatches += 1
            if fn_info.get("parsed") and fn_info["fn_split"] != split:
                folder_vs_fn_split_mismatches += 1

            raw = zf.read(zip_path)
            sha = hashlib.sha256(raw).hexdigest()
            try:
                with Image.open(io.BytesIO(raw)) as img:
                    img.load()
                    fmt = img.format
                    mode = img.mode
                    w, h = img.size
                    exif = img.getexif()
                    orient = exif.get(274, None) if exif else None
                    exif_orientation_counts[str(orient)] += 1
                    if orient is not None:
                        exif_orientation_by_task_class_plane[(task, cls, plane, int(orient))] += 1

                    arr = np.asarray(img)
                    rgb_identical = None
                    rgb_max_diff = None
                    rgb_mean_diff = None

                    if mode == "L":
                        gray = arr
                    elif mode == "RGB":
                        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
                        if np.array_equal(r, g) and np.array_equal(r, b):
                            rgb_identical = True
                            rgb_max_diff = 0
                            rgb_mean_diff = 0.0
                            gray = r
                        else:
                            rgb_identical = False
                            d_rg = np.abs(r.astype(np.int16) - g.astype(np.int16))
                            d_rb = np.abs(r.astype(np.int16) - b.astype(np.int16))
                            d_gb = np.abs(g.astype(np.int16) - b.astype(np.int16))
                            d_max_arr = np.maximum(np.maximum(d_rg, d_rb), d_gb)
                            rgb_max_diff = int(d_max_arr.max())
                            rgb_mean_diff = float(d_max_arr.mean())
                            gray = np.asarray(img.convert("L"))
                    else:
                        gray = np.asarray(img.convert("L"))

                    hist = np.bincount(gray.ravel(), minlength=256).astype(np.int64)
                    img_mean = float(gray.mean())
                    img_std = float(gray.std())
            except Exception as exc:
                errors.append({"zip_path": zip_path, "task": task, "error": str(exc)})
                return None

            # Cross-check with manifest.csv
            prefix = "cls" if task == "classification" else "seg"
            mrow = manifest.get(zip_path)
            if mrow is None:
                manifest_checks[f"{prefix}_manifest_missing"] += 1
            else:
                manifest_checks[f"{prefix}_manifest_matches"] += 1
                if int(mrow["width"]) != w or int(mrow["height"]) != h:
                    manifest_checks[f"{prefix}_width_height_mismatches"] += 1
                if mrow["tumor_label"] != cls:
                    manifest_checks[f"{prefix}_class_mismatches"] += 1
                if mrow["plane_label"] != plane:
                    manifest_checks[f"{prefix}_plane_mismatches"] += 1
                if mrow["sha256"].lower() != sha.lower():
                    manifest_checks[f"{prefix}_sha256_mismatches"] += 1

            rec = {
                "zip_path": zip_path,
                "basename": fn_info["basename"],
                "task": task,
                "split": split,
                "class": cls,
                "plane": plane,
                "sequence": fn_info.get("fn_sequence", "unknown"),
                "width": w,
                "height": h,
                "mode": mode,
                "format": fmt,
                "exif_orientation": int(orient) if orient is not None else None,
                "file_size_bytes": len(raw),
                "sha256": sha,
                "rgb_channels_identical": rgb_identical,
                "rgb_max_channel_diff": rgb_max_diff,
                "rgb_mean_channel_diff": rgb_mean_diff,
                "img_mean": img_mean,
                "img_std": img_std,
            }

            if task == "classification":
                hists_cls_by_class[cls] += hist
                hists_cls_by_split_class[(split, cls)] += hist
                per_img_stats_cls[cls]["mean"].append(img_mean)
                per_img_stats_cls[cls]["std"].append(img_std)
                if split == "train":
                    sample_candidates[(cls, plane)].append(rec)
            else:
                hists_seg_by_class[cls] += hist
                hists_seg_by_split_class[(split, cls)] += hist
                per_img_stats_seg[cls]["mean"].append(img_mean)
                per_img_stats_seg[cls]["std"].append(img_std)

            return rec

        for idx, p in enumerate(cls_paths, 1):
            r = process_image(p, "classification")
            if r is not None:
                records_cls.append(r)
            if idx % 2000 == 0:
                print(f"  Processed classification {idx}/{len(cls_paths)}")

        for idx, p in enumerate(seg_img_paths, 1):
            r = process_image(p, "segmentation")
            if r is not None:
                records_seg.append(r)
            if idx % 2000 == 0:
                print(f"  Processed segmentation {idx}/{len(seg_img_paths)}")

        # Check relationship between classification tumor images and segmentation images
        cls_tumor = [r for r in records_cls if r["class"] != "no_tumor"]
        cls_by_split_base = {(r["split"], r["basename"]): r for r in cls_tumor}
        seg_by_split_base = {(r["split"], r["basename"]): r for r in records_seg}
        shared_keys = set(cls_by_split_base) & set(seg_by_split_base)
        byte_identical_count = sum(
            1 for k in shared_keys if cls_by_split_base[k]["sha256"] == seg_by_split_base[k]["sha256"]
        )
        cls_only_tumor_keys = len(set(cls_by_split_base) - set(seg_by_split_base))
        seg_only_keys = len(set(seg_by_split_base) - set(cls_by_split_base))

        # Select 3 deterministic samples per class (1 axial, 1 coronal, 1 sagittal from train, near-median index)
        selected_samples: dict[str, list[dict]] = {}
        sample_images_mem: dict[str, np.ndarray] = {}
        for cls in CLASS_ORDER:
            selected_samples[cls] = []
            for plane in PLANE_ORDER:
                cands = sample_candidates[(cls, plane)]
                # Pick median index in sorted list for deterministic, non-edge sample
                chosen = cands[len(cands) // 2]
                selected_samples[cls].append(
                    {
                        "zip_path": chosen["zip_path"],
                        "basename": chosen["basename"],
                        "split": chosen["split"],
                        "class": chosen["class"],
                        "plane": chosen["plane"],
                        "width": chosen["width"],
                        "height": chosen["height"],
                        "mode": chosen["mode"],
                        "exif_orientation": chosen["exif_orientation"],
                        "img_mean": round(chosen["img_mean"], 2),
                        "img_std": round(chosen["img_std"], 2),
                    }
                )
                with Image.open(io.BytesIO(zf.read(chosen["zip_path"]))) as im:
                    sample_images_mem[chosen["zip_path"]] = np.asarray(im.convert("L"))

    # Assemble full structured profile
    cls_train = [r for r in records_cls if r["split"] == "train"]
    cls_test = [r for r in records_cls if r["split"] == "test"]
    seg_train = [r for r in records_seg if r["split"] == "train"]
    seg_test = [r for r in records_seg if r["split"] == "test"]

    # Class-specific resolution and mode breakdowns
    cls_res_by_class = {
        c: resolution_summary([r for r in records_cls if r["class"] == c]) for c in CLASS_ORDER
    }
    cls_mode_by_class = {
        c: mode_summary([r for r in records_cls if r["class"] == c]) for c in CLASS_ORDER
    }
    seg_res_by_class = {
        c: resolution_summary([r for r in records_seg if r["class"] == c]) for c in SEG_CLASS_ORDER
    }
    seg_mode_by_class = {
        c: mode_summary([r for r in records_seg if r["class"] == c]) for c in SEG_CLASS_ORDER
    }

    # Pixel intensity stats
    cls_intensity = {}
    for c in CLASS_ORDER:
        cls_intensity[c] = {
            "pooled_all_splits": hist_stats(hists_cls_by_class[c]),
            "pooled_train": hist_stats(hists_cls_by_split_class[("train", c)]),
            "pooled_test": hist_stats(hists_cls_by_split_class[("test", c)]),
            "per_image_mean_distribution": summarize_numeric(per_img_stats_cls[c]["mean"]),
            "per_image_std_distribution": summarize_numeric(per_img_stats_cls[c]["std"]),
        }

    seg_intensity = {}
    for c in SEG_CLASS_ORDER:
        seg_intensity[c] = {
            "pooled_all_splits": hist_stats(hists_seg_by_class[c]),
            "pooled_train": hist_stats(hists_seg_by_split_class[("train", c)]),
            "pooled_test": hist_stats(hists_seg_by_split_class[("test", c)]),
            "per_image_mean_distribution": summarize_numeric(per_img_stats_seg[c]["mean"]),
            "per_image_std_distribution": summarize_numeric(per_img_stats_seg[c]["std"]),
        }

    profile = {
        "dataset": "BRISC 2025 (archive.zip)",
        "scope": {
            "classification_images_analyzed": len(records_cls),
            "segmentation_images_analyzed": len(records_seg),
            "segmentation_masks_count_in_zip": len(seg_mask_paths),
            "decode_errors_count": len(errors),
            "decode_errors": errors,
        },
        "integrity_and_metadata_checks": {
            "filename_pattern_convention": "brisc2025_<split>_<index>_<class_code>_<plane_code>_<sequence>.<ext>",
            "filename_class_codes_observed": {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no_tumor"},
            "readme_discrepancy_note": "README.md documents no-tumor code as 'nt', whereas actual filenames and manifest.csv use 'no'.",
            "plane_encoding_source": "Encoded in both filenames (ax/co/sa) and manifest.csv/manifest.json (plane_code, plane_label).",
            "folder_vs_filename_class_mismatches": folder_vs_fn_class_mismatches,
            "folder_vs_filename_split_mismatches": folder_vs_fn_split_mismatches,
            "exif_orientation_tag_counts": dict(exif_orientation_counts),
            "exif_orientation_non_null_breakdown": [
                {"task": t, "class": c, "plane": p, "orientation": o, "count": cnt}
                for (t, c, p, o), cnt in sorted(exif_orientation_by_task_class_plane.items())
            ],
            "manifest_cross_check": manifest_checks,
            "classification_tumor_vs_segmentation_images_overlap": {
                "classification_tumor_images": len(cls_tumor),
                "segmentation_images": len(records_seg),
                "matching_split_and_basename": len(shared_keys),
                "byte_identical_sha256": byte_identical_count,
                "classification_tumor_only": cls_only_tumor_keys,
                "segmentation_only": seg_only_keys,
            },
        },
        "1_class_distribution": {
            "classification_task": {
                "train": class_dist_summary(Counter(r["class"] for r in cls_train), CLASS_ORDER),
                "test": class_dist_summary(Counter(r["class"] for r in cls_test), CLASS_ORDER),
                "total": class_dist_summary(Counter(r["class"] for r in records_cls), CLASS_ORDER),
            },
            "segmentation_task_images": {
                "note": "Segmentation task includes tumor-bearing slices only (no_tumor count = 0).",
                "train": class_dist_summary(Counter(r["class"] for r in seg_train), CLASS_ORDER),
                "test": class_dist_summary(Counter(r["class"] for r in seg_test), CLASS_ORDER),
                "total": class_dist_summary(Counter(r["class"] for r in records_seg), CLASS_ORDER),
            },
        },
        "2_anatomical_plane_distribution": {
            "encoded_in_filenames": True,
            "encoded_in_manifest": True,
            "classification_task": {
                "train": plane_dist_summary(cls_train, CLASS_ORDER),
                "test": plane_dist_summary(cls_test, CLASS_ORDER),
                "total": plane_dist_summary(records_cls, CLASS_ORDER),
            },
            "segmentation_task_images": {
                "train": plane_dist_summary(seg_train, SEG_CLASS_ORDER),
                "test": plane_dist_summary(seg_test, SEG_CLASS_ORDER),
                "total": plane_dist_summary(records_seg, SEG_CLASS_ORDER),
            },
        },
        "3_image_resolutions": {
            "classification_task": {
                "total": resolution_summary(records_cls),
                "train": resolution_summary(cls_train),
                "test": resolution_summary(cls_test),
                "by_class": cls_res_by_class,
            },
            "segmentation_task_images": {
                "total": resolution_summary(records_seg),
                "train": resolution_summary(seg_train),
                "test": resolution_summary(seg_test),
                "by_class": seg_res_by_class,
            },
        },
        "4_image_modes_and_channels": {
            "classification_task": {
                "total": mode_summary(records_cls),
                "train": mode_summary(cls_train),
                "test": mode_summary(cls_test),
                "by_class": cls_mode_by_class,
            },
            "segmentation_task_images": {
                "total": mode_summary(records_seg),
                "train": mode_summary(seg_train),
                "test": mode_summary(seg_test),
                "by_class": seg_mode_by_class,
            },
        },
        "5_pixel_intensity_statistics": {
            "method_note": (
                "Exact 256-bin uint8 histogram over all pixels per class. "
                "L images use single channel; RGB images with exact identical channels use R (=G=B); "
                "any RGB images with channel differences use PIL convert('L') luminance."
            ),
            "classification_task": cls_intensity,
            "segmentation_task_images": seg_intensity,
        },
        "6_sample_grid_images": {
            "selection_rule": "Deterministic: for each of the 4 classes, selected the median-indexed training image from each anatomical plane (axial, coronal, sagittal).",
            "samples": selected_samples,
        },
    }

    plot_data = {
        "hists_cls_by_class": hists_cls_by_class,
        "hists_seg_by_class": hists_seg_by_class,
        "records_cls": records_cls,
        "records_seg": records_seg,
        "selected_samples": selected_samples,
        "sample_images_mem": sample_images_mem,
    }
    return profile, plot_data, {
        "cls_train": cls_train,
        "cls_test": cls_test,
        "seg_train": seg_train,
        "seg_test": seg_test,
    }


def make_class_plane_plot(profile: dict) -> None:
    """Plot 1: Class & Anatomical Plane distribution across splits."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    # Panel A: Classification Train vs Test class counts & percentages
    ax = axes[0]
    x = np.arange(len(CLASS_ORDER))
    w = 0.36
    cls_tr = profile["1_class_distribution"]["classification_task"]["train"]["classes"]
    cls_te = profile["1_class_distribution"]["classification_task"]["test"]["classes"]
    tr_pcts = [cls_tr[c]["pct"] for c in CLASS_ORDER]
    te_pcts = [cls_te[c]["pct"] for c in CLASS_ORDER]
    tr_cnts = [cls_tr[c]["count"] for c in CLASS_ORDER]
    te_cnts = [cls_te[c]["count"] for c in CLASS_ORDER]

    b1 = ax.bar(x - w / 2, tr_pcts, width=w, label="Train (n=5,000)", color="#4c78a8")
    b2 = ax.bar(x + w / 2, te_pcts, width=w, label="Test (n=1,000)", color="#f58518")
    for rect, cnt, pct in zip(b1, tr_cnts, tr_pcts):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.5, f"{pct:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=7.5)
    for rect, cnt, pct in zip(b2, te_cnts, te_pcts):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.5, f"{pct:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER, fontsize=9)
    ax.set_ylabel("Share of Split (%)")
    ax.set_ylim(0, 38)
    ax.set_title("Classification: Class Share (Train vs Test)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Panel B: Classification Train plane composition per class (stacked %)
    ax = axes[1]
    tr_planes = profile["2_anatomical_plane_distribution"]["classification_task"]["train"]["by_class"]
    bottoms = np.zeros(len(CLASS_ORDER))
    for plane in PLANE_ORDER:
        vals = [tr_planes[c]["planes"][plane]["pct_within_class"] for c in CLASS_ORDER]
        cnts = [tr_planes[c]["planes"][plane]["count"] for c in CLASS_ORDER]
        bars = ax.bar(x, vals, bottom=bottoms, width=0.58, label=plane.capitalize(), color=PLANE_COLORS[plane])
        for rect, v, cnt, bot in zip(bars, vals, cnts, bottoms):
            if v >= 12:
                ax.text(rect.get_x() + rect.get_width() / 2, bot + v / 2, f"{v:.1f}%\n({cnt})", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        bottoms += np.array(vals)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER, fontsize=9)
    ax.set_ylabel("Within-Class Plane Share (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Classification Train: Planes per Class", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="upper right", ncol=3)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Panel C: Classification Test plane composition per class (stacked %)
    ax = axes[2]
    te_planes = profile["2_anatomical_plane_distribution"]["classification_task"]["test"]["by_class"]
    bottoms = np.zeros(len(CLASS_ORDER))
    for plane in PLANE_ORDER:
        vals = [te_planes[c]["planes"][plane]["pct_within_class"] for c in CLASS_ORDER]
        cnts = [te_planes[c]["planes"][plane]["count"] for c in CLASS_ORDER]
        bars = ax.bar(x, vals, bottom=bottoms, width=0.58, label=plane.capitalize(), color=PLANE_COLORS[plane])
        for rect, v, cnt, bot in zip(bars, vals, cnts, bottoms):
            if v >= 12:
                ax.text(rect.get_x() + rect.get_width() / 2, bot + v / 2, f"{v:.1f}%\n({cnt})", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
        bottoms += np.array(vals)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER, fontsize=9)
    ax.set_ylabel("Within-Class Plane Share (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Classification Test: Planes per Class", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="upper right", ncol=3)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("BRISC 2025: Class & Anatomical Plane Distributions (Classification Task)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_class_plane_distribution.png", bbox_inches="tight")
    plt.close(fig)


def make_resolution_plot(profile: dict, plot_data: dict) -> None:
    """Plot 2: Top-10 resolutions and W vs H scatter by class."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)

    # Left: Top-10 resolutions horizontal bar (classification_task)
    ax = axes[0]
    top10 = profile["3_image_resolutions"]["classification_task"]["total"]["top_10_resolutions"]
    labels = [t["resolution"] for t in top10][::-1]
    counts = [t["count"] for t in top10][::-1]
    pcts = [t["pct"] for t in top10][::-1]
    y = np.arange(len(labels))
    bars = ax.barh(y, counts, color="#4c78a8", height=0.68)
    max_c = max(counts) if counts else 1
    for rect, c, p in zip(bars, counts, pcts):
        ax.text(c + max_c * 0.015, rect.get_y() + rect.get_height() / 2, f"{c:,} ({p:.2f}%)", va="center", ha="left", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Image Count")
    ax.set_xlim(0, max_c * 1.28)
    ax.set_title("Top-10 Resolutions (Classification Task, n=6,000)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    # Right: Width vs Height scatter colored by class (classification_task)
    ax = axes[1]
    recs = plot_data["records_cls"]
    for cls in CLASS_ORDER:
        sub = [r for r in recs if r["class"] == cls]
        # Aggregate identical (W,H) points per class so marker size reflects count
        wh_counts = Counter((r["width"], r["height"]) for r in sub)
        ws = [k[0] for k in wh_counts]
        hs = [k[1] for k in wh_counts]
        sz = [15 + 45 * np.log1p(v) for v in wh_counts.values()]
        ax.scatter(ws, hs, s=sz, alpha=0.55, label=cls, color=CLASS_COLORS[cls], edgecolors="none")
    lims = [0, max(max(r["width"] for r in recs), max(r["height"] for r in recs)) * 1.05]
    ax.plot(lims, lims, "--", color="gray", linewidth=1, alpha=0.7, label="W = H (square)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title("Width vs Height by Class (marker size ~ log count)", fontsize=10.5, fontweight="bold")
    leg = ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    for handle in leg.legend_handles:
        if hasattr(handle, "set_sizes"):
            handle.set_sizes([48.0])
    ax.grid(alpha=0.3, linestyle="--")

    fig.suptitle("BRISC 2025: Image Resolution Profile", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_resolutions.png", bbox_inches="tight")
    plt.close(fig)


def make_intensity_histogram_plot(profile: dict, plot_data: dict) -> None:
    """Plot 3: Pixel intensity histograms per class (full log-scale + foreground linear)."""
    hists = plot_data["hists_cls_by_class"]
    bins = np.arange(256)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=160)

    # Panel A: Full 0-255 normalized probability density (log Y axis)
    ax = axes[0]
    for cls in CLASS_ORDER:
        h = hists[cls].astype(np.float64)
        density = h / h.sum()
        st = profile["5_pixel_intensity_statistics"]["classification_task"][cls]["pooled_all_splits"]
        label = f"{cls} (mean={st['mean']:.1f}, std={st['std']:.1f}, zero={st['pct_zero_eq_0']:.1f}%)"
        ax.plot(bins, np.maximum(density, 1e-7), label=label, color=CLASS_COLORS[cls], linewidth=1.7)
    ax.set_yscale("log")
    ax.set_xlim(0, 255)
    ax.set_ylim(1e-5, 1.0)
    ax.set_xlabel("Pixel Intensity (0–255)")
    ax.set_ylabel("Pixel Fraction (log scale)")
    ax.set_title("All Pixels (0–255, Log Density)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="upper right")
    ax.grid(alpha=0.3, linestyle="--")

    # Panel B: Non-zero pixels (1-255) linear density so tissue signal is clearly visible
    ax = axes[1]
    for cls in CLASS_ORDER:
        h = hists[cls][1:].astype(np.float64)
        density = h / h.sum()
        nz = profile["5_pixel_intensity_statistics"]["classification_task"][cls]["pooled_all_splits"]["nonzero_pixels"]
        label = f"{cls} (nz mean={nz['mean']:.1f}, p50={nz['p50']})"
        ax.plot(bins[1:], density, label=label, color=CLASS_COLORS[cls], linewidth=1.7)
        ax.fill_between(bins[1:], 0, density, color=CLASS_COLORS[cls], alpha=0.08)
    ax.set_xlim(1, 255)
    ax.set_xlabel("Pixel Intensity (1–255, excluding 0 background)")
    ax.set_ylabel("Non-Zero Pixel Fraction (linear)")
    ax.set_title("Foreground / Non-Zero Pixels (1–255, Linear Density)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.3, linestyle="--")

    fig.suptitle("BRISC 2025: Pixel Intensity Histograms by Class (Classification Task, n=6,000)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_intensity_histograms.png", bbox_inches="tight")
    plt.close(fig)


def make_sample_grid_plot(plot_data: dict) -> None:
    """Plot 4: 4x3 sample grid (3 images per class: axial, coronal, sagittal)."""
    selected = plot_data["selected_samples"]
    imgs = plot_data["sample_images_mem"]

    fig, axes = plt.subplots(len(CLASS_ORDER), 3, figsize=(11.5, 14.2), dpi=160)
    for row_idx, cls in enumerate(CLASS_ORDER):
        for col_idx, sample in enumerate(selected[cls]):
            ax = axes[row_idx, col_idx]
            arr = imgs[sample["zip_path"]]
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cccccc")
                spine.set_linewidth(0.8)
            short_id = sample["basename"].replace("brisc2025_", "").replace(".jpg", "")
            exif_tag = sample.get("exif_orientation")
            exif_str = f" | EXIF={exif_tag}" if exif_tag not in (None, 1) else ""
            ax.set_title(
                f"{short_id}\n{sample['plane']} | {sample['width']}x{sample['height']} | {sample['mode']}{exif_str}",
                fontsize=8.3,
                pad=4,
            )
            if col_idx == 0:
                ax.set_ylabel(cls.replace("_", " ").title(), fontsize=11, fontweight="bold", labelpad=8)

    # Column headers
    for col_idx, plane in enumerate(PLANE_ORDER):
        axes[0, col_idx].annotate(
            plane.capitalize() + " View",
            xy=(0.5, 1.24),
            xycoords="axes fraction",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#222222",
        )

    fig.suptitle("BRISC 2025: Sample MRI Grid (3 Images per Class — Axial, Coronal, Sagittal)", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(FIG_DIR / "03_sample_grid.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Expected {ZIP_PATH.resolve()} to exist.")

    print("Analyzing archive.zip in memory...")
    profile, plot_data, _ = analyze_zip()

    json_path = REPORT_DIR / "03_profile.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print(f"Wrote {json_path}")

    make_class_plane_plot(profile)
    print("Wrote outputs/figures/03_class_plane_distribution.png")

    make_resolution_plot(profile, plot_data)
    print("Wrote outputs/figures/03_resolutions.png")

    make_intensity_histogram_plot(profile, plot_data)
    print("Wrote outputs/figures/03_intensity_histograms.png")

    make_sample_grid_plot(plot_data)
    print("Wrote outputs/figures/03_sample_grid.png")

    print("Done.")


if __name__ == "__main__":
    main()
