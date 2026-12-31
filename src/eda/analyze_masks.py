import io
import json
import os
import re
import zipfile
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ZIP_PATH = os.path.join(ROOT, "archive.zip")
OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CLASS_MAP = {
    "gl": "glioma",
    "me": "meningioma",
    "pi": "pituitary",
    "no": "no_tumor",
}
PLANE_MAP = {
    "ax": "axial",
    "co": "coronal",
    "sa": "sagittal",
}

FNAME_RE = re.compile(
    r"^brisc2025_(train|test)_(\d+)_([a-z]+)_([a-z]+)_t1\.(png|jpg)$"
)


def summarize_series(vals: np.ndarray) -> dict:
    if len(vals) == 0:
        return {"count": 0}
    return {
        "count": int(len(vals)),
        "min": float(np.min(vals)),
        "p05": float(np.percentile(vals, 5)),
        "p25": float(np.percentile(vals, 25)),
        "median": float(np.median(vals)),
        "mean": float(np.mean(vals)),
        "p75": float(np.percentile(vals, 75)),
        "p95": float(np.percentile(vals, 95)),
        "max": float(np.max(vals)),
        "std": float(np.std(vals)),
    }


def main():
    records = []
    mode_counts = Counter()
    all_unique_vals = set()
    non_binary_examples = []
    res_mismatches = []
    missing_images = []

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = set(zf.namelist())
        mask_paths = sorted(
            n for n in names
            if n.startswith("brisc2025/segmentation_task/")
            and "/masks/" in n
            and not n.endswith("/")
        )
        image_paths = set(
            n for n in names
            if n.startswith("brisc2025/segmentation_task/")
            and "/images/" in n
            and not n.endswith("/")
        )

        # Check if any image lacks a mask
        expected_masks = {
            p.replace("/images/", "/masks/").rsplit(".", 1)[0] + ".png"
            for p in image_paths
        }
        images_without_mask = sorted(expected_masks - set(mask_paths))

        struct_8 = np.ones((3, 3), dtype=int)
        struct_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)

        for mpath in mask_paths:
            fname = mpath.rsplit("/", 1)[-1]
            split_dir = mpath.split("/")[2]  # train or test
            m = FNAME_RE.match(fname)
            if m:
                f_split, idx_str, cls_code, plane_code, _ = m.groups()
                cls_name = CLASS_MAP.get(cls_code, cls_code)
                plane_name = PLANE_MAP.get(plane_code, plane_code)
            else:
                f_split, cls_name, plane_name = split_dir, "unknown", "unknown"

            ipath = mpath.replace("/masks/", "/images/").rsplit(".", 1)[0] + ".jpg"
            has_image = ipath in image_paths
            if not has_image:
                missing_images.append(mpath)

            with zf.open(mpath) as mf:
                m_img = Image.open(io.BytesIO(mf.read()))
                mode_counts[m_img.mode] += 1
                m_w, m_h = m_img.size
                m_arr = np.asarray(m_img)

            # Handle multi-channel masks if any
            if m_arr.ndim == 3:
                channels_equal = bool(
                    np.all(m_arr[:, :, 0] == m_arr[:, :, 1])
                    and np.all(m_arr[:, :, 0] == m_arr[:, :, 2])
                )
                m_gray = m_arr[:, :, 0]
            else:
                channels_equal = True
                m_gray = m_arr

            img_w, img_h = None, None
            res_match = None
            if has_image:
                with zf.open(ipath) as imf:
                    im = Image.open(io.BytesIO(imf.read()))
                    img_w, img_h = im.size
                    res_match = (m_w == img_w) and (m_h == img_h)
                    if not res_match:
                        res_mismatches.append({
                            "mask": mpath,
                            "mask_size": [m_w, m_h],
                            "image_size": [img_w, img_h],
                        })

            uniq = np.unique(m_gray)
            uniq_list = [int(x) for x in uniq]
            all_unique_vals.update(uniq_list)

            uniq_set = set(uniq_list)
            is_strict_0_255 = uniq_set.issubset({0, 255})
            is_strict_0_1 = uniq_set.issubset({0, 1})
            has_intermediate = not is_strict_0_255 and not is_strict_0_1

            if has_intermediate and len(non_binary_examples) < 10:
                non_binary_examples.append({
                    "mask": mpath,
                    "n_unique": len(uniq_list),
                    "unique_sample": uniq_list[:20],
                })

            total_px = int(m_gray.size)
            fg_gt0 = m_gray > 0
            fg_ge128 = m_gray >= 128

            area_frac_gt0 = float(np.sum(fg_gt0) / total_px)
            area_frac_ge128 = float(np.sum(fg_ge128) / total_px)

            _, n_cc_8 = ndimage.label(fg_gt0, structure=struct_8)
            _, n_cc_4 = ndimage.label(fg_gt0, structure=struct_4)
            _, n_cc_8_ge128 = ndimage.label(fg_ge128, structure=struct_8)

            records.append({
                "mask_path": mpath,
                "image_path": ipath if has_image else None,
                "filename": fname,
                "split": split_dir,
                "class": cls_name,
                "plane": plane_name,
                "mode": m_img.mode,
                "channels_equal": channels_equal,
                "width": m_w,
                "height": m_h,
                "img_width": img_w,
                "img_height": img_h,
                "res_match": res_match,
                "n_unique": len(uniq_list),
                "is_strict_0_255": is_strict_0_255,
                "is_strict_0_1": is_strict_0_1,
                "has_intermediate": has_intermediate,
                "is_all_zero": uniq_set == {0},
                "is_all_255": uniq_set == {255},
                "area_frac_gt0": area_frac_gt0,
                "area_frac_ge128": area_frac_ge128,
                "n_cc_8": int(n_cc_8),
                "n_cc_4": int(n_cc_4),
                "n_cc_8_ge128": int(n_cc_8_ge128),
            })

    df = pd.DataFrame(records)

    # Aggregations
    summary = {
        "total_masks": int(len(df)),
        "total_images": int(len(image_paths)),
        "missing_images_count": int(len(missing_images)),
        "images_without_mask_count": int(len(images_without_mask)),
        "mask_modes": dict(mode_counts),
        "all_channels_equal_count": int(df["channels_equal"].sum()),
        "resolution_match_count": int(df["res_match"].sum()),
        "resolution_mismatch_count": int(len(res_mismatches)),
        "resolution_mismatches": res_mismatches[:20],
        "unique_pixel_values_global_count": int(len(all_unique_vals)),
        "unique_pixel_values_global": sorted(all_unique_vals),
        "strict_0_255_count": int(df["is_strict_0_255"].sum()),
        "strict_0_1_count": int(df["is_strict_0_1"].sum()),
        "has_intermediate_count": int(df["has_intermediate"].sum()),
        "all_zero_masks_count": int(df["is_all_zero"].sum()),
        "all_255_masks_count": int(df["is_all_255"].sum()),
        "non_binary_examples": non_binary_examples,
        "area_fraction_gt0": {
            "overall": summarize_series(df["area_frac_gt0"].values),
            "by_split": {
                k: summarize_series(g["area_frac_gt0"].values)
                for k, g in df.groupby("split")
            },
            "by_class": {
                k: summarize_series(g["area_frac_gt0"].values)
                for k, g in df.groupby("class")
            },
            "by_plane": {
                k: summarize_series(g["area_frac_gt0"].values)
                for k, g in df.groupby("plane")
            },
            "by_split_class": {
                f"{s}/{c}": summarize_series(g["area_frac_gt0"].values)
                for (s, c), g in df.groupby(["split", "class"])
            },
        },
        "area_fraction_ge128": {
            "overall": summarize_series(df["area_frac_ge128"].values),
            "by_split": {
                k: summarize_series(g["area_frac_ge128"].values)
                for k, g in df.groupby("split")
            },
            "by_class": {
                k: summarize_series(g["area_frac_ge128"].values)
                for k, g in df.groupby("class")
            },
            "by_plane": {
                k: summarize_series(g["area_frac_ge128"].values)
                for k, g in df.groupby("plane")
            },
        },
        "connected_components_8conn_gt0": {
            "overall": summarize_series(df["n_cc_8"].values),
            "value_counts": {
                str(int(k)): int(v)
                for k, v in df["n_cc_8"].value_counts().sort_index().items()
            },
            "by_class_mean_max": {
                k: {
                    "mean": float(g["n_cc_8"].mean()),
                    "median": float(g["n_cc_8"].median()),
                    "max": int(g["n_cc_8"].max()),
                    "gt1_count": int((g["n_cc_8"] > 1).sum()),
                }
                for k, g in df.groupby("class")
            },
        },
        "connected_components_4conn_gt0": {
            "overall": summarize_series(df["n_cc_4"].values),
            "value_counts": {
                str(int(k)): int(v)
                for k, v in df["n_cc_4"].value_counts().sort_index().items()
            },
        },
        "connected_components_8conn_ge128": {
            "overall": summarize_series(df["n_cc_8_ge128"].values),
            "value_counts": {
                str(int(k)): int(v)
                for k, v in df["n_cc_8_ge128"].value_counts().sort_index().items()
            },
        },
        "resolution_distribution": {
            f"{w}x{h}": int(cnt)
            for (w, h), cnt in df.groupby(["width", "height"]).size().items()
        },
    }

    with open(os.path.join(OUT_DIR, "04_masks.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot 1: Histogram of tumor area fraction
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(df["area_frac_gt0"] * 100.0, bins=50, color="#2b6cb0", edgecolor="white", alpha=0.85)
    axes[0].axvline(df["area_frac_gt0"].median() * 100.0, color="#e53e3e", linestyle="--", linewidth=1.5,
                    label=f"Median: {df['area_frac_gt0'].median()*100:.2f}%")
    axes[0].axvline(df["area_frac_gt0"].mean() * 100.0, color="#dd6b20", linestyle=":", linewidth=1.5,
                    label=f"Mean: {df['area_frac_gt0'].mean()*100:.2f}%")
    axes[0].set_title("Tumor Area Fraction (Overall, >0)")
    axes[0].set_xlabel("Tumor Area (% of image)")
    axes[0].set_ylabel("Mask Count")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    colors = {"glioma": "#e53e3e", "meningioma": "#38a169", "pituitary": "#805ad5"}
    for cls_name, g in df.groupby("class"):
        axes[1].hist(
            g["area_frac_gt0"] * 100.0,
            bins=40,
            alpha=0.5,
            label=f"{cls_name} (n={len(g)}, med={g['area_frac_gt0'].median()*100:.2f}%)",
            color=colors.get(cls_name, None),
            density=True,
        )
    axes[1].set_title("Tumor Area Fraction Density by Class")
    axes[1].set_xlabel("Tumor Area (% of image)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "04_area_fraction_hist.png"), dpi=150)
    plt.close(fig)

    # Plot 2: Grid of 6 image + mask overlays (2 per class, diverse planes)
    picks = []
    for cls_name, plane_pair in [
        ("glioma", "axial"),
        ("glioma", "coronal"),
        ("meningioma", "sagittal"),
        ("meningioma", "axial"),
        ("pituitary", "sagittal"),
        ("pituitary", "coronal"),
    ]:
        sub = df[(df["class"] == cls_name) & (df["plane"] == plane_pair)]
        if len(sub) == 0:
            sub = df[df["class"] == cls_name]
        # Pick median-ish area fraction example
        sub_sorted = sub.sort_values("area_frac_gt0")
        picks.append(sub_sorted.iloc[len(sub_sorted) // 2])

    fig, axes = plt.subplots(2, 3, figsize=(14, 9.5))
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for ax, row in zip(axes.flat, picks):
            with zf.open(row["image_path"]) as imf:
                img = np.asarray(Image.open(io.BytesIO(imf.read())).convert("RGB"))
            with zf.open(row["mask_path"]) as mf:
                msk = np.asarray(Image.open(io.BytesIO(mf.read())))
                if msk.ndim == 3:
                    msk = msk[:, :, 0]
            overlay = img.copy()
            fg = msk > 0
            # Red tint on tumor region
            overlay[fg, 0] = np.clip(0.55 * overlay[fg, 0] + 0.45 * 255, 0, 255).astype(np.uint8)
            overlay[fg, 1] = np.clip(0.55 * overlay[fg, 1], 0, 255).astype(np.uint8)
            overlay[fg, 2] = np.clip(0.55 * overlay[fg, 2], 0, 255).astype(np.uint8)

            ax.imshow(overlay)
            ax.contour(fg.astype(float), levels=[0.5], colors=["yellow"], linewidths=1.0)
            ax.set_title(
                f"{row['class']} | {row['plane']} ({row['split']})\n"
                f"area={row['area_frac_gt0']*100:.2f}%, cc8={row['n_cc_8']}, {row['width']}x{row['height']}",
                fontsize=9,
            )
            ax.axis("off")

    plt.suptitle("BRISC 2025 Segmentation Task: Sample Image + Mask Overlays", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "04_overlays_grid.png"), dpi=150)
    plt.close(fig)

    print("DONE. Summary keys:", list(summary.keys()))
    print("Total masks:", summary["total_masks"])
    print("Non-binary masks:", summary["has_intermediate_count"])
    print("Resolution mismatches:", summary["resolution_mismatch_count"])


if __name__ == "__main__":
    main()
