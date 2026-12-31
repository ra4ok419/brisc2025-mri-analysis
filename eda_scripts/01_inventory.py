"""Step 1 - inventory and integrity for archive.zip (BRISC 2025).

Reads the zip in memory only (no extraction). Writes:
  eda_reports/01_inventory.json  - raw numbers
  eda_reports/01_inventory.md    - markdown tables generated from the same numbers

Run: python -I -X utf8 eda_scripts/01_inventory.py
"""
import collections
import csv
import hashlib
import io
import json
import os
import re
import zipfile

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ZIP_PATH = os.path.join(ROOT, "archive.zip")
REPORT_DIR = os.path.join(ROOT, "eda_reports")
PREFIX = "brisc2025/"
TREE_DEPTH = 4
CLASS_FOLDERS = ["glioma", "meningioma", "pituitary", "no_tumor"]
# README says no_tumor is "nt", but the files use "no"; both are accepted so the
# mismatch is reported as counts instead of hidden.
TUMOR_CODE = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no_tumor", "nt": "no_tumor"}
FOLDER_CODE = {"glioma": "gl", "meningioma": "me", "pituitary": "pi", "no_tumor": "no"}
NAME_RE = re.compile(
    r"^brisc2025_(train|test)_(\d{5})_(gl|me|pi|no|nt)_(ax|co|sa)_(t1)\.(jpg|png)$"
)


def ext_of(name):
    return name.rsplit(".", 1)[-1].lower() if "." in name else "(none)"


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def main():
    zf = zipfile.ZipFile(ZIP_PATH)
    all_names = [i.filename for i in zf.infolist()]
    bad_prefix = [n for n in all_names if not n.startswith(PREFIX)]
    assert not bad_prefix, f"unexpected top-level entries: {bad_prefix[:5]}"
    files = [n for n in all_names if not n.endswith("/")]
    rel = {n: n[len(PREFIX):] for n in files}
    out = {}

    # ---------- 1. directory tree ----------
    dir_stats = {}
    root_files = []
    for n in files:
        parts = rel[n].split("/")
        if len(parts) == 1:
            root_files.append({"file": parts[0], "ext": ext_of(parts[0])})
            continue
        e = ext_of(parts[-1])
        for d in range(1, min(len(parts) - 1, TREE_DEPTH) + 1):
            key = "/".join(parts[:d])
            s = dir_stats.setdefault(key, {"depth": d, "files": 0, "ext": collections.Counter()})
            s["files"] += 1
            s["ext"][e] += 1
    tree = []
    for k in sorted(dir_stats):
        s = dir_stats[k]
        tree.append({"dir": k, "depth": s["depth"], "files_recursive": s["files"],
                     "extensions": dict(sorted(s["ext"].items()))})
    out["tree"] = {"root_files": root_files, "dirs": tree}

    # ---------- 2. manifests ----------
    man = {}
    for mname in ["manifest.csv", "manifest.json"]:
        data = zf.read(PREFIX + mname)
        ref = zf.read(PREFIX + mname + ".sha256").decode("utf8").split()[0]
        man[mname] = {"sha256_matches_sidecar": sha256_hex(data) == ref}
    csv_text = zf.read(PREFIX + "manifest.csv").decode("utf8")
    csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
    man["manifest.csv"].update({"fields": list(csv_rows[0].keys()), "rows": len(csv_rows)})
    json_rows = json.loads(zf.read(PREFIX + "manifest.json").decode("utf8"))
    man["manifest.json"].update({"type": type(json_rows).__name__, "rows": len(json_rows),
                                 "fields": list(json_rows[0].keys())})
    # sample rows: first row, first segmentation image, first mask
    samples = [csv_rows[0]]
    seg_img = next(r for r in csv_rows if r["task"] == "segmentation" and r["is_mask"] == "False")
    seg_mask = next(r for r in csv_rows if r["is_mask"] == "True")
    samples += [seg_img, seg_mask]
    man["sample_rows"] = samples
    out["manifest"] = man

    # ---------- image/mask reading (single pass) ----------
    records = []  # one per image/mask file
    for n in files:
        r = rel[n]
        if not (r.startswith("classification_task/") or r.startswith("segmentation_task/")):
            continue
        data = zf.read(n)
        rec = {"path": r, "size": len(data), "sha256": sha256_hex(data), "ext": ext_of(r),
               "error": None}
        try:
            im = Image.open(io.BytesIO(data))
            im.verify()
            im = Image.open(io.BytesIO(data))
            im.load()
            rec["mode"] = im.mode
            rec["w"], rec["h"] = im.size
            if r.startswith("segmentation_task/") and "/masks/" in r:
                arr = np.asarray(im)
                uniq = [int(v) for v in np.unique(arr)]
                rec["unique"] = uniq
                rec["n_unique"] = len(uniq)
                rec["max"] = int(arr.max())
        except Exception as ex:  # noqa: BLE001 - record any decode failure
            rec["error"] = f"{type(ex).__name__}: {ex}"
        records.append(rec)

    # ---------- 3. manifest vs zip ----------
    by_path = {r["path"]: r for r in records}
    mrow = {"rows": len(csv_rows), "path_not_in_zip": 0, "size_mismatch": 0, "sha_mismatch": 0,
            "matched": 0}
    manifest_paths = set()
    for row in csv_rows:
        p = row["relative_path"].replace("\\", "/")
        manifest_paths.add(p)
        rec = by_path.get(p)
        if rec is None:
            mrow["path_not_in_zip"] += 1
            continue
        mrow["matched"] += 1
        if rec["size"] != int(row["file_size_bytes"]):
            mrow["size_mismatch"] += 1
        if rec["sha256"] != row["sha256"]:
            mrow["sha_mismatch"] += 1
    zip_media = set(by_path)
    mrow["zip_media_not_in_manifest"] = len(zip_media - manifest_paths)
    out["manifest_vs_zip"] = mrow

    # ---------- 4. broken files ----------
    broken = [{"path": r["path"], "error": r["error"]} for r in records if r["error"]]
    out["decode"] = {
        "checked": len(records),
        "broken": len(broken),
        "broken_files": broken,
        "per_folder": dict(sorted(collections.Counter(
            "/".join(r["path"].split("/")[:-1]) + (" (ok)" if r["error"] is None else " (BROKEN)")
            for r in records).items())),
    }
    size_counter = collections.Counter((r.get("w"), r.get("h"), r.get("mode"), r["ext"])
                                       for r in records if r["error"] is None)
    out["decode"]["size_mode_counts"] = [
        {"w": k[0], "h": k[1], "mode": k[2], "ext": k[3], "count": v}
        for k, v in size_counter.most_common()]
    out["decode"]["distinct_size_mode_ext_combos"] = len(size_counter)
    out["decode"]["distinct_wh_by_folder"] = {
        "/".join(f.split("/")[:3]): len({(r["w"], r["h"]) for r in records
                                         if r["error"] is None and r["path"].startswith(f)})
        for f in ["classification_task/train", "classification_task/test",
                  "segmentation_task/train/images", "segmentation_task/test/images"]}

    # duplicates by content hash
    hash_count = collections.Counter(r["sha256"] for r in records)
    cls_hashes = {r["sha256"] for r in records if r["path"].startswith("classification_task/")}
    seg_img_hashes = [r["sha256"] for r in records
                      if r["path"].startswith("segmentation_task/") and "/images/" in r["path"]]
    out["duplicates"] = {
        "distinct_sha256": len(hash_count),
        "files_in_duplicate_groups": sum(v for v in hash_count.values() if v > 1),
        "segmentation_image_hash_also_in_classification": sum(h in cls_hashes for h in seg_img_hashes),
    }

    # ---------- 5. segmentation pairing ----------
    seg_pairs = collections.Counter()
    images, masks = {}, {}
    pair_info = {}
    seg_stats = collections.defaultdict(lambda: {"images": 0, "masks": 0})
    for r in records:
        p = r["path"]
        if not p.startswith("segmentation_task/"):
            continue
        parts = p.split("/")  # segmentation_task / split / images|masks / file
        split, sub, fname = parts[1], parts[2], parts[3]
        stem = fname.rsplit(".", 1)[0]
        seg_stats[split]["images" if sub == "images" else "masks"] += 1
        bucket = images if sub == "images" else masks
        bucket.setdefault((split, stem), []).append((fname, r))

    split_names = sorted({k[0] for k in list(images) + list(masks)})
    pairing = {}
    for split in split_names:
        img_keys = {k for k in images if k[0] == split}
        msk_keys = {k for k in masks if k[0] == split}
        both = img_keys & msk_keys
        only_img = sorted(k[1] for k in img_keys - msk_keys)
        only_msk = sorted(k[1] for k in msk_keys - img_keys)
        ext_bad = []
        for k in sorted(both):
            fi = images[k][0][0]
            fm = masks[k][0][0]
            if not fi.endswith(".jpg") or not fm.endswith(".png"):
                ext_bad.append({"stem": k[1], "image_file": fi, "mask_file": fm})
        dup_img = [k[1] for k in img_keys if len(images[k]) > 1]
        dup_msk = [k[1] for k in msk_keys if len(masks[k]) > 1]
        ext_counts = collections.Counter()
        for k in img_keys:
            ext_counts["image:" + images[k][0][0].rsplit(".", 1)[1]] += 1
        for k in msk_keys:
            ext_counts["mask:" + masks[k][0][0].rsplit(".", 1)[1]] += 1
        size_mismatch = []
        for k in sorted(both):
            ri, rm = images[k][0][1], masks[k][0][1]
            if (ri.get("w"), ri.get("h")) != (rm.get("w"), rm.get("h")):
                size_mismatch.append({"stem": k[1], "image": (ri.get("w"), ri.get("h")),
                                      "mask": (rm.get("w"), rm.get("h"))})
        pairing[split] = {
            "images": len(img_keys), "masks": len(msk_keys), "paired": len(both),
            "images_without_mask": len(only_img), "masks_without_image": len(only_msk),
            "images_without_mask_names": only_img[:50],
            "masks_without_image_names": only_msk[:50],
            "extension_mismatch_pairs": len(ext_bad), "extension_mismatch_examples": ext_bad[:20],
            "duplicate_stems_images": len(dup_img), "duplicate_stems_masks": len(dup_msk),
            "extension_counts": dict(sorted(ext_counts.items())),
            "image_mask_size_mismatch": len(size_mismatch),
            "image_mask_size_mismatch_examples": size_mismatch[:20],
        }
        for k in both:
            pair_info[k] = (images[k][0][1], masks[k][0][1])
    out["segmentation_pairing"] = {"file_counts_by_split": dict(seg_stats), "per_split": pairing}

    # ---------- 5b. empty masks ----------
    empty = collections.defaultdict(lambda: {"total": 0, "empty": 0})
    empty_list = collections.defaultdict(list)
    for (split, stem), (ri, rm) in pair_info.items():
        code = stem.split("_")[-3]  # brisc2025_<split>_<idx>_<tumor>_<view>_t1
        cls = TUMOR_CODE.get(code, "UNKNOWN:" + code)
        key = f"{split}/{cls}"
        empty[key]["total"] += 1
        if rm.get("max", None) == 0:
            empty[key]["empty"] += 1
            empty_list[key].append(stem)
    # masks not in any pair (defensive; should be none)
    out["empty_masks"] = {
        "per_split_class": {k: dict(v) for k, v in sorted(empty.items())},
        "empty_stems_per_split_class": {k: sorted(v) for k, v in sorted(empty_list.items())},
    }
    mask_cat = collections.Counter()
    n_unique_dist = collections.Counter()
    mask_max_dist = collections.Counter()
    for r in records:
        if r["path"].startswith("segmentation_task/") and "/masks/" in r["path"] and not r["error"]:
            u = set(r["unique"])
            if u <= {0, 255}:
                cat = "binary {0,255}"
            elif u <= {0, 1}:
                cat = "binary {0,1}"
            else:
                cat = "non-binary (grey levels present)"
            mask_cat[(r["mode"], cat)] += 1
            n_unique_dist[r["n_unique"]] += 1
            mask_max_dist[r["max"]] += 1
    out["mask_value_summary"] = {
        "by_mode_and_category": [{"mode": k[0], "category": k[1], "count": v}
                                 for k, v in mask_cat.most_common()],
        "n_unique_values_distribution": dict(sorted(n_unique_dist.items())),
        "max_value_distribution": dict(sorted(mask_max_dist.items())),
    }

    # ---------- 6. naming convention ----------
    naming = {"classification": {}, "segmentation": {}}
    nonmatch = collections.defaultdict(list)
    fields = collections.defaultdict(collections.Counter)
    idx_by_split = collections.defaultdict(list)
    mismatch_folder = []
    for r in records:
        p = r["path"]
        task = "classification" if p.startswith("classification_task/") else "segmentation"
        fname = p.split("/")[-1]
        m = NAME_RE.match(fname)
        if not m:
            nonmatch[task].append(fname)
            continue
        split, idx, tcode, view, seq, ext = m.groups()
        fields[task + ":split"][split] += 1
        fields[task + ":tumor_code"][tcode] += 1
        fields[task + ":view"][view] += 1
        fields[task + ":sequence"][seq] += 1
        fields[task + ":ext"][ext] += 1
        idx_by_split[(task, split)].append(int(idx))
        if task == "classification":
            folder_cls = p.split("/")[2]
            folder_split = p.split("/")[1]
            if FOLDER_CODE.get(folder_cls) != tcode or folder_split != split:
                mismatch_folder.append(p)
        else:
            if p.split("/")[1] != split:
                mismatch_folder.append(p)
    for task in ["classification", "segmentation"]:
        naming[task] = {"non_matching_names": len(nonmatch[task]),
                        "non_matching_examples": nonmatch[task][:20]}
    naming["field_counts"] = {k: dict(v) for k, v in sorted(fields.items())}
    naming["index_range_by_task_split"] = {f"{t}/{s}": {"min": min(v), "max": max(v),
                                                        "distinct": len(set(v)), "count": len(v)}
                                           for (t, s), v in sorted(idx_by_split.items())}
    naming["folder_or_split_vs_filename_mismatch"] = len(mismatch_folder)
    naming["folder_or_split_vs_filename_mismatch_examples"] = mismatch_folder[:20]
    out["naming"] = naming

    # ---------- class counts (classification) ----------
    cls_counts = collections.Counter()
    for r in records:
        p = r["path"].split("/")
        if p[0] == "classification_task":
            cls_counts[(p[1], p[2])] += 1
    out["classification_counts"] = {f"{s}/{c}": v for (s, c), v in sorted(cls_counts.items())}

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, "01_inventory.json"), "w", encoding="utf8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    write_md(out)
    print("done:", len(records), "image/mask files checked; broken:", len(broken))


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def write_md(o):
    L = []
    L.append("# Step 1 - Inventory and integrity (BRISC 2025, archive.zip)\n")
    L.append("Generated by `eda_scripts/01_inventory.py` directly from `archive.zip` (read in memory, not extracted). "
             "Every number below comes from that run; raw values are in `01_inventory.json`.\n")

    L.append("## 1. Directory tree (depth <= 4, recursive file counts)\n")
    rows = [(d["dir"], d["depth"], d["files_recursive"],
             ", ".join(f"{k}: {v}" for k, v in d["extensions"].items())) for d in o["tree"]["dirs"]]
    L.append(md_table(["folder (under brisc2025/)", "depth", "files (recursive)", "extensions"], rows))
    L.append("\nRoot-level files: " + ", ".join(f"`{f['file']}`" for f in o["tree"]["root_files"]) + "\n")

    L.append("## 2. Manifests and metadata\n")
    m = o["manifest"]
    L.append(f"- `manifest.csv`: {m['manifest.csv']['rows']} rows, sha256 matches sidecar: "
             f"{m['manifest.csv']['sha256_matches_sidecar']}")
    L.append(f"- `manifest.json`: {m['manifest.json']['rows']} records (top-level {m['manifest.json']['type']}), "
             f"sha256 matches sidecar: {m['manifest.json']['sha256_matches_sidecar']}")
    L.append(f"- Fields (csv): {', '.join('`'+f+'`' for f in m['manifest.csv']['fields'])}\n")
    samples = m["sample_rows"]
    fields = list(samples[0].keys())
    rows = []
    for f in fields:
        val = [s[f] for s in samples]
        val = [v[:16] + "..." if f == "sha256" else v for v in val]
        rows.append([f"`{f}`"] + val)
    L.append("Sample rows (row 1, first segmentation image, first mask; sha256 truncated):\n")
    L.append(md_table(["field", "row 1", "seg image", "first mask"], rows))
    mv = o["manifest_vs_zip"]
    L.append(f"\nManifest vs zip: {mv['rows']} rows, {mv['matched']} matched to a zip file, "
             f"{mv['path_not_in_zip']} not in zip, size mismatches {mv['size_mismatch']}, "
             f"sha256 mismatches {mv['sha_mismatch']}, zip image/mask files not in manifest "
             f"{mv['zip_media_not_in_manifest']}.\n")

    L.append("## 3. Segmentation image-mask pairing\n")
    sp = o["segmentation_pairing"]
    rows = []
    for s, v in sorted(sp["per_split"].items()):
        rows.append([s, v["images"], v["masks"], v["paired"], v["images_without_mask"],
                     v["masks_without_image"], v["extension_mismatch_pairs"],
                     v["duplicate_stems_images"], v["duplicate_stems_masks"],
                     v["image_mask_size_mismatch"]])
    L.append(md_table(["split", "images", "masks", "paired", "image w/o mask", "mask w/o image",
                       "ext mismatch", "dup stems (img)", "dup stems (msk)", "size mismatch"], rows))
    L.append("\nExtension counts: " + "; ".join(
        f"{s}: " + ", ".join(f"{k}={v}" for k, v in sorted(v2["extension_counts"].items()))
        for s, v2 in sorted(sp["per_split"].items())) + "\n")
    for s, v in sorted(sp["per_split"].items()):
        if v["images_without_mask"] or v["masks_without_image"]:
            L.append(f"- {s}: images without mask (first 50): {v['images_without_mask_names']}; "
                     f"masks without image (first 50): {v['masks_without_image_names']}")
    if all(not (v["images_without_mask"] or v["masks_without_image"]) for v in sp["per_split"].values()):
        L.append("- No names missing on either side in any split.")
    L.append("")

    L.append("## 4. Decode check (Pillow verify + load)\n")
    d = o["decode"]
    L.append(f"Checked {d['checked']} image/mask files; **broken: {d['broken']}**.\n")
    if d["broken_files"]:
        L.append(md_table(["path", "error"], [(b["path"], b["error"]) for b in d["broken_files"]]))
        L.append("")
    L.append(md_table(["folder", "result count"], [(k, v) for k, v in d["per_folder"].items()]))
    L.append("")
    L.append(f"Size / mode / format: {d['distinct_size_mode_ext_combos']} distinct (w, h, mode, ext) combinations. "
             "Distinct (w, h) per folder: " + ", ".join(f"`{k}`={v}" for k, v in d["distinct_wh_by_folder"].items())
             + ". Top 15 combinations (full list in the JSON):\n")
    L.append(md_table(["w", "h", "mode", "ext", "count"],
                      [(x["w"], x["h"], x["mode"], x["ext"], x["count"]) for x in d["size_mode_counts"][:15]]))
    L.append("")
    dup = o["duplicates"]
    L.append(f"Content duplicates: {dup['distinct_sha256']} distinct sha256 across all image/mask files; "
             f"{dup['files_in_duplicate_groups']} files sit in duplicate groups. "
             f"{dup['segmentation_image_hash_also_in_classification']} segmentation images have a byte-identical "
             f"twin in classification_task.\n")

    L.append("## 5. Empty masks (all pixels 0)\n")
    em = o["empty_masks"]["per_split_class"]
    L.append(md_table(["split/class", "masks (paired)", "empty masks"],
                      [(k, v["total"], v["empty"]) for k, v in em.items()]))
    L.append("")
    for k, v in o["empty_masks"]["empty_stems_per_split_class"].items():
        L.append(f"- {k} empty stems ({len(v)}): " + (", ".join(v[:30]) + (" ..." if len(v) > 30 else "")))
    L.append("")
    ms = o["mask_value_summary"]
    L.append("Mask pixel content (all masks, full value sets in the JSON):\n")
    L.append(md_table(["mode", "category", "masks"],
                      [(x["mode"], x["category"], x["count"]) for x in ms["by_mode_and_category"]]))
    L.append("")
    L.append("Distinct pixel values per mask: " +
             ", ".join(f"{k} values: {v} masks" for k, v in ms["n_unique_values_distribution"].items()) + ".")
    L.append("")
    L.append("Max pixel value per mask: " +
             ", ".join(f"{k}: {v}" for k, v in ms["max_value_distribution"].items()) + ".\n")

    L.append("## 6. Filename convention\n")
    L.append("Observed pattern: `brisc2025_<split>_<index>_<tumor>_<view>_<sequence>.<ext>`, checked with the regex "
             "`brisc2025_(train|test)_(\\d{5})_(gl|me|pi|nt)_(ax|co|sa)_(t1)\\.(jpg|png)`.\n")
    n = o["naming"]
    L.append(f"Non-matching names: classification {n['classification']['non_matching_names']}, "
             f"segmentation {n['segmentation']['non_matching_names']}. "
             f"Folder/split vs filename mismatches: {n['folder_or_split_vs_filename_mismatch']}.\n")
    rows = []
    for k, v in n["field_counts"].items():
        rows.append([k, ", ".join(f"{a}={b}" for a, b in v.items())])
    L.append(md_table(["field", "value counts"], rows))
    L.append("")
    L.append(md_table(["task/split", "index min", "index max", "distinct", "count"],
                      [(s, v["min"], v["max"], v["distinct"], v["count"])
                       for s, v in n["index_range_by_task_split"].items()]))
    L.append("")
    L.append("Tumor code note: the README documents `nt` for no-tumor, but the files use `no` "
             "(see tumor_code counts above, which show whether `nt` occurs at all).\n")
    L.append("Classification counts (split/folder):\n")
    L.append(md_table(["split/class", "images"], list(o["classification_counts"].items())))
    L.append("")
    with open(os.path.join(REPORT_DIR, "01_inventory.md"), "w", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
