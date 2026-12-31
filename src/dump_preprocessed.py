"""Write the deterministic preprocessing (what the model sees, before train-only augmentation) as 512x512 uint8 PNGs,
so the shortcut probes can be re-run on it.  Outside the head = 0; head pixels map [-3, 4] z-units -> 1..255.

  python src/dump_preprocessed.py --out data_preproc [--data data_clean]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from data import get_reference, load_manifest, preprocess

ROOT = Path(__file__).resolve().parents[1]  # project root, so defaults work from any folder

LO, HI = -3.0, 4.0
DATA = REF = OUT = None


def _init(data, ref, out):
    global DATA, REF, OUT
    DATA, REF, OUT = data, ref, Path(out)


def _one(row):
    split, fname, ipath = row
    x = preprocess(f"{DATA}/{ipath}", REF)
    q = np.where(x != 0, 1 + np.clip((x - LO) / (HI - LO), 0, 1) * 254, 0)  # exact 0 only outside the head (z==0 maps to ~110)
    q = np.where((x == 0) & (q == 0), 0, np.maximum(q, 1)).round().astype(np.uint8)
    p = OUT / "images" / split / fname
    Image.fromarray(q).save(p)
    return str(p.relative_to(OUT)).replace("\\", "/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data_clean"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    df = load_manifest(a.data)
    ref = get_reference(df[df.split == "train"], a.data, Path(a.out) / "_cache")  # reference CDF from ALL train images, never test
    for s in df.split.unique():
        (Path(a.out) / "images" / s).mkdir(parents=True, exist_ok=True)
    with Pool(a.workers, _init, (a.data, ref, a.out)) as pool:
        df["image_path_preproc"] = pool.map(_one, list(zip(df.split, df.filename, df.image_path)), chunksize=32)
    df.drop(columns="label_idx").to_csv(Path(a.out) / "manifest_preproc.csv", index=False)
    print(f"wrote {len(df)} images to {a.out} (manifest_preproc.csv: column image_path_preproc; masks unchanged in {a.data})")
