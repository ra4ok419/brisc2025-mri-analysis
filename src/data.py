"""Manifest -> splits -> deterministic preprocessing (head mask, foreground normalisation, CDF matching) -> Dataset.

Deterministic part (identical at train/val/test): head_mask -> hard-zero outside -> clip p1..p99.5 of head pixels ->
z-score over head pixels -> optional quantile matching to a reference CDF built from TRAIN images only.
Train-only part: augment() works on the raw uint8 image before the deterministic part.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from metrics import CLASSES

FOLD_SEED = 42  # fold assignment is fixed, independent of the training seed
QS = np.linspace(0, 1, 201)  # landmarks of the reference CDF


def load_manifest(root):
    df = pd.read_csv(f"{root}/manifest_clean.csv", keep_default_na=False)
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})
    assert df["label_idx"].notna().all(), "unknown label in manifest"
    df["label_idx"] = df["label_idx"].astype(int)
    df["group_id"] = df["group_id"].astype(str)
    return df


def make_splits(df, fold=0, k=5, train_planes=None, test_split="test"):
    """Returns (train, val, test, tag). Val = fold `fold` of StratifiedGroupKFold(by label, group_id) on the train pool.
    With train_planes (LOPO): the pool is train-split images of those planes, test = test-split images of the other planes."""
    pool = df[df["split"] == "train"]
    test = df[df["split"] == test_split]
    tag = f"f{fold}"
    if train_planes:
        pool = pool[pool["plane"].isin(train_planes)]
        held = sorted(set(df["plane"]) - set(train_planes))
        test = test[test["plane"].isin(held)]
        tag = "lopo-" + "+".join(held)
    pool = pool.reset_index(drop=True)
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=FOLD_SEED)
    tr, va = list(skf.split(pool, pool["label_idx"], pool["group_id"]))[fold]
    assert not set(pool.group_id[tr]) & set(pool.group_id[va]), "group leakage between train and val"
    return pool.iloc[tr].reset_index(drop=True), pool.iloc[va].reset_index(drop=True), test.reset_index(drop=True), tag


# ---------------------------------------------------------------- deterministic preprocessing

def _fill_holes(fg):
    """Same as ndimage.binary_fill_holes (4-connected border labelling), faster."""
    lbl, n = ndimage.label(~fg)
    if n == 0:
        return np.ones_like(fg)
    border = np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
    lut = np.zeros(n + 1, bool)
    lut[border[border != 0]] = True
    lut[0] = False
    return ~lut[lbl]


def head_mask(img, dilate=4):
    """Filled head mask: blur(sigma 2) > max(10, 0.06*p99.5), holes filled, dilated by ~4 px (at 512)."""
    blur = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2)
    m = _fill_holes(blur > max(10.0, 0.06 * float(np.percentile(blur, 99.5))))
    d = max(1, int(round(dilate * img.shape[0] / 512)))
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * d + 1,) * 2, np.uint8)).astype(bool)


def _zscore_head(img, m):
    v = img[m].astype(np.float32)
    lo, hi = np.percentile(v, [1, 99.5])
    v = np.clip(v, lo, hi)
    return (v - v.mean()) / (v.std() + 1e-6)


def preprocess_array(img, ref=None):
    """uint8 HxW -> float32 HxW. Zero outside the head; inside: clipped, z-scored, optionally CDF-matched to `ref`."""
    out = np.zeros(img.shape, np.float32)
    m = head_mask(img)
    if m.sum() < 2:  # degenerate image (e.g. interior blanked): constant zero input
        return out
    z = _zscore_head(img, m)
    if ref is not None:  # piecewise-linear landmark matching (Nyul-style) to the reference CDF
        z = np.interp(z, np.quantile(z, QS), ref).astype(np.float32)
    out[m] = z
    return out


def preprocess(path, ref=None):
    """Deterministic part only, from a PNG path."""
    return preprocess_array(np.array(Image.open(path).convert("L")), ref)


def reference_cdf(df, root, n=1500, seed=0):
    """Mean quantile curve of z-scored head pixels over (up to n) images of `df`. Pass TRAIN images only."""
    rows = df.sample(min(n, len(df)), random_state=seed)
    q = []
    for p in rows.image_path:
        img = np.array(Image.open(f"{root}/{p}").convert("L"))
        m = head_mask(img)
        if m.sum() >= 2:
            q.append(np.quantile(_zscore_head(img, m), QS))
    return np.mean(q, 0).astype(np.float32)


def get_reference(train_df, root, cache_dir, n=1500):
    """Cached reference CDF keyed by the exact list of train filenames."""
    key = hashlib.md5((",".join(sorted(train_df.filename)) + f"|{n}").encode()).hexdigest()[:12]
    p = Path(cache_dir) / f"refcdf_{key}.npy"
    if p.exists():
        return np.load(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    ref = reference_cdf(train_df, root, n)
    np.save(p, ref)
    return ref


# ---------------------------------------------------------------- train-only augmentation (raw uint8 in/out)

def _jpeg(img, rng):
    dx, dy = rng.integers(1, 8, 2) * rng.choice([-1, 1], 2)  # break the 8x8 block phase
    s = img.shape[0]
    fwd = np.float32([[1, 0, dx], [0, 1, dy]])
    back = np.float32([[1, 0, -dx], [0, 1, -dy]])
    sh = cv2.warpAffine(img, fwd, (s, s), flags=cv2.INTER_NEAREST)
    _, buf = cv2.imencode(".jpg", sh, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 96))])
    return cv2.warpAffine(cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE), back, (s, s), flags=cv2.INTER_NEAREST)


def augment(img, mask, rng):
    """img uint8 HxW, mask uint8 HxW {0,1}. Geometry is applied to both (mask nearest); the rest to the image only."""
    s = img.shape[0]
    if rng.random() < 0.9:  # rotate +-15, anisotropic scale 0.85-1.15 per axis, zoom 0.85-1.15, translate +-8%
        R = cv2.getRotationMatrix2D((0, 0), rng.uniform(-15, 15), 1.0)[:, :2]
        A = R @ np.diag(rng.uniform(0.85, 1.15, 2) * rng.uniform(0.85, 1.15))
        c = np.float32([s / 2, s / 2])
        M = np.c_[A, c - A @ c + rng.uniform(-0.08, 0.08, 2) * s].astype(np.float32)
        img = cv2.warpAffine(img, M, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mask = cv2.warpAffine(mask, M, (s, s), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    hm = head_mask(img)
    x = img.astype(np.float32)
    if rng.random() < 0.5:  # random downscale-upscale
        k = max(8, int(s * rng.uniform(0.45, 1.0)))
        down = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC][rng.integers(3)]
        up = [cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST][rng.integers(3)]
        x = cv2.resize(cv2.resize(x, (k, k), interpolation=down), (s, s), interpolation=up)
    if rng.random() < 0.5:  # smooth multiplicative bias field
        x = x * np.exp(cv2.resize(rng.normal(0, 0.25, (4, 4)).astype(np.float32), (s, s), interpolation=cv2.INTER_CUBIC))
    if rng.random() < 0.5:  # gamma 0.6-1.6
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** rng.uniform(0.6, 1.6)
    if rng.random() < 0.4:  # blur sigma 0.3-1.8
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.8))
    if rng.random() < 0.5:  # noise inside the head only
        x = x + rng.normal(0, rng.uniform(0.01, 0.05) * 255, x.shape).astype(np.float32) * hm
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        x = _jpeg(x, rng)
    return x, mask


class MRIDataset(Dataset):
    """train=True: augment raw image, then the deterministic preprocessing. train=False: deterministic only.
    mask_brain=True (sanity check): the head interior is blanked before preprocessing, only background remains."""

    def __init__(self, df, root, img_size=512, train=False, flips=False, seed=0, ref=None, mask_brain=False):
        self.df, self.root, self.img_size, self.train = df.reset_index(drop=True), root, img_size, train
        self.flips, self.ref, self.mask_brain = flips, ref, mask_brain
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = np.array(Image.open(f"{self.root}/{r.image_path}").convert("L"))
        has = bool(r.mask_path)
        mask = (np.array(Image.open(f"{self.root}/{r.mask_path}").convert("L")) >= 128).astype(np.uint8) if has else np.zeros_like(img)
        if self.mask_brain:
            img = np.where(head_mask(img), 0, img).astype(np.uint8)
        if self.train:  # train works at img_size (GT mask follows); eval keeps the native-size GT mask
            if img.shape[:2] != (self.img_size,) * 2:
                s = (self.img_size, self.img_size)
                img, mask = cv2.resize(img, s, interpolation=cv2.INTER_LINEAR), cv2.resize(mask, s, interpolation=cv2.INTER_NEAREST)
            if self.flips and self.rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            img, mask = augment(np.ascontiguousarray(img), np.ascontiguousarray(mask), self.rng)
        elif img.shape[:2] != (self.img_size,) * 2:
            img = cv2.resize(img, (self.img_size,) * 2, interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(np.repeat(preprocess_array(img, self.ref)[None], 3, 0))
        return x, torch.from_numpy(mask[None].astype(np.float32)), torch.tensor(float(has)), torch.tensor(int(r.label_idx)), i


def worker_init(worker_id):
    ds = torch.utils.data.get_worker_info().dataset
    ds.rng = np.random.default_rng([torch.initial_seed() % (2**32), worker_id])  # distinct stream per worker
