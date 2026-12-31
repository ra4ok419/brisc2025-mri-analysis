"""Metrics shared by train/evaluate. Pure numpy/scipy/sklearn, no torch."""
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import f1_score, recall_score, roc_auc_score

CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
NO_TUMOR = 3


def dice_iou(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum()
    s = pred.sum() + gt.sum()
    u = (pred | gt).sum()
    return (1.0 if s == 0 else 2 * inter / s), (1.0 if u == 0 else inter / u)


def _surface(m):
    return m & ~binary_erosion(m)


def hd95(pred, gt, diag=None):
    """Symmetric HD95 in pixels (pooled directed distances). Empty pred -> image diagonal."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    diag = float(np.hypot(*gt.shape)) if diag is None else diag
    if not gt.any():
        return np.nan if pred.any() else 0.0
    if not pred.any():
        return diag
    sp, sg = _surface(pred), _surface(gt)
    d_to_g = distance_transform_edt(~sg)[sp]
    d_to_p = distance_transform_edt(~sp)[sg]
    return float(np.percentile(np.concatenate([d_to_g, d_to_p]), 95))


def threshold_at_spec(y_bin, score, spec=0.95):
    """Smallest-sens-loss threshold t with specificity >= spec on the given data (positive iff score > t)."""
    neg = np.asarray(score)[np.asarray(y_bin) == 0]
    return float(np.quantile(neg, spec)) if len(neg) else float("nan")


def sens_spec_at(y_bin, score, thr):
    y_bin, score = np.asarray(y_bin), np.asarray(score)
    pos, neg = score[y_bin == 1], score[y_bin == 0]
    sens = float((pos > thr).mean()) if len(pos) else np.nan
    spec = float((neg <= thr).mean()) if len(neg) else np.nan
    return sens, spec


def summarize(df, thr=None):
    """Metrics from a per-image predictions frame (columns: label_idx, pred, p_0..p_3, dice, iou, hd95, nonempty).
    NaN prob columns (model B) skip classification; NaN dice (model A) skip segmentation."""
    out = {}
    y = df["label_idx"].to_numpy()
    if df["pred"].notna().all() and df["p_0"].notna().all():
        p = df[[f"p_{i}" for i in range(4)]].to_numpy()
        pred = df["pred"].to_numpy().astype(int)
        out["macro_f1"] = float(f1_score(y, pred, average="macro", labels=range(4), zero_division=0))
        rec = recall_score(y, pred, average=None, labels=range(4), zero_division=0)
        for c, r in zip(CLASSES, rec):
            out[f"recall_{c}"] = float(r)
        try:
            out["auroc_ovr_macro"] = float(roc_auc_score(y, p / p.sum(1, keepdims=True), multi_class="ovr", average="macro", labels=range(4)))
        except ValueError:  # a class missing (e.g. in a bootstrap resample)
            out["auroc_ovr_macro"] = np.nan
        yb = (y != NO_TUMOR).astype(int)
        score = 1 - p[:, NO_TUMOR]
        if 0 < yb.sum() < len(yb):
            out["auroc_tumor_vs_no_tumor"] = float(roc_auc_score(yb, score))
        if thr is not None and np.isfinite(thr) and 0 < yb.sum() < len(yb):
            out["tumor_sens_at_thr"], out["tumor_spec_at_thr"] = sens_spec_at(yb, score, thr)
    seg = df[(df["label_idx"] != NO_TUMOR) & df["dice"].notna()]
    if len(seg):
        out["dice"], out["iou"], out["hd95"] = (float(seg[k].mean()) for k in ("dice", "iou", "hd95"))
        for i, c in enumerate(CLASSES[:3]):
            s = seg[seg["label_idx"] == i]
            if len(s):
                for k in ("dice", "iou", "hd95"):
                    out[f"{k}_{c}"] = float(s[k].mean())
    nt = df[(df["label_idx"] == NO_TUMOR) & df["nonempty"].notna()]
    if len(nt):
        out["no_tumor_nonempty_mask_share"] = float(nt["nonempty"].mean())
    return out


def bootstrap_ci(df, thr=None, n_boot=500, seed=0, alpha=0.05):
    """95% CI by resampling whole group_id clusters."""
    rng = np.random.default_rng(seed)
    idx_by_group = list(df.groupby("group_id").indices.values())
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx_by_group), len(idx_by_group))
        reps.append(summarize(df.iloc[np.concatenate([idx_by_group[i] for i in pick])], thr))
    res = pd.DataFrame(reps)
    return {k: [float(np.nanquantile(res[k], alpha / 2)), float(np.nanquantile(res[k], 1 - alpha / 2))] for k in res.columns}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, same order as input."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj
