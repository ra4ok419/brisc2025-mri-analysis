"""Evaluate a run (predictions.csv + metrics.json) or compare runs (paired bootstrap, McNemar, Wilcoxon, Holm).

  python src/evaluate.py --run outputs/runs/C_f0_0 [--data data_clean] [--n-boot 500]
  python src/evaluate.py --run outputs/runs/C_f0_0 --mask-brain      # shortcut sanity check: only background visible
  python src/evaluate.py --compare --a outputs/runs/A_f0_0 outputs/runs/A_f0_1 --b outputs/runs/C_f0_0 outputs/runs/C_f0_1   (paired by order)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

from data import MRIDataset, load_manifest, make_splits, worker_init
from metrics import CLASSES, NO_TUMOR, bootstrap_ci, dice_iou, hd95, holm, summarize, threshold_at_spec
from models import build_model

ROOT = Path(__file__).resolve().parents[1]  # project root, so defaults work from any folder


def make_eval_loader(df, root, img_size, bs, workers, ref, device="cuda", mask_brain=False, persistent=False):
    ds = MRIDataset(df, root, img_size, train=False, ref=ref, mask_brain=mask_brain)
    return DataLoader(ds, bs, num_workers=workers, shuffle=False, worker_init_fn=worker_init, pin_memory=device == "cuda",
                      persistent_workers=persistent and workers > 0)


@torch.no_grad()
def predict(model, df, root, model_name, img_size, device, bs=8, workers=2, hd=True, ref=None, loader=None, mask_brain=False):
    """Per-image predictions frame. Segmentation is thresholded at 0.5 and compared on the native (512) grid.
    Pass `loader` (built once with make_eval_loader on the same df) to avoid respawning workers every epoch."""
    model.eval()
    rows = []
    for x, m, has, y, idx in loader or make_eval_loader(df, root, img_size, bs, workers, ref, device, mask_brain):
        with torch.autocast("cuda", enabled=device == "cuda"):
            cls, seg = model(x.to(device))
        probs = torch.softmax(cls.float(), 1).cpu().numpy() if cls is not None else None
        if seg is not None:
            seg = torch.nn.functional.interpolate(seg.float(), size=m.shape[-2:], mode="bilinear", align_corners=False)
            pm = (torch.sigmoid(seg) > 0.5).cpu().numpy()[:, 0]
        for j in range(len(idx)):
            r = {"filename": df.filename[int(idx[j])], "label_idx": int(y[j])}
            if probs is not None:
                r.update({f"p_{c}": float(probs[j, c]) for c in range(4)}, pred=int(probs[j].argmax()))
            else:
                r.update({f"p_{c}": np.nan for c in range(4)}, pred=np.nan)
            r.update(dice=np.nan, iou=np.nan, hd95=np.nan, nonempty=np.nan, nonempty_gated=np.nan)
            if seg is not None:
                r["nonempty"] = float(pm[j].any())
                r["nonempty_gated"] = float(pm[j].any() and r["pred"] != NO_TUMOR) if probs is not None else np.nan
                if has[j] > 0:
                    gt = m[j, 0].numpy() > 0.5
                    r["dice"], r["iou"] = dice_iou(pm[j], gt)
                    r["hd95"] = hd95(pm[j], gt) if hd else np.nan
            rows.append(r)
    out = pd.DataFrame(rows)
    keep = df[["filename", "label", "plane", "group_id"]]
    return keep.merge(out, on="filename").reset_index(drop=True)


def evaluate_run(run_dir, root, n_boot=500, device="cuda", workers=2):
    run_dir = Path(run_dir)
    with open(run_dir / "config.json") as f:
        cfg = json.load(f)
    ref = np.load(run_dir / "ref_cdf.npy")
    df = load_manifest(root)
    tr, va, te, tag = make_splits(df, cfg["fold"], 5, cfg["train_planes"] or None)
    model = build_model(cfg["model"], pretrained=False).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    pv = predict(model, va, root, cfg["model"], cfg["img_size"], device, cfg["batch_size"], workers, ref=ref).assign(eval_split="val")
    pt = predict(model, te, root, cfg["model"], cfg["img_size"], device, cfg["batch_size"], workers, ref=ref).assign(eval_split="test")
    pd.concat([pv, pt]).to_csv(run_dir / "predictions.csv", index=False)
    return write_metrics(run_dir, pv, pt, n_boot)


def write_metrics(run_dir, pv, pt, n_boot):
    has_cls = pv["p_0"].notna().all()
    thr = None
    if has_cls:  # threshold on validation only: score = 1 - p(no_tumor), specificity 95%
        thr = threshold_at_spec((pv.label_idx != NO_TUMOR).astype(int), 1 - pv.p_3)
        thr = thr if np.isfinite(thr) else None  # no no_tumor image in validation
    res = {"tumor_vs_no_tumor_threshold": thr, "n_val": len(pv), "n_test": len(pt)}
    for name, d in (("val", pv), ("test", pt)):
        s = summarize(d, thr)
        ng = d[(d.label_idx == NO_TUMOR) & d.nonempty_gated.notna()]
        if len(ng):
            s["no_tumor_nonempty_mask_share_gated"] = float(ng.nonempty_gated.mean())
        res[name] = s
    res["test_ci95"] = bootstrap_ci(pt, thr, n_boot)
    for plane, d in pt.groupby("plane"):  # per-plane breakdown (LOPO runs have one plane)
        res.setdefault("test_by_plane", {})[plane] = summarize(d, thr)
    with open(Path(run_dir) / "metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


def mask_brain_check(run_dir, root, n_boot=200, device="cuda", workers=2):
    """Shortcut sanity check: test-set inference with the head interior blanked (only background visible), threshold
    from the clean validation run. A shortcut-free model must fall to chance. Writes *_maskbrain files, leaves the rest."""
    run_dir = Path(run_dir)
    with open(run_dir / "config.json") as f:
        cfg = json.load(f)
    with open(run_dir / "metrics.json") as f:
        thr = json.load(f)["tumor_vs_no_tumor_threshold"]
    ref = np.load(run_dir / "ref_cdf.npy")
    _, _, te, _ = make_splits(load_manifest(root), cfg["fold"], 5, cfg["train_planes"] or None)
    model = build_model(cfg["model"], pretrained=False).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    pt = predict(model, te, root, cfg["model"], cfg["img_size"], device, cfg["batch_size"], workers, ref=ref, mask_brain=True)
    pt.assign(eval_split="test_maskbrain").to_csv(run_dir / "predictions_maskbrain.csv", index=False)
    res = {"test": summarize(pt, thr), "test_ci95": bootstrap_ci(pt, thr, n_boot), "n_test": len(pt)}
    if pt.p_0.notna().all():
        res["pred_class_counts"] = pt.pred.astype(int).value_counts().sort_index().to_dict()
    with open(run_dir / "metrics_maskbrain.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


def _load(dirs):
    fr = []
    for i, d in enumerate(dirs):
        p = pd.read_csv(Path(d) / "predictions.csv")
        p = p[p.eval_split == "test"].copy()
        p["key"] = f"{i}|" + p.filename
        fr.append(p)
    return pd.concat(fr).set_index("key")


def _boot_p(d):
    n = len(d)
    return float(min(1.0, 2 * max(min((d <= 0).sum(), (d >= 0).sum()), 1) / n))


def compare(dirs_a, dirs_b, n_boot=2000, seed=0):
    """Paired comparison B vs A on the test rows of matching runs (paired by order). Positive diff = B better
    (for hd95 the reported diff is B - A, lower is better)."""
    a, b = _load(dirs_a), _load(dirs_b)
    keys = a.index.intersection(b.index)
    a, b = a.loc[keys], b.loc[keys]
    rng = np.random.default_rng(seed)
    groups = list(a.reset_index(drop=True).groupby("group_id").indices.values())
    res, pvals = {"n_images": len(keys), "n_groups": len(groups)}, {}
    ar, br = a.reset_index(drop=True), b.reset_index(drop=True)

    def boot(metric):
        diffs = []
        for _ in range(n_boot):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            diffs.append(summarize(br.iloc[idx]).get(metric, np.nan) - summarize(ar.iloc[idx]).get(metric, np.nan))
        d = np.array(diffs)
        full = summarize(br).get(metric, np.nan) - summarize(ar).get(metric, np.nan)
        return {"diff": float(full), "ci95": [float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))]}, _boot_p(d[~np.isnan(d)])

    if a.p_0.notna().all() and b.p_0.notna().all():
        res["macro_f1"], pvals["bootstrap_macro_f1"] = boot("macro_f1")
        # Several pairs (folds/seeds) share test images, so rows are not independent: aggregate to one verdict per image
        # (majority correctness over the pairs, ties count as wrong) before McNemar.
        fn = a.filename.to_numpy()
        ca = pd.Series((a.pred == a.label_idx).to_numpy().astype(float)).groupby(fn).mean() > 0.5
        cb = pd.Series((b.pred == b.label_idx).to_numpy().astype(float)).groupby(fn).mean() > 0.5
        n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())  # a wrong b right / a right b wrong
        res["mcnemar"] = {"a_wrong_b_right": n01, "a_right_b_wrong": n10}
        pvals["mcnemar"] = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
    seg = ar.dice.notna() & br.dice.notna()
    if seg.any():
        res["dice"], pvals["bootstrap_dice"] = boot("dice")
        g = pd.DataFrame({"g": ar.group_id[seg], "da": ar.dice[seg], "db": br.dice[seg], "ha": ar.hd95[seg], "hb": br.hd95[seg]}).groupby("g").mean()
        for k, (x, y) in {"dice": ("da", "db"), "hd95": ("ha", "hb")}.items():
            dd = g[y] - g[x]
            res[f"wilcoxon_{k}"] = {"mean_group_diff": float(dd.mean()), "n_groups": len(g)}
            pvals[f"wilcoxon_{k}"] = float(stats.wilcoxon(g[x], g[y]).pvalue) if (dd != 0).any() else 1.0
    adj = holm(list(pvals.values()))
    res["p_raw"], res["p_holm"] = pvals, dict(zip(pvals, map(float, adj)))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--data", default=str(ROOT / "data_clean"))
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--mask-brain", action="store_true", help="evaluate with the head interior blanked; writes metrics_maskbrain.json")
    ap.add_argument("--a", nargs="+")
    ap.add_argument("--b", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.compare:
        assert a.a and a.b and len(a.a) == len(a.b), "--a and --b need the same number of run dirs"
        r = compare(a.a, a.b)
        print(json.dumps(r, indent=2))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(r, f, indent=2)
    elif a.mask_brain:
        print(json.dumps(mask_brain_check(a.run, a.data, min(a.n_boot, 200), "cuda" if torch.cuda.is_available() else "cpu", a.workers), indent=2))
    else:
        print(json.dumps(evaluate_run(a.run, a.data, a.n_boot, "cuda" if torch.cuda.is_available() else "cpu", a.workers), indent=2))
