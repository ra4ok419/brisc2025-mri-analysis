"""Analysis of the leave-one-plane-out (LOPO) block, seed 0: A (classifier), B (U-Net), C (multi-task).
CPU only, read-only on runs/.  Two stages (the venv has torch/sklearn, the system python has matplotlib/markdown):

  .venv\\Scripts\\python src/eda/13_analyze.py stats     -> outputs/13_results.json, 13_per_image.csv, 13_compare.json
  python -I src/eda/13_analyze.py report                  -> outputs/13_results_lopo.md, 13_*.png, 13_html_*.html
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "outputs"
FIG = R / "figures"
RUNS = R / "runs"
PLANES = ["axial", "coronal", "sagittal"]
MODELS = "ABC"
CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
N_BOOT = 2000


def run_dir(m, pl):
    return RUNS / f"{m}_lopo-{pl}_0"


# ------------------------------------------------------------------------------------------------ stage 1
def stats():
    import numpy as np
    import pandas as pd
    from PIL import Image

    sys.path.insert(0, str(ROOT / "src"))
    import evaluate as ev
    from data import head_mask, load_manifest, make_splits
    from metrics import NO_TUMOR, summarize

    out = {"n_boot": N_BOOT}
    man = load_manifest(ROOT / "data_clean")

    # ---- 0) leakage / held-out-plane assertions from manifest + config
    chk = []
    for pl in PLANES:
        for m in MODELS:
            with open(run_dir(m, pl) / "config.json") as f:
                cfg = json.load(f)
            tr, va, te, tag = make_splits(man, cfg["fold"], 5, cfg["train_planes"])
            assert tag == f"lopo-{pl}" and cfg["train_planes"] == [p for p in PLANES if p != pl]
            assert set(tr.plane) | set(va.plane) == set(cfg["train_planes"]) and pl not in set(tr.plane) | set(va.plane)
            assert set(te.plane) == {pl} and (te.split == "test").all() and (tr.split == "train").all()
            assert not (set(tr.group_id) | set(va.group_id)) & set(te.group_id), "group overlap train/val vs test"
            assert not (set(tr.filename) | set(va.filename)) & set(te.filename)
            pr = pd.read_csv(run_dir(m, pl) / "predictions.csv")
            assert set(pr[pr.eval_split == "test"].filename) == set(te.filename) and len(pr[pr.eval_split == "test"]) == len(te)
            assert pr[pr.eval_split == "test"].plane.eq(pl).all()
            chk.append({"model": m, "heldout": pl, "train_planes": cfg["train_planes"], "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                        "train_images_in_heldout_plane": int((tr.plane == pl).sum()) + int((va.plane == pl).sum()),
                        "train_pituitary": int((tr.label == "pituitary").sum()), "test_pituitary": int((te.label == "pituitary").sum())})
    out["leakage_check"] = chk

    # ---- 1) tidy per-image table (test rows of all 9 runs) with GT tumor area
    area = {}
    for r in man[(man.split == "test") & (man.mask_path != "")].itertuples():
        area[r.filename] = int((np.array(Image.open(ROOT / "data_clean" / r.mask_path).convert("L")) >= 128).sum())
    rows = []
    for pl in PLANES:
        for m in MODELS:
            p = pd.read_csv(run_dir(m, pl) / "predictions.csv")
            p = p[p.eval_split == "test"].copy()
            p["model"], p["heldout"] = m, pl
            p["area"] = p.filename.map(area)
            rows.append(p)
    per = pd.concat(rows, ignore_index=True)
    # size quartiles from the pooled tumour test images (same cut-offs for every model/plane)
    base = per[(per.model == "B") & (per.label_idx != NO_TUMOR)].area
    qs = base.quantile([.25, .5, .75]).to_numpy()
    per["size_q"] = np.where(per.area.isna(), -1, np.searchsorted(qs, per.area.to_numpy(), side="right"))
    out["size_quartile_cuts_px"] = [float(x) for x in qs]
    per.to_csv(R / "13_per_image.csv", index=False)

    # ---- 2) per-run metrics straight from metrics.json (verification of the quick numbers) + CIs
    mets = {}
    for pl in PLANES:
        for m in MODELS:
            with open(run_dir(m, pl) / "metrics.json") as f:
                j = json.load(f)
            with open(run_dir(m, pl) / "metrics_maskbrain.json") as f:
                mb = json.load(f)
            mets[f"{m}_{pl}"] = {"test": j["test"], "ci": j["test_ci95"], "val": j["val"], "thr": j["tumor_vs_no_tumor_threshold"], "maskbrain": mb}
    out["metrics"] = mets

    # ---- 3) paired comparisons: official evaluate.compare + extra paired bootstrap metrics
    def dirs(m, pls):
        return [run_dir(m, pl) for pl in pls]

    def paired_boot(a, b, metrics, n=N_BOOT, seed=0):
        """a,b: aligned frames (same rows). Resample group_id clusters; diff = b - a."""
        rng = np.random.default_rng(seed)
        groups = list(a.reset_index(drop=True).groupby("group_id").indices.values())
        ar, br = a.reset_index(drop=True), b.reset_index(drop=True)
        full = {k: summarize(br).get(k, np.nan) - summarize(ar).get(k, np.nan) for k in metrics}
        reps = {k: [] for k in metrics}
        for _ in range(n):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            sa, sb = summarize(ar.iloc[idx]), summarize(br.iloc[idx])
            for k in metrics:
                reps[k].append(sb.get(k, np.nan) - sa.get(k, np.nan))
        res = {}
        for k in metrics:
            d = np.array(reps[k])
            d = d[~np.isnan(d)]
            res[k] = {"diff": float(full[k]), "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                      "p_boot": float(min(1.0, 2 * max(min((d <= 0).sum(), (d >= 0).sum()), 1) / max(len(d), 1)))}
        return res

    def aligned(m1, m2, pls):
        a = pd.concat([per[(per.model == m1) & (per.heldout == pl)] for pl in pls]).reset_index(drop=True)
        b = pd.concat([per[(per.model == m2) & (per.heldout == pl)] for pl in pls]).reset_index(drop=True)
        assert (a.filename == b.filename).all()
        return a, b

    cmp = {}
    for scope, pls in [(pl, [pl]) for pl in PLANES] + [("pooled", PLANES)]:
        c_a = ev.compare(dirs("A", pls), dirs("C", pls), n_boot=N_BOOT)  # classification: positive diff = C better
        c_b = ev.compare(dirs("B", pls), dirs("C", pls), n_boot=N_BOOT)  # segmentation: positive Dice diff = C better
        a, c = aligned("A", "C", pls)
        extra_cls = paired_boot(a, c, ["macro_f1", "recall_pituitary", "recall_glioma", "recall_meningioma", "recall_no_tumor",
                                       "auroc_tumor_vs_no_tumor", "auroc_ovr_macro"])
        b, c2 = aligned("B", "C", pls)
        extra_seg = paired_boot(b, c2, ["dice", "iou", "hd95", "dice_glioma", "dice_meningioma", "dice_pituitary"])
        cmp[scope] = {"C_vs_A": c_a, "C_vs_B": c_b, "C_vs_A_extra": extra_cls, "C_vs_B_extra": extra_seg}
    out["compare"] = cmp
    # Holm over the 3 held-out planes for each primary endpoint (pooled is reported separately, as secondary)
    from metrics import holm
    for key, ep in (("C_vs_A_extra", "macro_f1"), ("C_vs_B_extra", "dice")):
        adj = holm([cmp[pl][key][ep]["p_boot"] for pl in PLANES])
        out.setdefault("holm_primary", {})[f"{key}:{ep}"] = {pl: float(x) for pl, x in zip(PLANES, adj)}

    # ---- 4) confusion matrices (A, C classification; B tumor-vs-none from the mask)
    conf = {}
    for pl in PLANES:
        for m in "AC":
            d = per[(per.model == m) & (per.heldout == pl)]
            cm = pd.crosstab(d.label_idx, d.pred.astype(int)).reindex(index=range(4), columns=range(4), fill_value=0)
            conf[f"{m}_{pl}"] = cm.to_numpy().tolist()
        d = per[(per.model == "B") & (per.heldout == pl)]
        conf[f"B_{pl}"] = {"tumor_nonempty": int(d[d.label_idx != NO_TUMOR].nonempty.sum()), "tumor_n": int((d.label_idx != NO_TUMOR).sum()),
                           "no_tumor_nonempty": int(d[d.label_idx == NO_TUMOR].nonempty.sum()), "no_tumor_n": int((d.label_idx == NO_TUMOR).sum())}
    out["confusion"] = conf

    # ---- 5) pituitary on axial: what is it predicted as, probabilities, A_f0 sanity if finished (read-only)
    pit = {}
    for m in "AC":
        for pl in PLANES:
            d = per[(per.model == m) & (per.heldout == pl) & (per.label_idx == 2)]
            pit[f"{m}_{pl}"] = {"n": len(d), "pred_counts": {CLASSES[int(k)]: int(v) for k, v in d.pred.value_counts().items()},
                                "mean_p_pituitary": float(d.p_2.mean()), "median_p_pituitary": float(d.p_2.median()),
                                "mean_p_meningioma": float(d.p_1.mean()), "mean_p_glioma": float(d.p_0.mean()), "mean_p_no_tumor": float(d.p_3.mean())}
    # false positives: what is predicted as pituitary on other classes in axial
    for m in "AC":
        d = per[(per.model == m) & (per.heldout == "axial") & (per.label_idx != 2)]
        pit[f"{m}_axial_predicted_pituitary_from_other"] = int((d.pred == 2).sum())
    kf = RUNS / "A_f0_0" / "metrics.json"
    if kf.exists():  # finished in-distribution K-fold run: axial pituitary recall when axial IS in training
        p = pd.read_csv(RUNS / "A_f0_0" / "predictions.csv")
        p = p[(p.eval_split == "test") & (p.plane == "axial") & (p.label_idx == 2)]
        pit["A_f0_axial_pituitary_recall"] = {"n": len(p), "recall": float((p.pred == 2).mean())}
    # selection for the example grid (misclassified axial pituitary, A and C) + training reference images
    mis = per[(per.model == "C") & (per.heldout == "axial") & (per.label_idx == 2) & (per.pred != 2)].sort_values("p_2")
    pa = per[(per.model == "A") & (per.heldout == "axial") & (per.label_idx == 2)].set_index("filename")
    mis = mis.assign(a_pred=mis.filename.map(pa.pred))
    rng = np.random.default_rng(0)
    pick = mis.iloc[rng.permutation(len(mis))[:12]]
    pit["grid_axial_miss"] = [{"filename": r.filename, "c_pred": CLASSES[int(r.pred)], "a_pred": CLASSES[int(r.a_pred)], "p2_c": float(r.p_2)} for r in pick.itertuples()]
    ref = man[(man.split == "train") & (man.label == "pituitary")]
    pit["grid_train_ref"] = {pl: ref[ref.plane == pl].sample(6, random_state=0).filename.tolist() for pl in ("coronal", "sagittal")}
    pit["grid_train_ref_axial_in_other_runs"] = ref[ref.plane == "axial"].sample(6, random_state=0).filename.tolist()
    # area of the pituitary tumours per plane (test), to see if size alone explains it
    pit["pituitary_area_px_median_by_plane"] = {pl: float(per[(per.model == "B") & (per.heldout == pl) & (per.label_idx == 2)].area.median()) for pl in PLANES}
    out["pituitary"] = pit

    # ---- 6) segmentation breakdown
    seg = {}
    for m in "BC":
        for pl in PLANES:
            d = per[(per.model == m) & (per.heldout == pl)]
            t = d[d.label_idx != NO_TUMOR]
            nt = d[d.label_idx == NO_TUMOR]
            s = {"dice": float(t.dice.mean()), "n_tumor": len(t), "empty_pred_share": float((t.nonempty == 0).mean()),
                 "dice_nonempty_only": float(t[t.nonempty == 1].dice.mean()), "hd95_median": float(t.hd95.median()),
                 "no_tumor_false_mask": float(nt.nonempty.mean()), "no_tumor_n": len(nt),
                 "by_class": {CLASSES[i]: {"dice": float(t[t.label_idx == i].dice.mean()), "empty": float((t[t.label_idx == i].nonempty == 0).mean()), "n": int((t.label_idx == i).sum())} for i in range(3)},
                 "by_size_q": {str(q): {"dice": float(t[t.size_q == q].dice.mean()), "empty": float((t[t.size_q == q].nonempty == 0).mean()), "n": int((t.size_q == q).sum())} for q in range(4)}}
            if m == "C":
                s["no_tumor_false_mask_gated"] = float(nt.nonempty_gated.mean())
                cor = t[t.pred == t.label_idx]
                wr = t[t.pred != t.label_idx]
                s["dice_when_cls_correct"], s["dice_when_cls_wrong"] = float(cor.dice.mean()), float(wr.dice.mean()) if len(wr) else float("nan")
                s["n_cls_wrong"] = len(wr)
            seg[f"{m}_{pl}"] = s
    # class x size cross-tab on axial: where does C lose to B?
    cb = per[(per.heldout == "axial") & (per.label_idx != NO_TUMOR)].pivot_table(index="filename", columns="model", values="dice")
    cl = per[(per.heldout == "axial") & (per.model == "C") & (per.label_idx != NO_TUMOR)].set_index("filename")
    cb["cls"] = cl.label_idx
    cb["size_q"] = cl.size_q
    cb["diff"] = cb["C"] - cb["B"]
    seg["axial_C_minus_B_by_class"] = {CLASSES[i]: float(cb[cb.cls == i]["diff"].mean()) for i in range(3)}
    seg["axial_C_minus_B_by_size"] = {str(q): float(cb[cb.size_q == q]["diff"].mean()) for q in range(4)}
    # share of the total axial Dice gap that comes from pituitary images
    gap_all = float(cb["diff"].sum())
    seg["axial_gap_share_pituitary"] = float(cb[cb.cls == 2]["diff"].sum() / gap_all)
    out["segmentation"] = seg

    # ---- 7) mask-brain: input actually reaching the model, score spread
    mbs = {}
    te_axial = man[man.split == "test"].set_index("filename")
    for pl in PLANES:
        for m in "AC":
            p = pd.read_csv(run_dir(m, pl) / "predictions_maskbrain.csv")
            tp = 1 - p.p_3
            yb = (p.label_idx != NO_TUMOR).astype(int)
            mbs[f"{m}_{pl}"] = {"n": len(p), "score_std": float(tp.std()), "score_min": float(tp.min()), "score_max": float(tp.max()),
                                "n_unique_scores": int(tp.round(12).nunique()), "mean_score_tumor": float(tp[yb == 1].mean()),
                                "mean_score_no_tumor": float(tp[yb == 0].mean()), "n_no_tumor": int((yb == 0).sum()),
                                "pred_counts": {CLASSES[int(k)]: int(v) for k, v in p.pred.value_counts().items()}}
    # how much input survives: head pixels left after blanking the interior (recomputed mask on the blanked image)
    surv = []
    for fn in te_axial.index[::4]:  # every 4th test image is enough
        img = np.array(Image.open(ROOT / "data_clean" / te_axial.loc[fn, "image_path"]).convert("L"))
        blank = np.where(head_mask(img), 0, img).astype(np.uint8)
        surv.append({"label": te_axial.loc[fn, "label"], "plane": te_axial.loc[fn, "plane"], "head_px_left": int(head_mask(blank).sum()),
                     "nonzero_px_left": int((blank > 0).sum())})
    sv = pd.DataFrame(surv)
    mbs["input_survival"] = {"n_images": len(sv), "share_with_any_head_px": float((sv.head_px_left > 0).mean()),
                             "median_head_px": float(sv.head_px_left.median()), "median_nonzero_px_before_preproc": float(sv.nonzero_px_left.median()),
                             "by_label_share_with_head_px": {k: float(v) for k, v in sv.groupby("label").head_px_left.apply(lambda s: (s > 0).mean()).items()}}
    out["maskbrain_detail"] = mbs

    with open(R / "13_results.json", "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("stats done ->", R / "13_results.json")


def mbex():
    """What is left of a test image after the head interior is blanked (PIL only, no matplotlib): 4 tumour + 4 no_tumor
    images in which the recomputed head mask is non-empty.  -> outputs/13_maskbrain_leftovers.png"""
    import numpy as np
    import pandas as pd
    from PIL import Image, ImageDraw

    sys.path.insert(0, str(ROOT / "src"))
    from data import head_mask, load_manifest

    man = load_manifest(ROOT / "data_clean")
    te = man[man.split == "test"].sample(frac=1, random_state=0)
    found = {"tumor": [], "no_tumor": []}
    for r in te.itertuples():
        k = "no_tumor" if r.label == "no_tumor" else "tumor"
        if len(found[k]) >= 4:
            continue
        img = np.array(Image.open(ROOT / "data_clean" / r.image_path).convert("L"))
        hm = head_mask(img)
        blank = np.where(hm, 0, img).astype(np.uint8)
        left = head_mask(blank)
        if left.sum() > 0:
            found[k].append((r, blank, left))
        if all(len(v) >= 4 for v in found.values()):
            break
    tiles = []
    for k in ("tumor", "no_tumor"):
        for r, blank, left in found[k]:
            g = np.clip(blank.astype(np.float32) * 8, 0, 255).astype(np.uint8)  # x8 gain: the exterior is very dark
            rgb = np.stack([g, g, g], -1)
            rgb[left] = (0.5 * rgb[left] + 0.5 * np.array([255, 60, 60])).astype(np.uint8)
            im = Image.fromarray(rgb).resize((256, 256))
            ImageDraw.Draw(im).text((4, 4), f"{r.label}/{r.plane[:3]} left={int(left.sum())}px", fill=(255, 255, 0))
            tiles.append(im)
    W = Image.new("RGB", (256 * 4, 256 * 2))
    for i, t in enumerate(tiles):
        W.paste(t, ((i % 4) * 256, (i // 4) * 256))
    W.save(FIG / "13_maskbrain_leftovers.png")
    print("saved", len(tiles), "tiles")


# ------------------------------------------------------------------------------------------------ stage 1c: final (3 seeds + 5 folds)
SEEDS3 = [0, 1, 2]
FOLDS5 = [0, 1, 2, 3, 4]
CRIT = {"macro_f1": 0.95, "recall": 0.92, "sens": 0.98, "dice": 0.80, "dice_class": 0.75, "h1_f1": 0.02, "h1_dice": 0.02, "tol": 0.01}


def final():
    """Final analysis: LOPO seeds 0-2 and K-fold folds 0-4 (seed 0).  Weighted-cluster bootstrap over group_id; 'hier' CI also
    resamples the replicates (seeds / folds) first, so it includes training variability.  -> outputs/13_final.json"""
    import numpy as np
    import pandas as pd
    from scipy import stats as st
    from sklearn.metrics import roc_auc_score

    sys.path.insert(0, str(ROOT / "src"))
    from metrics import holm

    NT = 3
    NB = 4000
    per0 = pd.read_csv(R / "13_per_image.csv")

    def load(m, tag, seed):
        p = pd.read_csv(RUNS / f"{m}_{tag}_{seed}" / "predictions.csv")
        return p[p.eval_split == "test"].set_index("filename")

    def make(m, reps, filt):
        fr = [load(m, t, sd) for t, sd in reps]
        idx = fr[0].index
        fr = [f.loc[idx] for f in fr]
        keep = filt(fr[0]).to_numpy()
        fr = [f[keep] for f in fr]
        b = fr[0]
        gid = pd.factorize(b.group_id)[0]
        return {"fn": b.index.to_numpy(), "y": b.label_idx.to_numpy(), "g": gid, "G": int(gid.max() + 1), "R": len(fr),
                "pred": np.stack([f.pred.to_numpy() if f.pred.notna().all() else np.full(len(f), -1) for f in fr]).astype(int),
                "dice": np.stack([f.dice.to_numpy() for f in fr]), "iou": np.stack([f.iou.to_numpy() for f in fr]),
                "hd95": np.stack([f.hd95.to_numpy() for f in fr]), "ne": np.stack([f.nonempty.to_numpy() for f in fr]),
                "has_cls": bool(b.pred.notna().all()), "has_seg": bool(b.dice.notna().any())}

    def vals(a, r, w):
        y, out = a["y"], {}
        if a["has_cls"]:
            cm = np.bincount(y * 4 + a["pred"][r], weights=w, minlength=16).reshape(4, 4)
            tp, rs, cs = np.diag(cm), cm.sum(1), cm.sum(0)
            f1 = np.where(rs + cs > 0, 2 * tp / np.maximum(rs + cs, 1e-12), 0.0)
            out["macro_f1"], out["accuracy"] = f1.mean(), tp.sum() / cm.sum()
            for i, c in enumerate(CLASSES):
                out[f"recall_{c}"] = tp[i] / rs[i] if rs[i] > 0 else np.nan
        if a["has_seg"]:
            tm = (y != NT) & ~np.isnan(a["dice"][r])
            wt = w * tm
            den = wt.sum()
            for k in ("dice", "iou", "hd95"):
                out[k] = (wt * np.nan_to_num(a[k][r])).sum() / den if den > 0 else np.nan
            for i, c in enumerate(CLASSES[:3]):
                wc = w * (tm & (y == i))
                out[f"dice_{c}"] = (wc * np.nan_to_num(a["dice"][r])).sum() / wc.sum() if wc.sum() > 0 else np.nan
            out["empty_share"] = (wt * (a["ne"][r] == 0)).sum() / den if den > 0 else np.nan
        return out

    def p2(d):
        d = d[~np.isnan(d)]
        return float(min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)))

    def boot_diff(a, b, metrics, n=NB, seed=0):
        rng = np.random.default_rng(seed)
        R_ = a["R"]
        one = np.ones(len(a["y"]))
        full = [(vals(a, r, one), vals(b, r, one)) for r in range(R_)]
        reps = {k: np.full((n, R_), np.nan) for k in metrics}
        rsel = np.zeros((n, R_), int)
        for i in range(n):
            w = np.bincount(rng.integers(0, a["G"], a["G"]), minlength=a["G"])[a["g"]].astype(float)
            rsel[i] = rng.integers(0, R_, R_)
            for r in range(R_):
                va, vb = vals(a, r, w), vals(b, r, w)
                for k in metrics:
                    reps[k][i, r] = vb.get(k, np.nan) - va.get(k, np.nan)
        res = {}
        ar = np.arange(n)[:, None]
        for k in metrics:
            pr = np.array([full[r][1].get(k, np.nan) - full[r][0].get(k, np.nan) for r in range(R_)])
            m_img = np.nanmean(reps[k], 1)
            m_h = np.nanmean(reps[k][ar, rsel], 1)
            res[k] = {"per_rep": [float(x) for x in pr], "mean": float(pr.mean()), "sd": float(pr.std(ddof=1)),
                      "ci95_img": [float(np.nanquantile(m_img, .025)), float(np.nanquantile(m_img, .975))], "p_img": p2(m_img),
                      "ci95_hier": [float(np.nanquantile(m_h, .025)), float(np.nanquantile(m_h, .975))], "p_hier": p2(m_h),
                      "a_per_rep": [float(x[0].get(k, np.nan)) for x in full], "b_per_rep": [float(x[1].get(k, np.nan)) for x in full]}
        return res

    def tests_cls(a, c):
        ca, cc = (a["pred"] == a["y"]).astype(float), (c["pred"] == c["y"]).astype(float)
        out = {"per_rep": []}
        for r in range(a["R"]):
            n01, n10 = int(((ca[r] == 0) & (cc[r] == 1)).sum()), int(((ca[r] == 1) & (cc[r] == 0)).sum())
            out["per_rep"].append({"a_wrong_c_right": n01, "a_right_c_wrong": n10, "p": float(st.binomtest(n01, n01 + n10, .5).pvalue) if n01 + n10 else 1.0})
        d = cc.mean(0) - ca.mean(0)
        n01, n10 = int((d > 0).sum()), int((d < 0).sum())
        out["combined"] = {"images_c_better": n01, "images_a_better": n10, "tied": int((d == 0).sum()), "p": float(st.binomtest(n01, n01 + n10, .5).pvalue) if n01 + n10 else 1.0}
        return out

    def tests_seg(b, c):
        tm = b["y"] != NT
        out = {"per_rep": {}, "combined": {}}
        for k in ("dice", "hd95"):
            for r in range(b["R"]):
                df = pd.DataFrame({"g": b["g"][tm], "b": b[k][r][tm], "c": c[k][r][tm]}).groupby("g").mean()
                out["per_rep"].setdefault(k, []).append(float(st.wilcoxon(df.b, df.c).pvalue) if (df.b != df.c).any() else 1.0)
            df = pd.DataFrame({"g": b["g"][tm], "b": b[k][:, tm].mean(0), "c": c[k][:, tm].mean(0)}).groupby("g").mean()
            out["combined"][k] = float(st.wilcoxon(df.b, df.c).pvalue) if (df.b != df.c).any() else 1.0
        return out

    def concat(parts):
        if len(parts) == 1:
            return parts[0]
        cat = {}
        off = 0
        gs = []
        for q in parts:
            gs.append(q["g"] + off)
            off += q["G"]
        cat["g"], cat["G"] = np.concatenate(gs), off
        for k in ("fn", "y"):
            cat[k] = np.concatenate([q[k] for q in parts])
        for k in ("pred", "dice", "iou", "hd95", "ne"):
            cat[k] = np.concatenate([q[k] for q in parts], 1)
        cat.update(R=parts[0]["R"], has_cls=parts[0]["has_cls"], has_seg=parts[0]["has_seg"])
        return cat

    CLS = ["macro_f1", "accuracy"] + [f"recall_{c}" for c in CLASSES]
    SEG = ["dice", "iou", "hd95", "empty_share"] + [f"dice_{c}" for c in CLASSES[:3]]

    def compare_block(fr):
        A, B, C = fr["A"], fr["B"], fr["C"]
        blk = {"n": int(len(A["y"])), "n_groups": int(A["G"]), "C_vs_A": boot_diff(A, C, CLS), "C_vs_B": boot_diff(B, C, SEG),
               "mcnemar": tests_cls(A, C), "wilcoxon": tests_seg(B, C),
               "models": {m: {"per_rep": [vals(fr[m], r, np.ones(len(fr[m]["y"]))) for r in range(fr[m]["R"])]} for m in "ABC"}}
        blk["holm_C_vs_A"] = dict(zip(["bootstrap_macro_f1", "mcnemar_combined"], map(float, holm([blk["C_vs_A"]["macro_f1"]["p_hier"], blk["mcnemar"]["combined"]["p"]]))))
        blk["holm_C_vs_B"] = dict(zip(["bootstrap_dice", "wilcoxon_dice", "wilcoxon_hd95"], map(float, holm([blk["C_vs_B"]["dice"]["p_hier"], blk["wilcoxon"]["combined"]["dice"], blk["wilcoxon"]["combined"]["hd95"]]))))
        return blk

    out = {"seeds": SEEDS3, "folds": FOLDS5, "n_boot": NB, "criteria": CRIT}

    # ---------- 0) resume check for C_f3_0
    cfg = {m: json.load(open(RUNS / f"{m}_f3_0" / "config.json")) for m in "ABC"}
    tl = {m: json.load(open(RUNS / f"{m}_f3_0" / "train_log.json")) for m in "ABC"}
    out["c_f3_resume"] = {"configs_equal_except_resume_flag": all({k: v for k, v in cfg["C"].items() if k != "resume"} == {k: v for k, v in cfg[m].items() if k != "resume"} for m in "AB") or
                          {k: cfg["C"][k] for k in ("epochs", "batch_size", "lr", "wd", "lam", "n_train", "img_size", "seed")} == {k: cfg["A"][k] for k in ("epochs", "batch_size", "lr", "wd", "lam", "n_train", "img_size", "seed")},
                          "epochs_in_log": {m: len(tl[m]) for m in "ABC"}, "epochs_contiguous": [x["epoch"] for x in tl["C"]] == list(range(30)),
                          "epochs": cfg["C"]["epochs"], "n_train": cfg["C"]["n_train"], "batch_size": cfg["C"]["batch_size"]}
    out["c_f3_resume"]["loss_epochs_4_8"] = [round(x["loss"], 3) for x in tl["C"][4:9]]
    out["c_f3_resume"]["val_epochs_4_8"] = [round(x["val_score"], 3) for x in tl["C"][4:9]]
    out["c_f3_resume"]["final_val_by_fold_C"] = {f"f{k}": round(max(x["val_score"] for x in json.load(open(RUNS / f"C_f{k}_0" / "train_log.json"))), 3) for k in FOLDS5}
    try:
        with open(RUNS / "logs" / "C_f3_0_train.out.log") as f:
            out["c_f3_resume"]["log_resume_line"] = [ln.strip() for ln in f if "resumed" in ln]
    except OSError:
        out["c_f3_resume"]["log_resume_line"] = []

    # ---------- 1) LOPO, 3 seeds
    lop = {}
    for sc in PLANES + ["pooled"]:
        pls = PLANES if sc == "pooled" else [sc]
        fr = {m: concat([make(m, [(f"lopo-{pl}", sd) for sd in SEEDS3], lambda f: f.plane.notna()) for pl in pls]) for m in "ABC"}
        lop[sc] = compare_block(fr)
    out["lopo"] = lop
    out["holm_planes"] = {"macro_f1_C_vs_A": dict(zip(PLANES, map(float, holm([lop[pl]["C_vs_A"]["macro_f1"]["p_hier"] for pl in PLANES])))),
                          "dice_C_vs_B": dict(zip(PLANES, map(float, holm([lop[pl]["C_vs_B"]["dice"]["p_hier"] for pl in PLANES]))))}
    # H1 (4.4): pooled gains, Holm over the two endpoints
    pl_ = lop["pooled"]
    gf, gd = pl_["C_vs_A"]["macro_f1"], pl_["C_vs_B"]["dice"]
    hp = holm([gf["p_hier"], gd["p_hier"]])
    h1_f1 = bool(gf["mean"] >= CRIT["h1_f1"] and gf["ci95_hier"][0] > 0 and hp[0] < .05 and gd["mean"] >= -CRIT["tol"])
    h1_d = bool(gd["mean"] >= CRIT["h1_dice"] and gd["ci95_hier"][0] > 0 and hp[1] < .05 and gf["mean"] >= -CRIT["tol"])
    out["h1"] = {"gain_f1": gf["mean"], "gain_f1_ci_hier": gf["ci95_hier"], "gain_dice": gd["mean"], "gain_dice_ci_hier": gd["ci95_hier"],
                 "holm_p": [float(x) for x in hp], "pass_via_f1": h1_f1, "pass_via_dice": h1_d, "pass": h1_f1 or h1_d,
                 "plane_mean_gain_f1": float(np.mean([lop[pl]["C_vs_A"]["macro_f1"]["mean"] for pl in PLANES])),
                 "plane_mean_gain_dice": float(np.mean([lop[pl]["C_vs_B"]["dice"]["mean"] for pl in PLANES])),
                 "per_plane": {pl: {"f1": lop[pl]["C_vs_A"]["macro_f1"]["mean"], "f1_lo_hier": lop[pl]["C_vs_A"]["macro_f1"]["ci95_hier"][0],
                                    "dice": lop[pl]["C_vs_B"]["dice"]["mean"], "dice_lo_hier": lop[pl]["C_vs_B"]["dice"]["ci95_hier"][0]} for pl in PLANES}}

    # ---------- 2) K-fold, 5 folds
    kf = {}
    for sc, filt in [("all", lambda f: f.plane.notna())] + [(pl, (lambda f, pl=pl: f.plane == pl)) for pl in PLANES]:
        fr = {m: make(m, [(f"f{k}", 0) for k in FOLDS5], filt) for m in "ABC"}
        kf[sc] = compare_block(fr)
    out["kfold"] = kf
    # absolute criteria per model per fold, from the run's metrics.json (test, val-chosen threshold) + test-ROC sensitivity at 95% spec
    ab = {}
    for m in "ABC":
        rows = []
        for k in FOLDS5:
            with open(RUNS / f"{m}_f{k}_0" / "metrics.json") as f:
                t = json.load(f)["test"]
            row = {k_: t.get(k_) for k_ in ["macro_f1", "recall_glioma", "recall_meningioma", "recall_pituitary", "recall_no_tumor", "tumor_sens_at_thr", "tumor_spec_at_thr",
                                           "auroc_tumor_vs_no_tumor", "dice", "dice_glioma", "dice_meningioma", "dice_pituitary", "hd95", "iou"]}
            if m != "B":
                p = load(m, f"f{k}", 0)
                sc_ = (1 - p.p_3).to_numpy()
                yb = (p.label_idx != NT).to_numpy()
                thr = np.quantile(sc_[~yb], .95)
                row["sens_at_95spec_test_roc"] = float((sc_[yb] > thr).mean())
            rows.append(row)
        ab[m] = rows
    out["kfold_abs"] = ab

    def mean_sd(m, key):
        v = np.array([r[key] for r in ab[m]], float)
        return float(v.mean()), float(v.std(ddof=1)), float(v.min())

    crit_rows = []
    for m in "ABC":
        if m != "B":
            for key, thr, name in [("macro_f1", CRIT["macro_f1"], "Macro-F1 ≥ 0.95")] + [(f"recall_{c}", CRIT["recall"], f"recall {c} ≥ 0.92") for c in CLASSES] + \
                    [("tumor_sens_at_thr", CRIT["sens"], "sens(tumor vs no_tumor) ≥ 0.98 при spec 95% (порог с val)"), ("sens_at_95spec_test_roc", CRIT["sens"], "sens ≥ 0.98 при spec 95% (порог по test-ROC)")]:
                mu, sd, mn = mean_sd(m, key)
                crit_rows.append({"model": m, "criterion": name, "mean": mu, "sd": sd, "min_fold": mn, "pass_mean": bool(mu >= thr), "pass_all_folds": bool(mn >= thr)})
        if m != "A":
            for key, thr, name in [("dice", CRIT["dice"], "средний Dice ≥ 0.80")] + [(f"dice_{c}", CRIT["dice_class"], f"Dice {c} ≥ 0.75") for c in CLASSES[:3]]:
                mu, sd, mn = mean_sd(m, key)
                crit_rows.append({"model": m, "criterion": name, "mean": mu, "sd": sd, "min_fold": mn, "pass_mean": bool(mu >= thr), "pass_all_folds": bool(mn >= thr)})
    out["kfold_criteria"] = crit_rows
    # in-distribution non-inferiority: MTL not worse than baseline by > 1 pp
    ca, cb = kf["all"]["C_vs_A"]["macro_f1"], kf["all"]["C_vs_B"]["dice"]
    out["kfold_noninferiority"] = {"f1_diff": ca["mean"], "f1_ci_hier": ca["ci95_hier"], "f1_pass_point": bool(ca["mean"] >= -CRIT["tol"]), "f1_pass_ci": bool(ca["ci95_hier"][0] >= -CRIT["tol"]),
                                   "dice_diff": cb["mean"], "dice_ci_hier": cb["ci95_hier"], "dice_pass_point": bool(cb["mean"] >= -CRIT["tol"]), "dice_pass_ci": bool(cb["ci95_hier"][0] >= -CRIT["tol"])}

    # ---------- 3) pituitary on unseen axial, empty masks, 3 seeds
    pit = {}
    for sd in SEEDS3:
        for m in "ABC":
            p = load(m, "lopo-axial", sd)
            d = p[p.label_idx == 2]
            t = p[p.label_idx != NT]
            e = {"n": len(d)}
            if m != "B":
                e["recall"] = float((d.pred == 2).mean())
                e["pred_counts"] = {CLASSES[int(k)]: int(v) for k, v in d.pred.value_counts().items()}
                e["false_pituitary_from_other"] = int(((p.label_idx != 2) & (p.pred == 2)).sum())
            if m != "A":
                e.update(pit_empty=float((d.nonempty == 0).mean()), tumour_empty=float((t.nonempty == 0).mean()), pit_dice=float(d.dice.mean()), dice_all=float(t.dice.mean()))
            pit[f"{m}_s{sd}"] = e
        b, c = load("B", "lopo-axial", sd), load("C", "lopo-axial", sd)
        tt = b.index[b.label_idx != NT]
        diff = c.loc[tt].dice - b.loc[tt].dice
        pit[f"gap_share_pituitary_s{sd}"] = float(diff[b.loc[tt].label_idx == 2].sum() / diff.sum())
    # empty-mask rate for C, B in every LOPO plane and in K-fold
    em = {}
    for m in "BC":
        for pl in PLANES:
            em[f"{m}_{pl}"] = [float((load(m, f"lopo-{pl}", sd).pipe(lambda p: p[p.label_idx != NT]).nonempty == 0).mean()) for sd in SEEDS3]
        em[f"{m}_kfold"] = [float((load(m, f"f{k}", 0).pipe(lambda p: p[p.label_idx != NT]).nonempty == 0).mean()) for k in FOLDS5]
    pit["empty_rates"] = em
    kp = {}
    for m in "ABC":
        vals_ = []
        for k in FOLDS5:
            p = load(m, f"f{k}", 0)
            d = p[(p.plane == "axial") & (p.label_idx == 2)]
            vals_.append(float((d.pred == 2).mean()) if m != "B" else float((d.nonempty == 0).mean()))
        kp[m] = vals_
    pit["kfold_axial_pituitary"] = kp
    out["pituitary_axial"] = pit

    # ---------- 4) mask-brain over all 42 runs
    mb = []
    for m in "ABC":
        for scheme, tags in (("lopo", [(f"lopo-{pl}", sd) for pl in PLANES for sd in SEEDS3]), ("kfold", [(f"f{k}", 0) for k in FOLDS5])):
            for tag, sd in tags:
                with open(RUNS / f"{m}_{tag}_{sd}" / "metrics_maskbrain.json") as f:
                    j = json.load(f)
                row = {"model": m, "scheme": scheme, "tag": tag, "seed": sd}
                if m != "B":
                    q = pd.read_csv(RUNS / f"{m}_{tag}_{sd}" / "predictions_maskbrain.csv")
                    row.update(auroc=j["test"]["auroc_tumor_vs_no_tumor"], ci=j["test_ci95"]["auroc_tumor_vs_no_tumor"], macro_f1=j["test"]["macro_f1"], no_tumor_share=float((q.pred == 3).mean()))
                else:
                    row.update(dice=j["test"]["dice"], nonempty_share=j["test"]["no_tumor_nonempty_mask_share"])
                mb.append(row)
    out["maskbrain"] = mb

    with open(R / "13_final.json", "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("final done ->", R / "13_final.json", len(mb), "mask-brain runs")


# ------------------------------------------------------------------------------------------------ stage 2
SHORT = ["gl", "me", "pi", "no"]
CL_RU = {"glioma": "глиома", "meningioma": "менингиома", "pituitary": "гипофиз", "no_tumor": "нет опухоли"}
PL_RU = {"axial": "axial (сверху)", "coronal": "coronal (спереди)", "sagittal": "sagittal (сбоку)", "pooled": "все 3 плоскости"}
COL = {"A": "#4b6472", "B": "#b45309", "C": "#0b62c4"}


# ------------------------------------------------------------------------------------------------ stage 1b: 2 seeds + K-fold
SEEDS = [0, 1]
KFOLDS = [0, 1]
MET = ["macro_f1", "accuracy", "recall_glioma", "recall_meningioma", "recall_pituitary", "recall_no_tumor",
       "dice", "iou", "hd95", "dice_glioma", "dice_meningioma", "dice_pituitary", "empty_share", "no_tumor_false_mask"]


def seeds():
    """Seeds 0 and 1 of LOPO (and folds 0, 1 of K-fold at seed 0 as an in-distribution reference).  Lean weighted-cluster
    bootstrap over group_id; the replicates (seeds / folds) are averaged inside each bootstrap draw (seed-stratified).
    -> outputs/13_seeds.json"""
    import numpy as np
    import pandas as pd
    from scipy import stats as st

    sys.path.insert(0, str(ROOT / "src"))
    from metrics import holm

    NT = 3
    per0 = pd.read_csv(R / "13_per_image.csv")  # seed-0 table: carries tumour area / size quartile
    area = per0[per0.model == "B"].drop_duplicates("filename").set_index("filename")[["area", "size_q"]]

    def load(m, tag, seed):
        p = pd.read_csv(RUNS / f"{m}_{tag}_{seed}" / "predictions.csv")
        return p[p.eval_split == "test"].set_index("filename")

    def make(m, reps, scope_filter):
        """reps: list of (tag, seed). scope_filter: function(frame)->bool mask. Aligned arrays over the common filenames."""
        fr = [load(m, t, sd) for t, sd in reps]
        idx = fr[0].index
        for f in fr[1:]:
            assert f.index.equals(idx) or set(f.index) == set(idx)
        fr = [f.loc[idx] for f in fr]
        keep = scope_filter(fr[0]).to_numpy()
        fr = [f[keep] for f in fr]
        base = fr[0]
        gid = pd.factorize(base.group_id)[0]
        return {"fn": base.index.to_numpy(), "y": base.label_idx.to_numpy(), "plane": base.plane.to_numpy(), "g": gid, "G": gid.max() + 1,
                "pred": np.stack([f.pred.to_numpy() if f.pred.notna().all() else np.full(len(f), -1) for f in fr]).astype(int),
                "p": np.stack([f[[f"p_{i}" for i in range(4)]].to_numpy() for f in fr]),
                "dice": np.stack([f.dice.to_numpy() for f in fr]), "iou": np.stack([f.iou.to_numpy() for f in fr]),
                "hd95": np.stack([f.hd95.to_numpy() for f in fr]), "ne": np.stack([f.nonempty.to_numpy() for f in fr]),
                "R": len(fr), "has_cls": bool((fr[0].pred.notna()).all()), "has_seg": bool(fr[0].dice.notna().any())}

    def vals(a, r, w):
        """All metrics of replicate r under per-image weights w."""
        y, out = a["y"], {}
        if a["has_cls"]:
            cm = np.bincount(y * 4 + a["pred"][r], weights=w, minlength=16).reshape(4, 4)
            tp, rs, cs = np.diag(cm), cm.sum(1), cm.sum(0)
            f1 = np.where(rs + cs > 0, 2 * tp / np.maximum(rs + cs, 1e-12), 0.0)
            out["macro_f1"], out["accuracy"] = f1.mean(), tp.sum() / cm.sum()
            for i, c in enumerate(CLASSES):
                out[f"recall_{c}"] = tp[i] / rs[i] if rs[i] > 0 else np.nan
        if a["has_seg"]:
            tm = (y != NT) & ~np.isnan(a["dice"][r])
            wt = w * tm
            den = wt.sum()
            for k in ("dice", "iou", "hd95"):
                out[k] = (wt * np.nan_to_num(a[k][r])).sum() / den if den > 0 else np.nan
            for i, c in enumerate(CLASSES[:3]):
                wc = w * (tm & (y == i))
                out[f"dice_{c}"] = (wc * np.nan_to_num(a["dice"][r])).sum() / wc.sum() if wc.sum() > 0 else np.nan
            out["empty_share"] = (wt * (a["ne"][r] == 0)).sum() / den if den > 0 else np.nan
            wn = w * (y == NT)
            out["no_tumor_false_mask"] = (wn * np.nan_to_num(a["ne"][r])).sum() / wn.sum() if wn.sum() > 0 else np.nan
        return out

    def weights(a, rng):
        return np.bincount(rng.integers(0, a["G"], a["G"]), minlength=a["G"])[a["g"]].astype(float)

    def pval(d):
        d = d[~np.isnan(d)]
        return float(min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)))

    def boot_diff(a, b, metrics, n=N_BOOT * 2, seed=0, mode="b-a"):
        """b minus a per metric: per-replicate point estimates and CIs, mean over replicates + CI. a, b aligned."""
        assert (a["fn"] == b["fn"]).all() and a["R"] == b["R"]
        rng = np.random.default_rng(seed)
        R_ = a["R"]
        full = [(vals(a, r, np.ones(len(a["y"]))), vals(b, r, np.ones(len(a["y"])))) for r in range(R_)]
        reps = {k: np.full((n, R_), np.nan) for k in metrics}
        for i in range(n):
            w = weights(a, rng)
            for r in range(R_):
                va, vb = vals(a, r, w), vals(b, r, w)
                for k in metrics:
                    reps[k][i, r] = vb.get(k, np.nan) - va.get(k, np.nan)
        res = {}
        for k in metrics:
            pr = [full[r][1].get(k, np.nan) - full[r][0].get(k, np.nan) for r in range(R_)]
            m = np.nanmean(reps[k], 1)
            res[k] = {"per_rep": [float(x) for x in pr], "mean": float(np.mean(pr)), "ci95": [float(np.nanquantile(m, .025)), float(np.nanquantile(m, .975))],
                      "p": pval(m), "per_rep_ci95": [[float(np.nanquantile(reps[k][:, r], .025)), float(np.nanquantile(reps[k][:, r], .975))] for r in range(R_)],
                      "per_rep_p": [pval(reps[k][:, r]) for r in range(R_)],
                      "a_per_rep": [float(full[r][0].get(k, np.nan)) for r in range(R_)], "b_per_rep": [float(full[r][1].get(k, np.nan)) for r in range(R_)]}
        return res

    def tests_cls(a, c):
        """McNemar per replicate + combined sign test over images of the replicate-averaged correctness."""
        ca = (a["pred"] == a["y"]).astype(float)
        cc = (c["pred"] == c["y"]).astype(float)
        out = {"per_rep": []}
        for r in range(a["R"]):
            n01, n10 = int(((ca[r] == 0) & (cc[r] == 1)).sum()), int(((ca[r] == 1) & (cc[r] == 0)).sum())
            out["per_rep"].append({"a_wrong_c_right": n01, "a_right_c_wrong": n10, "p": float(st.binomtest(n01, n01 + n10, .5).pvalue) if n01 + n10 else 1.0})
        d = cc.mean(0) - ca.mean(0)
        n01, n10 = int((d > 0).sum()), int((d < 0).sum())
        out["combined"] = {"images_c_better": n01, "images_a_better": n10, "tied": int((d == 0).sum()), "p": float(st.binomtest(n01, n01 + n10, .5).pvalue) if n01 + n10 else 1.0}
        return out

    def tests_seg(b, c):
        """Wilcoxon on group means (tumour images) per replicate and for the replicate-averaged per-image values."""
        tm = b["y"] != NT
        out = {"per_rep": {}}
        for k in ("dice", "hd95"):
            for r in range(b["R"]):
                df = pd.DataFrame({"g": b["g"][tm], "b": b[k][r][tm], "c": c[k][r][tm]}).groupby("g").mean()
                out["per_rep"].setdefault(k, []).append(float(st.wilcoxon(df.b, df.c).pvalue) if (df.b != df.c).any() else 1.0)
            df = pd.DataFrame({"g": b["g"][tm], "b": b[k][:, tm].mean(0), "c": c[k][:, tm].mean(0)}).groupby("g").mean()
            out.setdefault("combined", {})[k] = float(st.wilcoxon(df.b, df.c).pvalue) if (df.b != df.c).any() else 1.0
        return out

    out = {"seeds": SEEDS, "kfolds": KFOLDS, "n_boot": N_BOOT * 2}
    scopes = {pl: (lambda f, pl=pl: f.plane == pl) for pl in PLANES}
    scopes["pooled"] = lambda f: f.plane.notna()

    # ---------- LOPO, both seeds
    def lopo_frames(m, scope):
        pls = PLANES if scope == "pooled" else [scope]
        parts = []
        for pl in pls:
            parts.append(make(m, [(f"lopo-{pl}", sd) for sd in SEEDS], lambda f: f.plane.notna()))
        if len(parts) == 1:
            return parts[0]
        cat = {}
        for k in ("fn", "y", "plane", "g"):
            cat[k] = np.concatenate([q[k] if k != "g" else q[k] + sum(x["G"] for x in parts[:i]) for i, q in enumerate(parts)])
        for k in ("pred", "p", "dice", "iou", "hd95", "ne"):
            cat[k] = np.concatenate([q[k] for q in parts], 1)
        cat.update(G=sum(q["G"] for q in parts), R=parts[0]["R"], has_cls=parts[0]["has_cls"], has_seg=parts[0]["has_seg"])
        return cat

    lop = {}
    fr = {}
    for sc in PLANES + ["pooled"]:
        fr[sc] = {m: lopo_frames(m, sc) for m in MODELS}
        A, B, C = fr[sc]["A"], fr[sc]["B"], fr[sc]["C"]
        cls_m = [k for k in MET if k.startswith(("macro", "accuracy", "recall"))]
        seg_m = [k for k in MET if k.startswith(("dice", "iou", "hd95", "empty", "no_tumor"))]
        lop[sc] = {"n": int(len(A["y"])), "n_groups": int(A["G"]),
                   "C_vs_A": boot_diff(A, C, cls_m), "C_vs_B": boot_diff(B, C, seg_m),
                   "mcnemar": tests_cls(A, C), "wilcoxon": tests_seg(B, C)}
        # per-model per-seed values + seed-to-seed paired difference (same model, seed1 - seed0)
        lop[sc]["models"] = {}
        for m in MODELS:
            a = fr[sc][m]
            ones = np.ones(len(a["y"]))
            lop[sc]["models"][m] = {"per_seed": [vals(a, r, ones) for r in range(a["R"])]}
        for m, ks in (("A", ["macro_f1", "recall_pituitary", "accuracy"]), ("C", ["macro_f1", "recall_pituitary", "accuracy", "dice", "dice_pituitary", "empty_share"]),
                      ("B", ["dice", "dice_pituitary", "empty_share"])):
            a = fr[sc][m]
            # seed difference: build a two-"replicate" view by treating replicate 1 as b and replicate 0 as a
            va = {k: v[:1] if hasattr(v, "shape") and getattr(v, "ndim", 0) >= 2 else v for k, v in a.items()}
            vb = {k: v[1:2] if hasattr(v, "shape") and getattr(v, "ndim", 0) >= 2 else v for k, v in a.items()}
            va["R"] = vb["R"] = 1
            lop[sc]["models"][m]["seed1_minus_seed0"] = boot_diff(va, vb, ks, n=N_BOOT)
        # Holm families
        c = lop[sc]
        c["holm_C_vs_A"] = dict(zip(["bootstrap_macro_f1", "mcnemar_combined"], map(float, holm([c["C_vs_A"]["macro_f1"]["p"], c["mcnemar"]["combined"]["p"]]))))
        c["holm_C_vs_B"] = dict(zip(["bootstrap_dice", "wilcoxon_dice", "wilcoxon_hd95"], map(float, holm([c["C_vs_B"]["dice"]["p"], c["wilcoxon"]["combined"]["dice"], c["wilcoxon"]["combined"]["hd95"]]))))
    out["lopo"] = lop
    out["holm_across_planes"] = {
        "macro_f1_C_vs_A": dict(zip(PLANES, map(float, holm([lop[pl]["C_vs_A"]["macro_f1"]["p"] for pl in PLANES])))),
        "dice_C_vs_B": dict(zip(PLANES, map(float, holm([lop[pl]["C_vs_B"]["dice"]["p"] for pl in PLANES]))))}

    # ---------- pituitary on axial + empty masks, per seed
    pit = {}
    for sd in SEEDS:
        for m in "ABC":
            p = load(m, "lopo-axial", sd)
            d = p[p.label_idx == 2]
            e = {"recall": float((d.pred == 2).mean()) if m != "B" else None, "n": len(d)}
            if m != "B":
                e["pred_counts"] = {CLASSES[int(k)]: int(v) for k, v in d.pred.value_counts().items()}
                e["mean_p_pituitary"] = float(d.p_2.mean())
            if m != "A":
                t = p[p.label_idx != NT]
                e["pit_empty_mask"] = float((d.nonempty == 0).mean())
                e["all_tumour_empty_mask"] = float((t.nonempty == 0).mean())
                e["pit_dice"], e["dice_all"] = float(d.dice.mean()), float(t.dice.mean())
            pit[f"{m}_s{sd}"] = e
        pa = load("A", "lopo-axial", sd)
        pit[f"A_s{sd}"]["false_pituitary_from_other"] = int(((pa.label_idx != 2) & (pa.pred == 2)).sum())
    # share of the axial C-minus-B Dice gap that is pituitary, per seed
    for sd in SEEDS:
        b, c = load("B", "lopo-axial", sd), load("C", "lopo-axial", sd)
        t = b.index[b.label_idx != NT]
        diff = (c.loc[t].dice - b.loc[t].dice)
        pit[f"gap_share_pituitary_s{sd}"] = float(diff[b.loc[t].label_idx == 2].sum() / diff.sum())
    out["pituitary_axial"] = pit

    # ---------- mask-brain across seeds
    mbs = {}
    for pl in PLANES:
        for m in "AC":
            row = {"auroc": [], "ci": [], "pred_notumor_share": [], "scores": []}
            for sd in SEEDS:
                with open(RUNS / f"{m}_lopo-{pl}_{sd}" / "metrics_maskbrain.json") as f:
                    j = json.load(f)
                row["auroc"].append(j["test"]["auroc_tumor_vs_no_tumor"])
                row["ci"].append(j["test_ci95"]["auroc_tumor_vs_no_tumor"])
                q = pd.read_csv(RUNS / f"{m}_lopo-{pl}_{sd}" / "predictions_maskbrain.csv").set_index("filename")
                row["pred_notumor_share"].append(float((q.pred == 3).mean()))
                row["scores"].append((1 - q.p_3))
            sc = pd.concat(row["scores"], axis=1)
            sc.columns = ["s0", "s1"]
            q = pd.read_csv(RUNS / f"{m}_lopo-{pl}_0" / "predictions_maskbrain.csv").set_index("filename")
            yb = (q.loc[sc.index].label_idx != NT).astype(int)
            from sklearn.metrics import roc_auc_score
            row["spearman_between_seeds"] = float(st.spearmanr(sc.s0, sc.s1)[0])
            row["auroc_seed_avg_score"] = float(roc_auc_score(yb, sc.mean(1)))
            gid = q.loc[sc.index].group_id.to_numpy()
            rng = np.random.default_rng(0)
            ug = pd.factorize(gid)[0]
            G = ug.max() + 1
            vals_ = []
            mean_sc = sc.mean(1).to_numpy()
            ybn = yb.to_numpy()
            idx_by_g = [np.where(ug == g)[0] for g in range(G)]
            for _ in range(1000):
                ii = np.concatenate([idx_by_g[g] for g in rng.integers(0, G, G)])
                if 0 < ybn[ii].sum() < len(ii):
                    vals_.append(roc_auc_score(ybn[ii], mean_sc[ii]))
            row["auroc_seed_avg_ci"] = [float(np.quantile(vals_, .025)), float(np.quantile(vals_, .975))]
            del row["scores"]
            mbs[f"{m}_{pl}"] = row
    out["maskbrain"] = mbs

    # ---------- K-fold reference (folds 0 and 1, seed 0): all planes seen in training; same 872 test images
    kf = {}
    for scope_name, filt in [("all", lambda f: f.plane.notna()), *[(pl, (lambda f, pl=pl: f.plane == pl)) for pl in PLANES]]:
        fm = {m: make(m, [(f"f{k}", 0) for k in KFOLDS], filt) for m in MODELS}
        A, B, C = fm["A"], fm["B"], fm["C"]
        cls_m = [k for k in MET if k.startswith(("macro", "accuracy", "recall"))]
        seg_m = [k for k in MET if k.startswith(("dice", "iou", "hd95", "empty", "no_tumor"))]
        kf[scope_name] = {"n": int(len(A["y"])), "n_groups": int(A["G"]), "C_vs_A": boot_diff(A, C, cls_m), "C_vs_B": boot_diff(B, C, seg_m),
                          "mcnemar": tests_cls(A, C), "wilcoxon": tests_seg(B, C),
                          "models": {m: {"per_fold": [vals(fm[m], r, np.ones(len(fm[m]["y"]))) for r in range(fm[m]["R"])]} for m in MODELS}}
        c = kf[scope_name]
        c["holm_C_vs_A"] = dict(zip(["bootstrap_macro_f1", "mcnemar_combined"], map(float, holm([c["C_vs_A"]["macro_f1"]["p"], c["mcnemar"]["combined"]["p"]]))))
        c["holm_C_vs_B"] = dict(zip(["bootstrap_dice", "wilcoxon_dice", "wilcoxon_hd95"], map(float, holm([c["C_vs_B"]["dice"]["p"], c["wilcoxon"]["combined"]["dice"], c["wilcoxon"]["combined"]["hd95"]]))))
    # K-fold pituitary on axial and empty masks
    kp = {}
    for k in KFOLDS:
        for m in "ABC":
            p = load(m, f"f{k}", 0)
            p = p[p.plane == "axial"]
            d = p[p.label_idx == 2]
            e = {"n": len(d)}
            if m != "B":
                e["recall"] = float((d.pred == 2).mean())
            if m != "A":
                e["pit_empty_mask"] = float((d.nonempty == 0).mean())
                e["all_tumour_empty_mask"] = float((p[p.label_idx != NT].nonempty == 0).mean())
            kp[f"{m}_f{k}"] = e
    kf["pituitary_axial"] = kp
    out["kfold"] = kf

    with open(R / "13_seeds.json", "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("seeds done ->", R / "13_seeds.json")


def report():
    import base64
    import io
    import re

    import markdown
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
    with open(R / "13_results.json") as f:
        res = json.load(f)
    per = pd.read_csv(R / "13_per_image.csv")
    man = pd.read_csv(ROOT / "data_clean" / "manifest_clean.csv", keep_default_na=False).set_index("filename")
    M, CMP, SEG, PIT = res["metrics"], res["compare"], res["segmentation"], res["pituitary"]

    def g(m, pl, k):
        return M[f"{m}_{pl}"]["test"].get(k, float("nan"))

    def ci(m, pl, k):
        return M[f"{m}_{pl}"]["ci"].get(k, [float("nan")] * 2)

    def fc(m, pl, k, d=3):  # value [lo; hi]
        lo, hi = ci(m, pl, k)
        return f"{g(m, pl, k):.{d}f} [{lo:.{d}f}; {hi:.{d}f}]"

    def fd(x, d=3):  # {"diff","ci95"} -> signed diff [lo; hi]
        return f"{x['diff']:+.{d}f} [{x['ci95'][0]:+.{d}f}; {x['ci95'][1]:+.{d}f}]"

    def pf(p):
        return "<0.001" if p < 0.001 else f"{p:.3f}"

    # ============ figures
    # --- fig1 forest of paired differences
    scopes = PLANES + ["pooled"]
    cols = {"axial": "#b3261e", "coronal": "#2e7d32", "sagittal": "#7b1fa2", "pooled": "#111"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cls_rows = [("macro_f1", "Macro-F1"), ("recall_pituitary", "Recall гипофиза"), ("auroc_tumor_vs_no_tumor", "AUROC опухоль/нет")]
    seg_rows = [("dice", "Dice (все опухоли)"), ("dice_pituitary", "Dice гипофиз"), ("dice_glioma", "Dice глиома")]
    for a, rows, key, title in ((ax[0], cls_rows, "C_vs_A_extra", "Классификация: C минус A (>0: совместная лучше)"),
                                (ax[1], seg_rows, "C_vs_B_extra", "Сегментация: C минус B (>0: совместная лучше)")):
        for ri, (k, lab) in enumerate(rows):
            for si, sc in enumerate(scopes):
                d = CMP[sc][key][k]
                y = ri * 5 - si
                a.errorbar(d["diff"], y, xerr=[[d["diff"] - d["ci95"][0]], [d["ci95"][1] - d["diff"]]], fmt="o" if sc != "pooled" else "D",
                           color=cols[sc], capsize=2, ms=4, label=sc if ri == 0 else None)
        a.axvline(0, color="#888", lw=1)
        a.set_yticks([ri * 5 - 1.5 for ri in range(len(rows))])
        a.set_yticklabels([lab for _, lab in rows])
        a.set_title(title, fontsize=9)
        a.set_xlabel("разность метрики с 95% CI (парный bootstrap по group_id)")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "13_fig1_forest.png")
    plt.close(fig)

    # --- fig2 confusion matrices
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.4))
    for r_, m in enumerate("AC"):
        for c_, pl in enumerate(PLANES):
            cm = np.array(res["confusion"][f"{m}_{pl}"])
            a = axs[r_, c_]
            a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(4):
                for j in range(4):
                    a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] / cm[i].sum() > .5 else "black", fontsize=9)
            a.set_xticks(range(4)), a.set_yticks(range(4))
            a.set_xticklabels(SHORT), a.set_yticklabels(SHORT)
            a.set_title(f"{m}, тест = {pl}", fontsize=9)
            a.set_xlabel("предсказано"), a.set_ylabel("истина")
            a.spines[["left", "bottom"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "13_fig2_confusion.png")
    plt.close(fig)

    # --- fig3 pituitary grid
    def load_pair(fn):
        r = man.loc[fn]
        im = np.array(Image.open(ROOT / "data_clean" / r.image_path).convert("L"))
        mk = np.array(Image.open(ROOT / "data_clean" / r.mask_path).convert("L")) >= 128 if r.mask_path else None
        return im, mk

    miss = PIT["grid_axial_miss"]
    fig, axs = plt.subplots(5, 6, figsize=(11, 9.6))
    for a in axs.ravel():
        a.axis("off")
    for k, it in enumerate(miss):
        a = axs[k // 6, k % 6]
        im, mk = load_pair(it["filename"])
        a.imshow(im, cmap="gray")
        a.contour(mk, levels=[0.5], colors="#ff3b30", linewidths=0.8)
        a.set_title(f"C: {it['c_pred'][:4]}  A: {it['a_pred'][:4]}", fontsize=8)
    for r_, (lab, files) in enumerate([("train coronal", PIT["grid_train_ref"]["coronal"]), ("train sagittal", PIT["grid_train_ref"]["sagittal"]),
                                       ("train axial (в LOPO-axial не используется)", PIT["grid_train_ref_axial_in_other_runs"])]):
        for k, fn in enumerate(files):
            a = axs[2 + r_, k]
            im, mk = load_pair(fn)
            a.imshow(im, cmap="gray")
            a.contour(mk, levels=[0.5], colors="#ff3b30", linewidths=0.8)
            if k == 0:
                a.set_title(lab, fontsize=8, loc="left")
    fig.suptitle("Гипофиз. Строки 1-2: тестовые axial-снимки, которые C отнесла не к гипофизу (подпись: ответ C и ответ A). "
                 "Строки 3-5: обучающие гипофизы в coronal, sagittal и axial", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(FIG / "13_fig3_pituitary_grid.png")
    plt.close(fig)

    # --- fig4 segmentation B vs C: Dice by size quartile and empty-mask share by class
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    for c_, pl in enumerate(PLANES):
        a = axs[0, c_]
        x = np.arange(4)
        for off, m in ((-.2, "B"), (.2, "C")):
            a.bar(x + off, [SEG[f"{m}_{pl}"]["by_size_q"][str(q)]["dice"] for q in range(4)], .4, color=COL[m], label=m)
        a.set_xticks(x)
        a.set_xticklabels(["Q1 малые", "Q2", "Q3", "Q4 крупные"])
        a.set_ylim(0, 1)
        a.set_title(f"Dice по размеру опухоли, тест = {pl}", fontsize=9)
        if c_ == 0:
            a.legend(frameon=False)
        a = axs[1, c_]
        x = np.arange(3)
        for off, m in ((-.2, "B"), (.2, "C")):
            e = [SEG[f"{m}_{pl}"]["by_class"][c]["empty"] for c in CLASSES[:3]]
            a.bar(x + off, e, .4, color=COL[m])
            for xi, v in zip(x + off, e):
                a.text(xi, v + .01, f"{v:.0%}", ha="center", fontsize=7)
        a.set_xticks(x)
        a.set_xticklabels([CL_RU[c] for c in CLASSES[:3]])
        a.set_ylim(0, .7)
        a.set_title("доля пустых масок на опухолях", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "13_fig4_segmentation.png")
    plt.close(fig)

    # --- fig5 mask-brain
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    a = axs[0]
    xs, labs = [], []
    for pi, pl in enumerate(PLANES):
        for mi, m in enumerate("AC"):
            mb = M[f"{m}_{pl}"]["maskbrain"]
            v = mb["test"]["auroc_tumor_vs_no_tumor"]
            lo, hi = mb["test_ci95"]["auroc_tumor_vs_no_tumor"]
            x = pi * 3 + mi
            a.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="o", color=COL[m], capsize=3)
            xs.append(x)
            labs.append(f"{m}\n{pl[:3]}")
    a.axhline(.5, color="#888", lw=1)
    a.set_xticks(xs)
    a.set_xticklabels(labs)
    a.set_ylim(.25, .75)
    a.set_ylabel("AUROC опухоль vs нет (mask-brain)")
    a.set_title("Только фон: AUROC и 95% CI", fontsize=9)
    a = axs[1]
    sv = res["maskbrain_detail"]["input_survival"]["by_label_share_with_head_px"]
    a.bar([CL_RU[c] for c in CLASSES], [sv[c] for c in CLASSES], color="#4b6472")
    for i, c in enumerate(CLASSES):
        a.text(i, sv[c] + .01, f"{sv[c]:.0%}", ha="center", fontsize=8)
    a.set_title("Доля снимков, у которых после обнуления\nголовы остались ненулевые пиксели", fontsize=9)
    a.set_ylim(0, .65)
    plt.setp(a.get_xticklabels(), rotation=15, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "13_fig5_maskbrain.png")
    plt.close(fig)

    # --- fig6 simple bars
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(3)
    for a, (ma, mb_, key, title) in zip(axs, (("A", "C", "macro_f1", "Классификация: насколько верно называем тип (Macro-F1)"),
                                             ("B", "C", "dice", "Обведение: насколько совпало пятно (Dice)"))):
        for off, m in ((-.2, ma), (.2, mb_)):
            a.bar(x + off, [g(m, pl, key) for pl in PLANES], .4, color=COL[m], label={"A": "A: только тип", "B": "B: только обводка", "C": "C: оба задания"}[m])
            for xi, pl in zip(x + off, PLANES):
                a.text(xi, g(m, pl, key) + .01, f"{g(m, pl, key):.2f}", ha="center", fontsize=8)
        a.set_xticks(x)
        a.set_xticklabels(["сверху\n(проверка)", "спереди\n(проверка)", "сбоку\n(проверка)"])
        a.set_ylim(0, 1.2)
        a.set_title(title, fontsize=9)
        a.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "13_fig6_simple_bars.png")
    plt.close(fig)

    # ============ 2 seeds + K-fold (13_seeds.json)
    with open(R / "13_seeds.json") as f:
        S = json.load(f)
    LP, KF = S["lopo"], S["kfold"]
    scp = PLANES + ["pooled"]

    # --- fig7: per-seed points + 2-seed mean with CI
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, rows, key, title in ((ax[0], [("macro_f1", "Macro-F1"), ("recall_pituitary", "Recall гипофиза"), ("recall_glioma", "Recall глиомы")], "C_vs_A", "Классификация: C минус A"),
                                (ax[1], [("dice", "Dice (все опухоли)"), ("dice_pituitary", "Dice гипофиз"), ("empty_share", "Доля пустых масок")], "C_vs_B", "Сегментация: C минус B")):
        for ri, (k, lab) in enumerate(rows):
            for si, sc in enumerate(scp):
                d = LP[sc][key][k]
                y = ri * 5 - si
                a.errorbar(d["mean"], y, xerr=[[d["mean"] - d["ci95"][0]], [d["ci95"][1] - d["mean"]]], fmt="D", color=cols[sc], capsize=2, ms=5, label=sc if ri == 0 else None)
                a.plot(d["per_rep"], [y + .22, y + .22], "o", mfc="none", color=cols[sc], ms=4, lw=0)
        a.axvline(0, color="#888", lw=1)
        a.set_yticks([ri * 5 - 1.5 for ri in range(len(rows))])
        a.set_yticklabels([lab for _, lab in rows])
        a.set_title(title, fontsize=9)
        a.set_xlabel("разность метрики (ромб: среднее 2 seeds, 95% CI; кружки: seeds 0 и 1)", fontsize=8)
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "13_fig7_seeds_forest.png")
    plt.close(fig)

    # --- fig8: seed-to-seed change vs the C-vs-A / C-vs-B difference
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, (mA, mC, k, lab) in zip(ax, (("A", "C", "macro_f1", "Macro-F1: |seed1 − seed0| у A и у C, и |C − A| на каждом seed"),
                                       ("B", "C", "dice", "Dice: |seed1 − seed0| у B и у C, и |C − B| на каждом seed"))):
        x = np.arange(3)
        sd = lambda m, pl: abs(LP[pl]["models"][m]["per_seed"][1][k] - LP[pl]["models"][m]["per_seed"][0][k])
        a.bar(x - .3, [sd(mA, pl) for pl in PLANES], .2, color=COL[mA], label=f"{mA}: разброс seeds")
        a.bar(x - .1, [sd(mC, pl) for pl in PLANES], .2, color=COL[mC], label=f"{mC}: разброс seeds")
        key = "C_vs_A" if mA == "A" else "C_vs_B"
        a.bar(x + .1, [abs(LP[pl][key][k]["per_rep"][0]) for pl in PLANES], .2, color="#999", label="|C − " + mA + "|, seed 0")
        a.bar(x + .3, [abs(LP[pl][key][k]["per_rep"][1]) for pl in PLANES], .2, color="#444", label="|C − " + mA + "|, seed 1")
        a.set_xticks(x)
        a.set_xticklabels(PLANES)
        a.set_title(lab, fontsize=8)
        a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "13_fig8_seed_variability.png")
    plt.close(fig)

    # --- fig9: LOPO (2 seeds) vs K-fold (2 folds)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for a, (key, k, title) in zip(ax, (("C_vs_A", "macro_f1", "C − A, Macro-F1"), ("C_vs_B", "dice", "C − B, Dice"))):
        x = np.arange(3)
        for off, (lab, src, colr) in ((-.15, ("LOPO: плоскость не видна (2 seeds)", LP, "#b3261e")), (.15, ("K-fold: все плоскости видны (2 фолда)", KF, "#2e7d32"))):
            for xi, pl in zip(x, PLANES):
                d = src[pl][key][k]
                a.errorbar(xi + off, d["mean"], yerr=[[d["mean"] - d["ci95"][0]], [d["ci95"][1] - d["mean"]]], fmt="D", color=colr, capsize=3, label=lab if xi == 0 else None)
        a.axhline(0, color="#888", lw=1)
        a.set_xticks(x)
        a.set_xticklabels(PLANES)
        a.set_title(title + " (>0: совместная лучше)", fontsize=9)
    ax[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "13_fig9_kfold_vs_lopo.png")
    plt.close(fig)

    # --- fig10: mask-brain AUROC per seed
    fig, a = plt.subplots(figsize=(8, 3.6))
    xs, labs = [], []
    for pi, pl in enumerate(PLANES):
        for mi, m in enumerate("AC"):
            row = S["maskbrain"][f"{m}_{pl}"]
            for si in range(2):
                x = pi * 5 + mi * 2 + si * .6
                v, (lo, hi) = row["auroc"][si], row["ci"][si]
                a.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="o" if si == 0 else "s", color=COL[m], capsize=2, ms=5)
            xs.append(pi * 5 + mi * 2 + .3)
            labs.append(f"{m}\n{pl[:3]}")
    a.axhline(.5, color="#888", lw=1)
    a.set_xticks(xs)
    a.set_xticklabels(labs)
    a.set_ylim(.25, .8)
    a.set_ylabel("AUROC опухоль vs нет (только фон)")
    a.set_title("mask-brain: круг seed 0, квадрат seed 1, 95% CI", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "13_fig10_maskbrain_seeds.png")
    plt.close(fig)

    # ============ final: 3 seeds + 5 folds (13_final.json)
    with open(R / "13_final.json") as f:
        F = json.load(f)
    FL, FK = F["lopo"], F["kfold"]
    scp = PLANES + ["pooled"]
    ncol = {"axial": "#b3261e", "coronal": "#2e7d32", "sagittal": "#7b1fa2", "pooled": "#111", "all": "#111"}

    def forest(ax_, rows, key, src, title):
        for ri, (k, lab) in enumerate(rows):
            for si, sc in enumerate(src["scopes"]):
                d = src["data"][sc][key][k]
                y = ri * 6 - si
                ax_.errorbar(d["mean"], y, xerr=[[d["mean"] - d["ci95_hier"][0]], [d["ci95_hier"][1] - d["mean"]]], fmt="D", color=ncol[sc], capsize=2, ms=5, label=sc if ri == 0 else None)
                ax_.plot(d["per_rep"], [y + .25] * len(d["per_rep"]), "o", mfc="none", color=ncol[sc], ms=3.5, lw=0)
        ax_.axvline(0, color="#888", lw=1)
        ax_.set_yticks([ri * 6 - 1.5 for ri in range(len(rows))])
        ax_.set_yticklabels([lab for _, lab in rows])
        ax_.set_title(title, fontsize=9)
        ax_.set_xlabel("разность (ромб: среднее, 95% CI с учётом разброса seeds/фолдов; кружки: отдельные seeds/фолды)", fontsize=7)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    forest(ax[0], [("macro_f1", "Macro-F1"), ("recall_pituitary", "Recall гипофиза"), ("recall_glioma", "Recall глиомы")], "C_vs_A", {"scopes": scp, "data": FL}, "LOPO, 3 seeds: C минус A")
    forest(ax[1], [("dice", "Dice (все опухоли)"), ("dice_pituitary", "Dice гипофиз"), ("empty_share", "Доля пустых масок")], "C_vs_B", {"scopes": scp, "data": FL}, "LOPO, 3 seeds: C минус B")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "13_fig11_final_lopo.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
    ks = ["all"] + PLANES
    for a, (key, k, title) in zip(ax, (("C_vs_A", "macro_f1", "K-fold, 5 фолдов: C − A, Macro-F1"), ("C_vs_B", "dice", "K-fold, 5 фолдов: C − B, Dice"))):
        a.axhspan(-.01, .01, color="#d0e8d0", alpha=.6, lw=0)
        for xi, sc in enumerate(ks):
            d = FK[sc][key][k]
            a.plot([xi] * len(d["per_rep"]), d["per_rep"], "o", mfc="none", color="#555", ms=4)
            a.errorbar(xi + .2, d["mean"], yerr=[[d["mean"] - d["ci95_hier"][0]], [d["ci95_hier"][1] - d["mean"]]], fmt="D", color="#2e7d32", capsize=3)
        a.axhline(0, color="#888", lw=1)
        a.set_xticks(range(4))
        a.set_xticklabels(["все плоскости"] + PLANES)
        a.set_title(title + " (зелёная полоса: ±1 п.п.)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "13_fig12_final_kfold.png")
    plt.close(fig)

    fig, a = plt.subplots(figsize=(11, 3.8))
    groups = [(m, lab) for m in "AC" for lab in ("lopo-axial", "lopo-coronal", "lopo-sagittal", "kfold")]
    for gi, (m, lab) in enumerate(groups):
        rows_ = [x for x in F["maskbrain"] if x["model"] == m and ((x["tag"] == lab) if lab != "kfold" else (x["scheme"] == "kfold"))]
        for j, x in enumerate(rows_):
            xx = gi + (j - (len(rows_) - 1) / 2) * .12
            a.errorbar(xx, x["auroc"], yerr=[[x["auroc"] - x["ci"][0]], [x["ci"][1] - x["auroc"]]], fmt="o", color=COL[m], ms=3.5, capsize=1.5, lw=.8)
    a.axhline(.5, color="#888", lw=1)
    a.set_xticks(range(len(groups)))
    a.set_xticklabels([f"{m}\n{lab.replace('lopo-', '')[:5]}" for m, lab in groups], fontsize=8)
    a.set_ylabel("AUROC опухоль/нет (только фон)")
    a.set_title("mask-brain, 28 прогонов классификаторов (A, C): точка один прогон, усы 95% CI", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "13_fig13_maskbrain_all.png")
    plt.close(fig)

    # --- fig14: simple final bars (3-seed means with SD whiskers)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(3)
    for a, (ma, key, title) in zip(axs, (("A", "macro_f1", "Называем тип опухоли (Macro-F1)"), ("B", "dice", "Обводим опухоль (Dice)"))):
        for off, m in ((-.2, ma), (.2, "C")):
            vv = [np.array([r_[key] for r_ in FL[pl]["models"][m]["per_rep"]]) for pl in PLANES]
            a.bar(x + off, [v.mean() for v in vv], .4, yerr=[v.std(ddof=1) for v in vv], capsize=3, color=COL[m], label={"A": "A: только тип", "B": "B: только обводка", "C": "C: оба задания"}[m])
            for xi, v in zip(x + off, vv):
                a.text(xi, v.mean() + .045, f"{v.mean():.2f}", ha="center", fontsize=8)
        a.set_xticks(x)
        a.set_xticklabels(["сверху\n(не видела)", "спереди\n(не видела)", "сбоку\n(не видела)"])
        a.set_ylim(0, 1.2)
        a.set_title(title, fontsize=9)
        a.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "13_fig14_simple_final.png")
    plt.close(fig)

    # ============ tables
    def t_metrics():
        h = "| Тест-плоскость | Модель | Macro-F1 | Recall гипофиза | AUROC опухоль/нет | Sens @ spec 95% (достигнутая spec) | Dice | HD95 (px) | Пустых масок на опухолях |\n|---|---|---|---|---|---|---|---|---|\n"
        for pl in PLANES:
            for m in MODELS:
                has_c, has_s = m != "B", m != "A"
                sg = SEG.get(f"{m}_{pl}")
                h += (f"| {pl} | {m} | " + (fc(m, pl, "macro_f1") if has_c else "—") + " | " + (fc(m, pl, "recall_pituitary", 2) if has_c else "—") + " | "
                      + (fc(m, pl, "auroc_tumor_vs_no_tumor", 4) if has_c else "—") + " | "
                      + (f"{g(m, pl, 'tumor_sens_at_thr'):.3f} ({g(m, pl, 'tumor_spec_at_thr'):.3f})" if has_c else "—") + " | "
                      + (fc(m, pl, "dice") if has_s else "—") + " | " + (f"{g(m, pl, 'hd95'):.1f}" if has_s else "—") + " | "
                      + (f"{sg['empty_pred_share']:.1%}" if sg else "—") + " |\n")
        return h

    def t_compare():
        h = ("| Сравнение | Плоскость | n (картинок / групп) | Δ Macro-F1 [95% CI] | Δ Recall гипофиза [95% CI] | McNemar (A неверно, C верно / A верно, C неверно) | p bootstrap F1 / McNemar, после Holm |\n|---|---|---|---|---|---|---|\n")
        for sc in scopes:
            c = CMP[sc]["C_vs_A"]
            e = CMP[sc]["C_vs_A_extra"]
            mc = c["mcnemar"]
            h += (f"| C − A | {sc} | {c['n_images']} / {c['n_groups']} | {fd(e['macro_f1'])} | {fd(e['recall_pituitary'])} | {mc['a_wrong_b_right']} / {mc['a_right_b_wrong']} | "
                  f"{pf(c['p_holm']['bootstrap_macro_f1'])} / {pf(c['p_holm']['mcnemar'])} |\n")
        h += "\n"
        h += ("| Сравнение | Плоскость | n (картинок / групп) | Δ Dice [95% CI] | Δ HD95, px [95% CI] (меньше лучше) | Δ Dice гипофиз [95% CI] | Wilcoxon Dice / HD95, после Holm |\n|---|---|---|---|---|---|---|\n")
        for sc in scopes:
            c = CMP[sc]["C_vs_B"]
            e = CMP[sc]["C_vs_B_extra"]
            h += (f"| C − B | {sc} | {c['n_images']} / {c['n_groups']} | {fd(e['dice'])} | {fd(e['hd95'], 1)} | {fd(e['dice_pituitary'])} | "
                  f"{pf(c['p_holm']['wilcoxon_dice'])} / {pf(c['p_holm']['wilcoxon_hd95'])} |\n")
        return h

    def f1_table():
        h = "| Плоскость | Модель | F1 глиома | F1 менингиома | F1 гипофиз | F1 нет опухоли |\n|---|---|---|---|---|---|\n"
        for pl in PLANES:
            for m in "AC":
                cm = np.array(res["confusion"][f"{m}_{pl}"], float)
                f = [2 * cm[i, i] / (cm[i].sum() + cm[:, i].sum()) if cm[i].sum() + cm[:, i].sum() else 0 for i in range(4)]
                h += f"| {pl} | {m} | " + " | ".join(f"{x:.2f}" for x in f) + " |\n"
        return h

    def t_pit():
        h = "| Модель, тест | n | предсказано: гипофиз | менингиома | глиома | нет опухоли | средняя p(гипофиз) |\n|---|---|---|---|---|---|---|\n"
        for m in "AC":
            for pl in PLANES:
                d = PIT[f"{m}_{pl}"]
                pc = d["pred_counts"]
                h += f"| {m}, {pl} | {d['n']} | {pc.get('pituitary', 0)} | {pc.get('meningioma', 0)} | {pc.get('glioma', 0)} | {pc.get('no_tumor', 0)} | {d['mean_p_pituitary']:.3f} |\n"
        return h

    def t_seg_axial():
        h = "| Тест axial | B | C |\n|---|---|---|\n"
        b, c = SEG["B_axial"], SEG["C_axial"]
        h += f"| Dice по опухолям | {b['dice']:.3f} | {c['dice']:.3f} |\n| доля пустых предсказанных масок | {b['empty_pred_share']:.1%} | {c['empty_pred_share']:.1%} |\n"
        h += f"| Dice только по непустым предсказаниям | {b['dice_nonempty_only']:.3f} | {c['dice_nonempty_only']:.3f} |\n"
        for cl in CLASSES[:3]:
            h += f"| Dice {cl} (пустых) | {b['by_class'][cl]['dice']:.3f} ({b['by_class'][cl]['empty']:.0%}) | {c['by_class'][cl]['dice']:.3f} ({c['by_class'][cl]['empty']:.0%}) |\n"
        for q, lab in enumerate(["Q1 (самые малые)", "Q2", "Q3", "Q4 (самые крупные)"]):
            h += f"| Dice, размер {lab} (пустых) | {b['by_size_q'][str(q)]['dice']:.3f} ({b['by_size_q'][str(q)]['empty']:.0%}) | {c['by_size_q'][str(q)]['dice']:.3f} ({c['by_size_q'][str(q)]['empty']:.0%}) |\n"
        h += f"| Dice, если классификатор C прав / не прав | — | {c['dice_when_cls_correct']:.3f} / {c['dice_when_cls_wrong']:.3f} (n неправ. = {c['n_cls_wrong']}) |\n"
        return h

    def t_fm():
        h = "| Тест | B: маска на no_tumor | C: маска на no_tumor | C: маска, если классификатор не сказал «нет опухоли» |\n|---|---|---|---|\n"
        for pl in PLANES:
            h += f"| {pl} (n={SEG[f'B_{pl}']['no_tumor_n']}) | {SEG[f'B_{pl}']['no_tumor_false_mask']:.0%} | {SEG[f'C_{pl}']['no_tumor_false_mask']:.0%} | {SEG[f'C_{pl}']['no_tumor_false_mask_gated']:.0%} |\n"
        return h

    def t_mb():
        h = "| Модель, тест | AUROC опухоль/нет [95% CI] | Macro-F1 | Предсказано «нет опухоли» | std балла опухоли | сред. балл: опухоль / no_tumor |\n|---|---|---|---|---|---|\n"
        for pl in PLANES:
            for m in "AC":
                mb = M[f"{m}_{pl}"]["maskbrain"]
                lo, hi = mb["test_ci95"]["auroc_tumor_vs_no_tumor"]
                d = res["maskbrain_detail"][f"{m}_{pl}"]
                h += (f"| {m}, {pl} | {mb['test']['auroc_tumor_vs_no_tumor']:.3f} [{lo:.3f}; {hi:.3f}] | {mb['test']['macro_f1']:.3f} | {d['pred_counts'].get('no_tumor', 0)} из {d['n']} | "
                      f"{d['score_std']:.4f} | {d['mean_score_tumor']:.4f} / {d['mean_score_no_tumor']:.4f} |\n")
        return h

    def t_verify():
        want = {("macro_f1", "A", "axial"): .585, ("macro_f1", "C", "axial"): .541, ("macro_f1", "A", "coronal"): .912, ("macro_f1", "C", "coronal"): .947,
                ("macro_f1", "A", "sagittal"): .732, ("macro_f1", "C", "sagittal"): .770, ("dice", "B", "axial"): .653, ("dice", "C", "axial"): .433,
                ("dice", "B", "coronal"): .798, ("dice", "C", "coronal"): .793, ("dice", "B", "sagittal"): .796, ("dice", "C", "sagittal"): .752}
        h = "| Метрика | Модель | Плоскость | Из задания | Пересчитано | Совпало |\n|---|---|---|---|---|---|\n"
        for (k, m, pl), v in want.items():
            h += f"| {k} | {m} | {pl} | {v:.3f} | {g(m, pl, k):.3f} | {'да' if abs(round(g(m, pl, k), 3) - v) < .0015 else 'НЕТ'} |\n"
        return h

    def t_leak():
        h = "| Held-out | Обучение на | n train / val / test | Снимков held-out плоскости в train+val | Групп, общих у train/val и test |\n|---|---|---|---|---|\n"
        for pl in PLANES:
            c = [x for x in res["leakage_check"] if x["heldout"] == pl and x["model"] == "C"][0]
            h += f"| {pl} | {' + '.join(c['train_planes'])} | {c['n_train']} / {c['n_val']} / {c['n_test']} | {c['train_images_in_heldout_plane']} | 0 |\n"
        return h

    _d = per[(per.model == "B") & (per.heldout == "axial") & (per.label_idx != 3)]
    pit_q1, n_q1 = int(((_d.size_q == 0) & (_d.label_idx == 2)).sum()), int((_d.size_q == 0).sum())
    pit_q2, n_q2 = int(((_d.size_q == 1) & (_d.label_idx == 2)).sum()), int((_d.size_q == 1).sum())
    _dd = [abs(res['maskbrain_detail'][f'{m}_{p}']['mean_score_tumor'] - res['maskbrain_detail'][f'{m}_{p}']['mean_score_no_tumor']) for m in 'AC' for p in PLANES]
    dmin, dmax = min(_dd), max(_dd)
    ga, gc = res["confusion"]["A_axial"], res["confusion"]["C_axial"]
    pa, pc_ = PIT["A_axial"], PIT["C_axial"]
    kf = PIT.get("A_f0_axial_pituitary_recall", {})
    holm = res["holm_primary"]
    cF, cD = CMP["pooled"]["C_vs_A_extra"]["macro_f1"], CMP["pooled"]["C_vs_B_extra"]["dice"]
    mbA_c, mbC_s = M["A_coronal"]["maskbrain"], M["C_sagittal"]["maskbrain"]
    surv = res["maskbrain_detail"]["input_survival"]

    # ---- section 8 (2 seeds + K-fold)
    def fm(d, k=3):
        return f"{d['mean']:+.{k}f} [{d['ci95'][0]:+.{k}f}; {d['ci95'][1]:+.{k}f}]"

    def ps(d, k=3):
        return " / ".join(f"{x:+.{k}f}" for x in d["per_rep"])

    def lv(sc, m, k, d=3):  # per-seed values of a model metric
        return " / ".join(f"{x[k]:.{d}f}" for x in LP[sc]["models"][m]["per_seed"])

    def t8_vals():
        h = "| Плоскость | Модель | Macro-F1 (s0 / s1) | Recall гипофиза | Dice | Пустых масок на опухолях |\n|---|---|---|---|---|---|\n"
        for pl in PLANES:
            for m in MODELS:
                c = m != "B"
                sg = m != "A"
                h += (f"| {pl} | {m} | " + (lv(pl, m, "macro_f1") if c else "—") + " | " + (lv(pl, m, "recall_pituitary", 2) if c else "—") + " | "
                      + (lv(pl, m, "dice") if sg else "—") + " | " + (lv(pl, m, "empty_share", 3) if sg else "—") + " |\n")
        return h

    def t8_cmp():
        h = ("| Плоскость | Δ Macro-F1 по seeds (s0 / s1) | Δ Macro-F1, среднее [95% CI] | Δ Recall гипофиза [95% CI] | Δ Recall глиомы [95% CI] | McNemar по seeds, p (s0 / s1) | Знаковый тест по снимкам (C лучше / A лучше / одинаково), p | Holm: bootstrap F1 / знаковый |\n|---|---|---|---|---|---|---|---|\n")
        for sc in scp:
            v = LP[sc]
            mc = v["mcnemar"]
            h += (f"| {sc} | {ps(v['C_vs_A']['macro_f1'])} | {fm(v['C_vs_A']['macro_f1'])} | {fm(v['C_vs_A']['recall_pituitary'])} | {fm(v['C_vs_A']['recall_glioma'])} | "
                  f"{pf(mc['per_rep'][0]['p'])} / {pf(mc['per_rep'][1]['p'])} | {mc['combined']['images_c_better']} / {mc['combined']['images_a_better']} / {mc['combined']['tied']}, p={pf(mc['combined']['p'])} | "
                  f"{pf(v['holm_C_vs_A']['bootstrap_macro_f1'])} / {pf(v['holm_C_vs_A']['mcnemar_combined'])} |\n")
        h += "\n"
        h += ("| Плоскость | Δ Dice по seeds (s0 / s1) | Δ Dice, среднее [95% CI] | Δ IoU [95% CI] | Δ HD95, px [95% CI] | Δ Dice гипофиз [95% CI] | Δ доли пустых масок [95% CI] | Wilcoxon (по группам, seeds усреднены) Dice / HD95; после Holm |\n|---|---|---|---|---|---|---|---|\n")
        for sc in scp:
            v = LP[sc]
            h += (f"| {sc} | {ps(v['C_vs_B']['dice'])} | {fm(v['C_vs_B']['dice'])} | {fm(v['C_vs_B']['iou'])} | {fm(v['C_vs_B']['hd95'], 1)} | {fm(v['C_vs_B']['dice_pituitary'])} | "
                  f"{fm(v['C_vs_B']['empty_share'])} | {pf(v['wilcoxon']['combined']['dice'])} / {pf(v['wilcoxon']['combined']['hd95'])}; {pf(v['holm_C_vs_B']['wilcoxon_dice'])} / {pf(v['holm_C_vs_B']['wilcoxon_hd95'])} |\n")
        return h

    def t8_seedvar():
        h = "| Модель | Плоскость | Метрика | seed 0 | seed 1 | seed 1 − seed 0 [95% CI по тесту] |\n|---|---|---|---|---|---|\n"
        for m, ks in (("A", ["macro_f1", "recall_pituitary"]), ("C", ["macro_f1", "recall_pituitary", "dice"]), ("B", ["dice"])):
            for pl in PLANES:
                sd = LP[pl]["models"][m]["seed1_minus_seed0"]
                for k in ks:
                    pv = LP[pl]["models"][m]["per_seed"]
                    h += f"| {m} | {pl} | {k} | {pv[0][k]:.3f} | {pv[1][k]:.3f} | {fm(sd[k])} |\n"
        return h

    sv_f1 = [abs(LP[pl]["models"][m]["per_seed"][1]["macro_f1"] - LP[pl]["models"][m]["per_seed"][0]["macro_f1"]) for m in "AC" for pl in PLANES]
    sv_d = [abs(LP[pl]["models"][m]["per_seed"][1]["dice"] - LP[pl]["models"][m]["per_seed"][0]["dice"]) for m in "BC" for pl in PLANES]
    sv_pr = [abs(LP[pl]["models"][m]["per_seed"][1]["recall_pituitary"] - LP[pl]["models"][m]["per_seed"][0]["recall_pituitary"]) for m in "AC" for pl in PLANES]
    ca_abs = [abs(LP[pl]["C_vs_A"]["macro_f1"]["mean"]) for pl in PLANES]
    cb_abs = [abs(LP[pl]["C_vs_B"]["dice"]["mean"]) for pl in PLANES]

    def t8_pit():
        P = S["pituitary_axial"]
        h = "| Модель, seed | recall гипофиза | → менингиома | → глиома | → «нет опухоли» | → гипофиз | пустая маска на гипофизе | пустая маска на всех опухолях | Dice гипофиза |\n|---|---|---|---|---|---|---|---|---|\n"
        for m in "ABC":
            for sd in (0, 1):
                e = P[f"{m}_s{sd}"]
                pcn = e.get("pred_counts", {})
                h += (f"| {m}, s{sd} | " + (f"{e['recall']:.3f}" if e.get("recall") is not None else "—") + " | "
                      + (" | ".join(str(pcn.get(c, 0)) for c in ("meningioma", "glioma", "no_tumor", "pituitary")) if pcn else "— | — | — | —") + " | "
                      + (f"{e['pit_empty_mask']:.1%} | {e['all_tumour_empty_mask']:.1%} | {e['pit_dice']:.3f}" if "pit_dice" in e else "— | — | —") + " |\n")
        return h

    def t8_mb():
        h = "| Модель, тест | AUROC s0 [CI] | AUROC s1 [CI] | AUROC по усреднённому баллу [CI] | Spearman баллов между seeds | «нет опухоли» (доля ответов) s0 / s1 |\n|---|---|---|---|---|---|\n"
        for pl in PLANES:
            for m in "AC":
                r_ = S["maskbrain"][f"{m}_{pl}"]
                h += (f"| {m}, {pl} | {r_['auroc'][0]:.3f} [{r_['ci'][0][0]:.3f}; {r_['ci'][0][1]:.3f}] | {r_['auroc'][1]:.3f} [{r_['ci'][1][0]:.3f}; {r_['ci'][1][1]:.3f}] | "
                      f"{r_['auroc_seed_avg_score']:.3f} [{r_['auroc_seed_avg_ci'][0]:.3f}; {r_['auroc_seed_avg_ci'][1]:.3f}] | {r_['spearman_between_seeds']:.2f} | {r_['pred_notumor_share'][0]:.3f} / {r_['pred_notumor_share'][1]:.3f} |\n")
        return h

    def t8_kf():
        h = ("| Тест | Модель | Macro-F1 (фолд 0 / 1) | Recall гипофиза | Dice | Ложная маска на no_tumor |\n|---|---|---|---|---|---|\n")
        for sc in ["all"] + PLANES:
            for m in MODELS:
                pf_ = KF[sc]["models"][m]["per_fold"]
                c, sg = m != "B", m != "A"
                h += (f"| {sc} | {m} | " + (" / ".join(f"{x['macro_f1']:.3f}" for x in pf_) if c else "—") + " | " + (" / ".join(f"{x['recall_pituitary']:.3f}" for x in pf_) if c else "—") + " | "
                      + (" / ".join(f"{x['dice']:.3f}" for x in pf_) if sg else "—") + " | " + (" / ".join(f"{x['no_tumor_false_mask']:.2f}" for x in pf_) if sg else "—") + " |\n")
        h += "\n| Тест | Δ Macro-F1 (C − A) [95% CI] | McNemar, знаковый тест по снимкам: p (Holm) | Δ Dice (C − B) [95% CI] | Δ HD95, px | Δ доли пустых масок | Δ ложных масок на no_tumor |\n|---|---|---|---|---|---|---|\n"
        for sc in ["all"] + PLANES:
            v = KF[sc]
            h += (f"| {sc} | {fm(v['C_vs_A']['macro_f1'])} | {pf(v['mcnemar']['combined']['p'])} ({pf(v['holm_C_vs_A']['mcnemar_combined'])}) | {fm(v['C_vs_B']['dice'])} | {fm(v['C_vs_B']['hd95'], 1)} | "
                  f"{fm(v['C_vs_B']['empty_share'])} | {fm(v['C_vs_B']['no_tumor_false_mask'], 2)} |\n")
        return h

    P = S["pituitary_axial"]
    HA = S["holm_across_planes"]
    ax2, co2, sa2, po2 = (LP[k] for k in ("axial", "coronal", "sagittal", "pooled"))
    kall = KF["all"]
    mbk = S["maskbrain"]
    sec8 = f"""## 8. Два seeds (0 и 1) и K-fold-референс

> **Предварительно: 2 из 3 seeds LOPO и 2 из 5 фолдов K-fold.** Доверительные интервалы здесь считаются так: на каждой bootstrap-выборке групп (`group_id`) метрика считается отдельно для каждого seed на **одних и тех же** снимках, разность C − A (C − B) усредняется по seeds; интервал отражает случайность тестовых снимков. **Разброс между обучениями (seeds) в интервал не входит**: с двумя seeds его нельзя оценить честно, поэтому он показан отдельно (8.3) как размах двух чисел. McNemar считается по каждому seed отдельно; сводный вариант это знаковый тест по снимкам, для каждого снимка берётся средняя верность по seeds (C лучше / A лучше), одинаковые снимки отбрасываются. Holm применяется внутри каждого сравнения и отдельно по трём плоскостям для главных метрик (Macro-F1 C − A: axial {HA['macro_f1_C_vs_A']['axial']:.3f}, coronal {HA['macro_f1_C_vs_A']['coronal']:.3f}, sagittal {HA['macro_f1_C_vs_A']['sagittal']:.3f}; Dice C − B: {HA['dice_C_vs_B']['axial']:.3f} / {HA['dice_C_vs_B']['coronal']:.3f} / {HA['dice_C_vs_B']['sagittal']:.3f}).

### 8.0 Что подтвердилось и что изменилось

**Коротко:** выводы seed 0 сохраняются (надёжного выигрыша в классификации нет; потеря в сегментации идёт из пустых масок гипофиза на axial). Меняется одно: небольшой «выигрыш» C на coronal и sagittal на втором seed почти пропал.

**Подтвердилось (оба seeds одинаковы по знаку):**
- **Выигрыша в классификации нет.** Среднее по 2 seeds ΔMacro-F1 (C − A): axial {fm(ax2['C_vs_A']['macro_f1'])}, coronal {fm(co2['C_vs_A']['macro_f1'])}, sagittal {fm(sa2['C_vs_A']['macro_f1'])}, все три плоскости {fm(po2['C_vs_A']['macro_f1'])}. Положительные разницы seed 0 на coronal (+0.034) и sagittal (+0.038) на seed 1 почти исчезли ({co2['C_vs_A']['macro_f1']['per_rep'][1]:+.3f} и {sa2['C_vs_A']['macro_f1']['per_rep'][1]:+.3f}). На axial C хуже по Macro-F1 в обоих seeds ({ps(ax2['C_vs_A']['macro_f1'])}) при равной точности (McNemar p по seeds {pf(ax2['mcnemar']['per_rep'][0]['p'])} / {pf(ax2['mcnemar']['per_rep'][1]['p'])}).
- **Сегментацию совместное обучение не улучшает.** ΔDice (C − B): axial {fm(ax2['C_vs_B']['dice'])}, sagittal {fm(sa2['C_vs_B']['dice'])}, coronal {fm(co2['C_vs_B']['dice'])} (нет различий), вместе {fm(po2['C_vs_B']['dice'])}. Оба seeds дают тот же знак и тот же порядок величин ({ps(po2['C_vs_B']['dice'])}).
- **Потеря на axial идёт из пустых масок гипофиза.** Доля пустых масок у C на axial: {P['C_s0']['all_tumour_empty_mask']:.1%} (s0) и {P['C_s1']['all_tumour_empty_mask']:.1%} (s1) против {P['B_s0']['all_tumour_empty_mask']:.1%} и {P['B_s1']['all_tumour_empty_mask']:.1%} у B; на гипофизе {P['C_s0']['pit_empty_mask']:.0%} и {P['C_s1']['pit_empty_mask']:.0%}. Гипофиз даёт {P['gap_share_pituitary_s0']:.0%} (s0) и {P['gap_share_pituitary_s1']:.0%} (s1) всей потери Dice C относительно B на axial.
- **Обвал гипофиза на невиданной axial повторился:** recall A {P['A_s0']['recall']:.3f} / {P['A_s1']['recall']:.3f}, C {P['C_s0']['recall']:.3f} / {P['C_s1']['recall']:.3f}; A относит гипофиз в менингиому ({P['A_s0']['pred_counts'].get('meningioma', 0)} и {P['A_s1']['pred_counts'].get('meningioma', 0)} из 122), C делит между менингиомой и глиомой.

**Изменилось или уточнилось:**
- Коронарная «победа» C в классификации сузилась: ΔMacro-F1 +0.034 → {co2['C_vs_A']['macro_f1']['per_rep'][1]:+.3f}; усреднённо {fm(co2['C_vs_A']['macro_f1'])} (нижняя граница почти у нуля, Holm по плоскостям {HA['macro_f1_C_vs_A']['coronal']:.3f}). Знаковый тест по снимкам на coronal даёт p={pf(co2['mcnemar']['combined']['p'])} (Holm {pf(co2['holm_C_vs_A']['mcnemar_combined'])}): у C на этой плоскости есть небольшое преимущество по числу верных ответов, но оно того же порядка, что разброс между seeds у A (8.3), поэтому «надёжным» мы его не называем.
- На всех трёх плоскостях вместе Macro-F1 одинаков ({fm(po2['C_vs_A']['macro_f1'])}), а точность и recall глиомы у C чуть выше (Δ recall глиомы {fm(po2['C_vs_A']['recall_glioma'])}; знаковый тест по снимкам p={pf(po2['mcnemar']['combined']['p'])}, Holm {pf(po2['holm_C_vs_A']['mcnemar_combined'])}). Это единственный сигнал в пользу C в классификации, и его величина около 1.7 п.п. точности.
- Размер эффекта в сегментации на sagittal ({sa2['C_vs_B']['dice']['mean']:+.3f}) сопоставим с разбросом между seeds у самих моделей (B: {abs(LP['sagittal']['models']['B']['per_seed'][1]['dice'] - LP['sagittal']['models']['B']['per_seed'][0]['dice']):.3f}, C: {abs(LP['sagittal']['models']['C']['per_seed'][1]['dice'] - LP['sagittal']['models']['C']['per_seed'][0]['dice']):.3f}), но знак и величина разницы одинаковы в обоих seeds ({ps(sa2['C_vs_B']['dice'])}).

![Разности по seeds](figures/13_fig7_seeds_forest.png)

### 8.1 Метрики по seeds (s0 / s1)

{t8_vals()}
### 8.2 Парные сравнения по двум seeds

{t8_cmp()}
### 8.3 Разброс между seeds против разности C − A

![Разброс между seeds и разность моделей](figures/13_fig8_seed_variability.png)

{t8_seedvar()}
- Для Macro-F1 разброс между seeds (axial / coronal / sagittal): у A {', '.join(f'{x:.3f}' for x in sv_f1[:3])}, у C {', '.join(f'{x:.3f}' for x in sv_f1[3:])}. Разность C − A (среднее по seeds): {', '.join(f'{x:.3f}' for x in ca_abs)}. **Разброс между seeds у A (до {max(sv_f1[:3]):.3f}) того же порядка, что разность C − A (0.02-0.03)**, поэтому один запуск не может эту разность установить; у C разброс заметно меньше.
- Для Dice: разброс между seeds медиана {np.median(sv_d):.3f}, максимум {max(sv_d):.3f}; разность C − B: {', '.join(f'{x:.3f}' for x in cb_abs)} (axial, coronal, sagittal). **На axial разность в 8-14 раз больше разброса между seeds**, на sagittal примерно равна ему (но стабильна по знаку), на coronal ноль.
- Для recall гипофиза разброс между seeds у одной модели на одной плоскости до {max(sv_pr):.2f} (A на coronal: 0.80 → 0.91, на sagittal 0.26 → 0.36): сравнивать модели по recall гипофиза на одном seed нельзя.

### 8.4 Гипофиз на невиданной axial и пустые маски

{t8_pit()}
Картина та же, что на seed 0: гипофиз почти не узнаётся, остаётся «менингиомой» (A) или «менингиомой/глиомой» (C); ни один не-гипофиз не назван гипофизом (A: {P['A_s0']['false_pituitary_from_other']} и {P['A_s1']['false_pituitary_from_other']}). Доля пустых масок у C на этом гипофизе ещё выше на seed 1, у B она близка к нулю.

### 8.5 Mask-brain по двум seeds

{t8_mb()}
![mask-brain, два seeds](figures/13_fig10_maskbrain_seeds.png)

- **Паттерн «ниже 0.5» не шум, но и не единый «ярлык».** На coronal обе модели и оба seeds (кроме C seed 0, 0.461 [0.419; 0.500]) лежат ниже 0.5 и близки друг к другу: A {mbk['A_coronal']['auroc'][0]:.3f} / {mbk['A_coronal']['auroc'][1]:.3f}, C {mbk['C_coronal']['auroc'][0]:.3f} / {mbk['C_coronal']['auroc'][1]:.3f}. На sagittal у C оба seeds ниже 0.5 ({mbk['C_sagittal']['auroc'][0]:.3f} / {mbk['C_sagittal']['auroc'][1]:.3f}). На axial оба seeds у A и C около 0.5 (интервалы накрывают 0.5).
- **Знак не постоянен между моделями:** у A на sagittal seed 0 даёт {mbk['A_sagittal']['auroc'][0]:.3f}, а seed 1 **{mbk['A_sagittal']['auroc'][1]:.3f} [{mbk['A_sagittal']['ci'][1][0]:.3f}; {mbk['A_sagittal']['ci'][1][1]:.3f}]**, то есть заметно ВЫШЕ 0.5; корреляция баллов между seeds у этой пары {mbk['A_sagittal']['spearman_between_seeds']:.2f} (низкая), у остальных пар 0.49-0.89. Значит, реакция на мелкие остатки фона частично определяется конкретным обучением, а не только данными.
- **Вывод по шорткату.** Остаточная связь модель-балл ↔ класс по фону существует и воспроизводится как минимум на coronal и у C на sagittal (AUROC 0.31-0.46, оба seeds), поэтому говорить «шума нет, шорткат нулевой» нельзя. На уровне решений ничего не происходит: во всех 12 прогонах 99.4-100% снимков получают «нет опухоли». AUROC 0.70 у A (sagittal, seed 1) показывает, что при другой калибровке порога такая связь могла бы быть использована, это надо проверять после перекалибровки. Практически: на фоновой «шпаргалке» полагаться нельзя, но и серьёзного рабочего ярлыка мы не видим.

### 8.6 K-fold как референс: все плоскости видны (фолды 0 и 1, seed 0)

{t8_kf()}
![LOPO против K-fold](figures/13_fig9_kfold_vs_lopo.png)

- Когда все плоскости видны в обучении, обе классификационные модели близки к потолку (Macro-F1 {kall['models']['A']['per_fold'][0]['macro_f1']:.3f} / {kall['models']['A']['per_fold'][1]['macro_f1']:.3f} у A, {kall['models']['C']['per_fold'][0]['macro_f1']:.3f} / {kall['models']['C']['per_fold'][1]['macro_f1']:.3f} у C). Разность C − A {fm(kall['C_vs_A']['macro_f1'])}: **нет различий**. Распознавание гипофиза на axial здесь не проблема: recall 0.99-1.00 у A и C (фолды 0 и 1).
- Сегментация: ΔDice (C − B) {fm(kall['C_vs_B']['dice'])}, различий нет (Wilcoxon по Dice p={pf(kall['wilcoxon']['combined']['dice'])}, после Holm {pf(kall['holm_C_vs_B']['wilcoxon_dice'])}); HD95 у C чуть хуже ({fm(kall['C_vs_B']['hd95'], 1)} px), доля пустых масок на опухолях {kall['models']['C']['per_fold'][0]['empty_share']:.1%} / {kall['models']['C']['per_fold'][1]['empty_share']:.1%} против {kall['models']['B']['per_fold'][0]['empty_share']:.1%} / {kall['models']['B']['per_fold'][1]['empty_share']:.1%}. Падение C на axial (-0.21 Dice) в K-fold отсутствует: {fm(KF['axial']['C_vs_B']['dice'])}.
- Ложная маска на снимках без опухоли у C (без гейтинга классификатором) в K-fold частота выше, чем у B ({fm(kall['C_vs_B']['no_tumor_false_mask'], 2)}); это не метрика качества обводки опухоли, но подтверждает, что маске на no_tumor верить нельзя ни у одной модели без классификатора.
- **Контраст с LOPO.** Все «проблемы» C (потеря Dice, пустые маски) и все различия между моделями возникают только тогда, когда плоскость в обучении отсутствует. Когда плоскости видны, совместное обучение ни помогает, ни мешает (разности меньше 1 п.п. по Macro-F1 и Dice). Это 2 из 5 фолдов, остальные ещё считаются.

### 8.7 Итог по двум seeds

**Улучшает ли совместное обучение переносимость на невиданную плоскость? По двум seeds: нет.**
- axial: классификация хуже по Macro-F1 ({fm(ax2['C_vs_A']['macro_f1'])}), сегментация значительно хуже ({fm(ax2['C_vs_B']['dice'])});
- coronal: классификация, возможно, чуть лучше (+0.022, нижняя граница {co2['C_vs_A']['macro_f1']['ci95'][0]:+.3f}, того же порядка, что разброс между seeds у A), сегментация без различий;
- sagittal: классификация без различий ({fm(sa2['C_vs_A']['macro_f1'])}), сегментация хуже ({fm(sa2['C_vs_B']['dice'])});
- все три плоскости вместе: Macro-F1 {fm(po2['C_vs_A']['macro_f1'])}, Dice {fm(po2['C_vs_B']['dice'])}.

**Что остаётся открытым:** третий seed LOPO; K-fold фолды 2-4; абляция связи классификации и обводки в C (другое λ, заморозка энкодера); калибровка порога на новой плоскости; Grad-CAM; поведение A sagittal seed 1 в mask-brain (AUROC 0.70).

"""
    # ---- section 9 (final)
    def fh(d, k=3):  # mean ± sd [hier CI]
        return f"{d['mean']:+.{k}f} ± {d['sd']:.{k}f} [{d['ci95_hier'][0]:+.{k}f}; {d['ci95_hier'][1]:+.{k}f}]"

    def fi(d, k=3):
        return f"[{d['ci95_img'][0]:+.{k}f}; {d['ci95_img'][1]:+.{k}f}]"

    def pr(d, k=3):
        return " / ".join(f"{x:+.{k}f}" for x in d["per_rep"])

    def mv(blk, m, k, d=3):  # per-replicate values and mean±sd
        v = np.array([x[k] for x in blk["models"][m]["per_rep"]], float)
        return " / ".join(f"{x:.{d}f}" for x in v) + f" ; {v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"

    def t9_vals():
        h = "| Плоскость | Модель | Macro-F1: seeds 0 / 1 / 2 ; среднее ± SD | Recall гипофиза ; среднее ± SD | Dice: seeds 0 / 1 / 2 ; среднее ± SD |\n|---|---|---|---|---|\n"
        for pl in PLANES:
            for m in MODELS:
                b = FL[pl]
                h += (f"| {pl} | {m} | " + (mv(b, m, "macro_f1") if m != "B" else "—") + " | " + (mv(b, m, "recall_pituitary", 2) if m != "B" else "—") + " | "
                      + (mv(b, m, "dice") if m != "A" else "—") + " |\n")
        return h

    def t9_cmp(src, units, unit_lbl):
        h = (f"| Плоскость | Δ Macro-F1 по {unit_lbl} | среднее ± SD [95% CI с разбросом] | 95% CI только по снимкам | Δ Recall гипофиза | Δ Recall глиомы | McNemar по {unit_lbl} (p) | Сводный знаковый тест по снимкам: C лучше / A лучше, p | Holm: bootstrap F1 / знаковый |\n|---|---|---|---|---|---|---|---|---|\n")
        for sc in units:
            v = src[sc]
            mc = v["mcnemar"]
            h += (f"| {sc} | {pr(v['C_vs_A']['macro_f1'])} | {fh(v['C_vs_A']['macro_f1'])} | {fi(v['C_vs_A']['macro_f1'])} | {fh(v['C_vs_A']['recall_pituitary'])} | {fh(v['C_vs_A']['recall_glioma'])} | "
                  + " / ".join(pf(x['p']) for x in mc['per_rep']) + f" | {mc['combined']['images_c_better']} / {mc['combined']['images_a_better']}, p={pf(mc['combined']['p'])} | "
                  f"{pf(v['holm_C_vs_A']['bootstrap_macro_f1'])} / {pf(v['holm_C_vs_A']['mcnemar_combined'])} |\n")
        h += "\n"
        h += (f"| Плоскость | Δ Dice по {unit_lbl} | среднее ± SD [95% CI с разбросом] | 95% CI только по снимкам | Δ IoU | Δ HD95, px | Δ Dice гипофиз | Δ доли пустых масок | Wilcoxon (seeds/фолды усреднены) Dice / HD95; Holm |\n|---|---|---|---|---|---|---|---|---|\n")
        for sc in units:
            v = src[sc]
            h += (f"| {sc} | {pr(v['C_vs_B']['dice'])} | {fh(v['C_vs_B']['dice'])} | {fi(v['C_vs_B']['dice'])} | {fh(v['C_vs_B']['iou'])} | {fh(v['C_vs_B']['hd95'], 1)} | {fh(v['C_vs_B']['dice_pituitary'])} | {fh(v['C_vs_B']['empty_share'])} | "
                  f"{pf(v['wilcoxon']['combined']['dice'])} / {pf(v['wilcoxon']['combined']['hd95'])}; {pf(v['holm_C_vs_B']['wilcoxon_dice'])} / {pf(v['holm_C_vs_B']['wilcoxon_hd95'])} |\n")
        return h

    H1 = F["h1"]
    CR = F["criteria"]

    def okx(b):
        return "ВЫПОЛНЕН" if b else "НЕ ВЫПОЛНЕН"

    def t9_h1():
        h = "| Что проверяем | Требование (00_FINAL_REPORT.md, 4.4) | Результат | Статус |\n|---|---|---|---|\n"
        h += (f"| H1 через Macro-F1 (LOPO, все плоскости вместе) | прирост C над A ≥ +0.02, нижняя граница 95% CI > 0 после Holm, Dice не хуже −0.01 | {H1['gain_f1']:+.3f} [{H1['gain_f1_ci_hier'][0]:+.3f}; {H1['gain_f1_ci_hier'][1]:+.3f}], Holm p={H1['holm_p'][0]:.3f}; ΔDice {H1['gain_dice']:+.3f} | **{okx(H1['pass_via_f1'])}** |\n")
        h += (f"| H1 через Dice (LOPO, все плоскости вместе) | прирост C над B ≥ +0.02, нижняя граница > 0 после Holm, Macro-F1 не хуже −0.01 | {H1['gain_dice']:+.3f} [{H1['gain_dice_ci_hier'][0]:+.3f}; {H1['gain_dice_ci_hier'][1]:+.3f}], Holm p={H1['holm_p'][1]:.3f} | **{okx(H1['pass_via_dice'])}** (эффект противоположного знака) |\n")
        h += f"| **H1 в целом** | любая из двух строк выше | | **{'ПОДТВЕРЖДЕНА' if H1['pass'] else 'НЕ ПОДТВЕРЖДЕНА'}** |\n"
        for pl in PLANES:
            e = H1["per_plane"][pl]
            h += f"| справочно: {pl} | те же правила по плоскости | ΔF1 {e['f1']:+.3f} (нижняя гр. {e['f1_lo_hier']:+.3f}); ΔDice {e['dice']:+.3f} (нижняя гр. {e['dice_lo_hier']:+.3f}) | {'ВЫПОЛНЕН' if (e['f1'] >= .02 and e['f1_lo_hier'] > 0 and e['dice'] >= -.01) or (e['dice'] >= .02 and e['dice_lo_hier'] > 0 and e['f1'] >= -.01) else 'не выполнен'} |\n"
        return h

    def t9_kfold_vals():
        h = "| Тест | Модель | Macro-F1 по фолдам 0-4 ; среднее ± SD | Dice по фолдам 0-4 ; среднее ± SD |\n|---|---|---|---|\n"
        for sc in ["all"] + PLANES:
            for m in MODELS:
                b = FK[sc]
                h += f"| {sc} | {m} | " + (mv(b, m, "macro_f1") if m != "B" else "—") + " | " + (mv(b, m, "dice") if m != "A" else "—") + " |\n"
        return h

    def t9_crit():
        h = "| Модель | Критерий | среднее ± SD по 5 фолдам | худший фолд | по среднему | во всех фолдах |\n|---|---|---|---|---|---|\n"
        for x in F["kfold_criteria"]:
            h += f"| {x['model']} | {x['criterion']} | {x['mean']:.3f} ± {x['sd']:.3f} | {x['min_fold']:.3f} | {'выполнен' if x['pass_mean'] else '**не выполнен**'} | {'выполнен' if x['pass_all_folds'] else '**не выполнен**'} |\n"
        return h

    NI = F["kfold_noninferiority"]
    spec_vals = {m: [r_["tumor_spec_at_thr"] for r_ in F["kfold_abs"][m]] for m in "AC"}

    def t9_pit():
        P_ = F["pituitary_axial"]
        h = "| Модель, seed | recall гипофиза | → менингиома | → глиома | → «нет опухоли» | → гипофиз | пустая маска на гипофизе | пустая маска на всех опухолях | Dice гипофиза | доля гипофиза в потере Dice (C − B) |\n|---|---|---|---|---|---|---|---|---|---|\n"
        for m in "ABC":
            for sd in (0, 1, 2):
                e = P_[f"{m}_s{sd}"]
                pc_ = e.get("pred_counts", {})
                h += (f"| {m}, s{sd} | " + (f"{e['recall']:.3f}" if "recall" in e else "—") + " | " + (" | ".join(str(pc_.get(c, 0)) for c in ("meningioma", "glioma", "no_tumor", "pituitary")) if pc_ else "— | — | — | —") + " | "
                      + (f"{e['pit_empty']:.1%} | {e['tumour_empty']:.1%} | {e['pit_dice']:.3f}" if "pit_dice" in e else "— | — | —") + " | " + (f"{P_[f'gap_share_pituitary_s{sd}']:.0%}" if m == "C" else "") + " |\n")
        h += "\n| Доля пустых масок на опухолях | seeds 0 / 1 / 2 (LOPO) ; среднее ± SD | K-fold, 5 фолдов ; среднее ± SD |\n|---|---|---|\n"
        em = P_["empty_rates"]
        for m in "BC":
            for pl in PLANES:
                v = np.array(em[f"{m}_{pl}"])
                kk = np.array(em[f"{m}_kfold"]) if pl == "axial" else None
                h += f"| {m}, тест {pl} | " + " / ".join(f"{x:.3f}" for x in v) + f" ; {v.mean():.3f} ± {v.std(ddof=1):.3f} | " + (" / ".join(f"{x:.3f}" for x in kk) + f" ; {kk.mean():.3f} ± {kk.std(ddof=1):.3f}" if kk is not None else "") + " |\n"
        return h

    MBR = F["maskbrain"]

    def t9_mb():
        h = "| Модель | Схема | Прогонов | AUROC: среднее [мин; макс] | Интервал целиком ниже 0.5 / накрывает 0.5 / целиком выше 0.5 | Мин. доля ответов «нет опухоли» |\n|---|---|---|---|---|---|\n"
        for m in "AC":
            for lab, flt in [("LOPO axial", lambda x: x["tag"] == "lopo-axial"), ("LOPO coronal", lambda x: x["tag"] == "lopo-coronal"), ("LOPO sagittal", lambda x: x["tag"] == "lopo-sagittal"),
                             ("LOPO, все", lambda x: x["scheme"] == "lopo"), ("K-fold", lambda x: x["scheme"] == "kfold")]:
                rows_ = [x for x in MBR if x["model"] == m and flt(x)]
                au = [x["auroc"] for x in rows_]
                bl, ab = sum(x["ci"][1] < .5 for x in rows_), sum(x["ci"][0] > .5 for x in rows_)
                h += f"| {m} | {lab} | {len(rows_)} | {np.mean(au):.3f} [{min(au):.3f}; {max(au):.3f}] | {bl} / {len(rows_) - bl - ab} / {ab} | {min(x['no_tumor_share'] for x in rows_):.3f} |\n"
        bb = [x for x in MBR if x["model"] == "B"]
        h += f"| B | LOPO + K-fold | {len(bb)} | Dice на фоне = {max(x['dice'] for x in bb):.3f} во всех прогонах | не применимо (нет классификации) | доля непустых масок на фоне: макс. {max(x['nonempty_share'] for x in bb):.3f} |\n"
        return h

    mb_a = [x for x in MBR if x["model"] == "A"]
    mb_c = [x for x in MBR if x["model"] == "C"]
    n_cls = len(mb_a) + len(mb_c)
    n_below = sum(x["ci"][1] < .5 for x in mb_a + mb_c)
    n_above = sum(x["ci"][0] > .5 for x in mb_a + mb_c)
    r9 = F["c_f3_resume"]
    kfa, kfc = F["kfold_abs"]["A"], F["kfold_abs"]["C"]
    P9 = F["pituitary_axial"]
    pl9, co9, sa9, ax9 = FL["pooled"], FL["coronal"], FL["sagittal"], FL["axial"]
    kall9 = FK["all"]
    cglio = [x for x in F["kfold_criteria"] if x["model"] == "C" and "glioma" in x["criterion"] and "Dice" in x["criterion"]][0]
    bglio = [x for x in F["kfold_criteria"] if x["model"] == "B" and "glioma" in x["criterion"] and "Dice" in x["criterion"]][0]
    sec9 = f"""## 9. 3 seeds + 5 фолдов: итог

> **Итоговый раздел.** Обучение завершено полностью: LOPO seeds 0, 1, 2 (A, B, C × 3 held-out плоскости = 27 прогонов) и K-fold фолды 0-4 (seed 0; 15 прогонов). Разделы 0-8 выше это промежуточные этапы (seed 0, затем 2 seeds), они сохранены; **где они расходятся с этим разделом, верен раздел 9.** Интервалы «с разбросом» это иерархический bootstrap: на каждой выборке сначала пересэмплируются seeds (в K-fold: фолды), затем группы `group_id`; интервалы «только по снимкам» не учитывают разброс между обучениями. Seeds три, поэтому оценка разброса грубая.

### 9.0 Ответ

**Совместное обучение (C) не улучшает перенос на невиданную плоскость: тип опухоли оно называет так же, как A, а обводит хуже, чем B; когда все плоскости видны в обучении, разницы нет.**

- **H1 (улучшение при LOPO) {'подтверждена' if H1['pass'] else 'НЕ подтверждена'}.** Все три плоскости вместе: ΔMacro-F1 (C − A) {fh(pl9['C_vs_A']['macro_f1'])}, ΔDice (C − B) {fh(pl9['C_vs_B']['dice'])}. Порог +0.02 по F1 не достигнут (интервал включает 0), по Dice эффект противоположного знака.
- **Классификация:** после третьего seed «выигрыш» C исчез: axial {fh(ax9['C_vs_A']['macro_f1'])}, coronal {fh(co9['C_vs_A']['macro_f1'])}, sagittal {fh(sa9['C_vs_A']['macro_f1'])}. Seed 2 на sagittal даёт ΔF1 {sa9['C_vs_A']['macro_f1']['per_rep'][2]:+.3f} (A 0.853, C 0.816): разброс между seeds у одной модели (до {np.std([x['macro_f1'] for x in sa9['models']['A']['per_rep']], ddof=1):.3f} SD у A на sagittal) больше любой разницы между моделями.
- **Сегментация:** C хуже B на axial ({fh(ax9['C_vs_B']['dice'])}) и sagittal ({fh(sa9['C_vs_B']['dice'])}), на coronal без различий ({fh(co9['C_vs_B']['dice'])}); во всех трёх seeds знак тот же.
- **Причина на axial:** пустые маски гипофиза. C оставляет пустыми {P9['C_s0']['tumour_empty']:.0%} / {P9['C_s1']['tumour_empty']:.0%} / {P9['C_s2']['tumour_empty']:.0%} масок опухолей (seeds 0 / 1 / 2) против {P9['B_s0']['tumour_empty']:.0%} / {P9['B_s1']['tumour_empty']:.0%} / {P9['B_s2']['tumour_empty']:.0%} у B; гипофиз (A и C почти не узнают его на невиданной axial, recall ≤ {max(P9[f'{m}_s{sd}']['recall'] for m in 'AC' for sd in (0, 1, 2)):.3f}) даёт ≥ 82% потери Dice.
- **K-fold (все плоскости видны, 5 фолдов):** Macro-F1 A {np.mean([x['macro_f1'] for x in kfa]):.3f}, C {np.mean([x['macro_f1'] for x in kfc]):.3f}; Dice B {np.mean([x['dice'] for x in F['kfold_abs']['B']]):.3f}, C {np.mean([x['dice'] for x in kfc]):.3f}; разности {fh(kall9['C_vs_A']['macro_f1'])} и {fh(kall9['C_vs_B']['dice'])}. Различий практически нет; C не хуже базовых моделей более чем на 1 п.п. по точечным оценкам.

### 9.1 Критерии успеха из 00_FINAL_REPORT.md, п. 4.4

{t9_h1()}
Абсолютные критерии на K-fold (все плоскости видны) по среднему и по всем 5 фолдам:

{t9_crit()}
**Итог по критериям.**
- **Классификация (Macro-F1 ≥ 0.95, recall каждого класса ≥ 0.92):** A и C **выполняют** (в каждом из 5 фолдов; самый слабый recall {min(x['recall_meningioma'] for x in kfa):.3f} у A и {min(x['recall_meningioma'] for x in kfc):.3f} у C на менингиоме).
- **Tumor vs no_tumor (sens ≥ 0.98 при specificity 95%):** A и C **выполняют** (sens 1.000 во всех фолдах; достигнутая specificity по порогу с валидации A {np.mean(spec_vals['A']):.3f} (мин. {min(spec_vals['A']):.3f}), C {np.mean(spec_vals['C']):.3f} (мин. {min(spec_vals['C']):.3f}); контроль по ROC теста тоже 1.000). Оговорка из отчёта 4.4: клиническим это считать нельзя без внешнего набора.
- **Сегментация (средний Dice ≥ 0.80; для каждого класса ≥ 0.75):** средний Dice **выполняют** B и C (0.854 и 0.849). Для классов: **C не выполняет на глиоме** (Dice {cglio['mean']:.3f} ± {cglio['sd']:.3f}; ниже 0.75 в 4 из 5 фолдов, в фолде 2 {max(x['dice_glioma'] for x in F['kfold_abs']['C']):.3f}; до порога не хватает 0.004); **B выполняет по среднему** ({bglio['mean']:.3f}), но в одном из пяти фолдов ниже 0.75 (худший {bglio['min_fold']:.3f}). Менингиома и гипофиз проходят у обеих.
- **Не ухудшить in-distribution (не хуже baseline более чем на 1 п.п.):** по точечным оценкам **выполнен** (ΔF1 {NI['f1_diff']:+.3f} [{NI['f1_ci_hier'][0]:+.3f}; {NI['f1_ci_hier'][1]:+.3f}], ΔDice {NI['dice_diff']:+.3f} [{NI['dice_ci_hier'][0]:+.3f}; {NI['dice_ci_hier'][1]:+.3f}]); для F1 и нижняя граница выше −0.01, для Dice нижняя граница {NI['dice_ci_hier'][0]:+.3f} чуть ниже −0.010, то есть вывод «не хуже на 1 п.п.» по CI на грани.
- **H1:** **не подтверждена** (см. таблицу выше).

### 9.2 LOPO, 3 seeds: метрики и сравнения

{t9_vals()}
{t9_cmp(FL, scp, "seeds (s0 / s1 / s2)")}
Holm по трём плоскостям для главных метрик (интервалы с разбросом seeds): Macro-F1 C − A: axial {F['holm_planes']['macro_f1_C_vs_A']['axial']:.3f}, coronal {F['holm_planes']['macro_f1_C_vs_A']['coronal']:.3f}, sagittal {F['holm_planes']['macro_f1_C_vs_A']['sagittal']:.3f}; Dice C − B: {F['holm_planes']['dice_C_vs_B']['axial']:.3f} / {F['holm_planes']['dice_C_vs_B']['coronal']:.3f} / {F['holm_planes']['dice_C_vs_B']['sagittal']:.3f} (axial, coronal, sagittal).

![LOPO, 3 seeds](figures/13_fig11_final_lopo.png)

- **Классификация.** Среднее ΔMacro-F1 по плоскостям: axial {ax9['C_vs_A']['macro_f1']['mean']:+.3f}, coronal {co9['C_vs_A']['macro_f1']['mean']:+.3f}, sagittal {sa9['C_vs_A']['macro_f1']['mean']:+.3f}; во всех трёх случаях интервал с разбросом включает 0. На coronal сводный знаковый тест даёт p={pf(co9['mcnemar']['combined']['p'])} (Holm {pf(co9['holm_C_vs_A']['mcnemar_combined'])}): C чуть чаще верна по числу снимков ({co9['mcnemar']['combined']['images_c_better']} против {co9['mcnemar']['combined']['images_a_better']} по снимкам, усреднённым по seeds; по seeds отдельно p={' / '.join(pf(x['p']) for x in co9['mcnemar']['per_rep'])}), но Macro-F1 это не подтверждает. Единственный стабильный плюс C в классификации: recall глиомы на всех плоскостях {fh(pl9['C_vs_A']['recall_glioma'])} (около +2.5 п.п.), нижняя граница около нуля.
- **Сегментация.** Потеря Dice у C воспроизводится во всех трёх seeds на axial и sagittal; интервал с разбросом исключает 0 ({fh(ax9['C_vs_B']['dice'])} и {fh(sa9['C_vs_B']['dice'])}). HD95 у C хуже на всех плоскостях.

### 9.3 K-fold, 5 фолдов (все плоскости видны)

{t9_kfold_vals()}
{t9_cmp(FK, ['all'] + PLANES, 'фолдам (f0-f4)')}
![K-fold, 5 фолдов](figures/13_fig12_final_kfold.png)

- Различия между C и A, C и B в K-fold малы: ΔMacro-F1 {fh(kall9['C_vs_A']['macro_f1'])}, ΔDice {fh(kall9['C_vs_B']['dice'])}. Wilcoxon по Dice значим формально (p {pf(kall9['wilcoxon']['combined']['dice'])}, Holm {pf(kall9['holm_C_vs_B']['wilcoxon_dice'])}) при размере эффекта меньше 0.5 п.п.: это статистика маленького эффекта на хвостах, а не практическая разница. C даёт чуть больше пустых масок ({fh(kall9['C_vs_B']['empty_share'])}) и чуть хуже HD95 ({fh(kall9['C_vs_B']['hd95'], 1)} px).
- Знаковый тест по снимкам для классификации: C верна чаще на {kall9['mcnemar']['combined']['images_c_better']} снимках против {kall9['mcnemar']['combined']['images_a_better']} (p={pf(kall9['mcnemar']['combined']['p'])}, Holm {pf(kall9['holm_C_vs_A']['mcnemar_combined'])}). Это около 1.6 п.п. числа различающихся ответов на 872 снимка и не подтверждается Macro-F1.

### 9.4 Гипофиз на невиданной axial и пустые маски C (3 seeds)

{t9_pit()}
- **Гипофиз на невиданной axial не узнаётся ни одной моделью в трёх seeds:** recall A {', '.join(f"{P9[f'A_s{s}']['recall']:.3f}" for s in (0, 1, 2))}, C {', '.join(f"{P9[f'C_s{s}']['recall']:.3f}" for s in (0, 1, 2))}; A относит его в менингиому ({', '.join(str(P9[f'A_s{s}']['pred_counts'].get('meningioma', 0)) for s in (0, 1, 2))} из 122), C в менингиому и глиому. Ни одной ложной «гипофиз» из других классов нет ни у одной модели.
- **Тот же гипофиз при видимой axial (K-fold):** recall A {np.mean(F['pituitary_axial']['kfold_axial_pituitary']['A']):.3f}, C {np.mean(F['pituitary_axial']['kfold_axial_pituitary']['C']):.3f}. Значит, это предел переноса, а не дефект данных или кода.
- **Доля гипофиза в потере Dice** 82% / 83% / 102% (больше 100% значит, что на остальных классах C в этом seed чуть лучше B).
- **Пустые маски у C** на axial в 3 seeds: {', '.join(f"{P9[f'C_s{s}']['tumour_empty']:.1%}" for s in (0, 1, 2))} всех опухолей и {', '.join(f"{P9[f'C_s{s}']['pit_empty']:.0%}" for s in (0, 1, 2))} гипофизов (у B {', '.join(f"{P9[f'B_s{s}']['tumour_empty']:.1%}" for s in (0, 1, 2))}). Seed 2 мягче (16% против 27% и 31%), но тенденция та же. На coronal, sagittal и в K-fold пустых масок немного (до 7.5%), у B почти нет.

### 9.5 Mask-brain по всем 42 прогонам

{t9_mb()}
![mask-brain, все прогоны](figures/13_fig13_maskbrain_all.png)

- **Решения по фону не принимаются.** Во всех {n_cls} прогонах классификаторов минимум {min(x['no_tumor_share'] for x in mb_a + mb_c):.1%} снимков получают «нет опухоли»; B на чистом фоне рисует непустую маску максимум на {max(x['nonempty_share'] for x in MBR if x['model'] == 'B'):.1%} снимков и всегда с Dice 0.
- **Остаточная зависимость от фона всё же есть, она зависит от модели и схемы.** Из {n_cls} прогонов A и C интервал AUROC целиком ниже 0.5 в {n_below}, целиком выше 0.5 в {n_above}, накрывает 0.5 в {n_cls - n_below - n_above}. В K-fold все 5 прогонов A выше 0.5 (0.54-0.62), а все 5 прогонов C ниже (0.38-0.42): знак эффекта связан с типом модели (A или C), а не со случайностью: 5 из 5 в каждой группе. На LOPO у C на sagittal все 3 seeds около 0.31-0.34, у A знак на coronal и sagittal меняется между seeds (0.39 / 0.39 / 0.61 и 0.55 / 0.70 / 0.49).
- **Вывод.** Остатки фона несут слабую информацию о классе (отпечаток источника, см. отчёт 12), и обученные модели реагируют на неё слабо, но воспроизводимо. На уровне решений это не проявляется, и по масштабу (AUROC отклоняется от 0.5 не более чем на 0.19) это не рабочий ярлык. Но утверждать, что «фон не используется», по этим данным нельзя; исключить это можно только дополнительными проверками (Grad-CAM, внешний набор).

### 9.6 Проверка C_f3_0 (прерван и продолжен)

- Лог `outputs/runs/logs/C_f3_0_train.out.log` содержит строку «{r9['log_resume_line'][0] if r9['log_resume_line'] else 'resumed: нет строки'}»: **прогон продолжен с эпохи 6, а не перезапущен.** `train_log.json` содержит {r9['epochs_in_log']['C']} непрерывных эпох 0-29 (как у A и B), `config.json` совпадает с остальными (epochs={r9['epochs']}, batch_size={r9['batch_size']}, n_train={r9['n_train']}, те же lr, wd, λ, seed), эпохи 4-8 идут без разрыва (loss {', '.join(str(x) for x in r9['loss_epochs_4_8'])}; val {', '.join(str(x) for x in r9['val_epochs_4_8'])}).
- Бюджет тот же: 30 эпох, 477 батчей на эпоху. Различие: при возобновлении восстанавливаются модель, оптимизатор, расписание LR и scaler, но **не состояние генераторов случайных чисел аугментации**, поэтому эпохи 6-29 видели другую последовательность аугментаций, чем непрерывный прогон. Лучшая val-оценка C_f3_0 ({r9['final_val_by_fold_C']['f3']:.3f}) находится в диапазоне остальных фолдов C ({min(r9['final_val_by_fold_C'].values()):.3f}-{max(r9['final_val_by_fold_C'].values()):.3f}), заметного ущерба нет.

### 9.7 Ограничения и дальнейшие шаги

**Ограничения.**
- **Нет номеров пациентов:** `group_id` это прокси по похожести срезов (4017 из 4321 групп в train одиночные), то есть разбиение фактически на уровне срезов. Непохожие срезы одного пациента могут оказаться и в обучении, и в проверке, особенно в K-fold; K-fold-цифры (около 0.98) могут быть завышены.
- **Последовательность (T1) проверена только выборочно:** у снимков с опухолью `sequence_check` в основном «unchecked» (проверено 100 из них, 1 оказался FLAIR); примеси других последовательностей и различия протоколов между классами и плоскостями возможны.
- **Перенос порога на невиданную плоскость плох:** порог «95% specificity» с валидации даёт на невиданной плоскости специфичность 0.65-1.00 (раздел 2).
- **Нет абляции пустых масок C:** причина связи между классификацией и обводкой (другое λ, замороженный энкодер, гейтинг классификатором) не проверена, это гипотеза.
- **Один набор данных, нет внешнего;** результат не говорит о других сканерах и центрах.
- **Остаточный отпечаток шума:** после смягчения проба f на тренировочном виде всё ещё даёт AUROC 0.839 (HGB) против 0.997 до (отчёт 12), mask-brain показывает слабую зависимость от фона (9.5).
- **Только 3 seeds для LOPO и один seed для K-fold:** разброс между seeds большой (SD до 0.06 по Macro-F1 у одной модели); небольшие различия (1-3 п.п.) нельзя считать установленными.
- Метрики HD95 в пикселях при пустом предсказании считаются как диагональ (724 px) и раздувают среднее у C.

**Дальнейшие шаги.** (1) Абляции C: λ, заморозка энкодера, гейтинг маски классификатором. (2) Увеличить представление «плоскость × класс» (плоскостно-сбалансированная выборка, специфические аугментации для гипофиза). (3) Калибровка порога на новой плоскости. (4) Внешний набор и разбиение по пациентам, если появятся идентификаторы. (5) Grad-CAM и проверка T2/FLAIR-примесей. (6) Больше seeds для K-fold.

"""
    md = f"""# 13. Результаты leave-one-plane-out (seed 0): совместное обучение против раздельного

> **Предварительно: один seed (0), 30 эпох, один прогон на каждую связку модель × held-out плоскость.** Доверительные интервалы ниже учитывают только случайность тестовой выборки (bootstrap по `group_id`), но **не** разброс от инициализации и порядка батчей. Разницы в несколько сотых Macro-F1 или Dice этим прогоном не доказываются. **Обновление: итог по 3 seeds LOPO и 5 фолдам K-fold дан в разделе 9; он заменяет предварительные выводы разделов 0-8 (seed 0; 2 seeds, 2 фолда).** Разделы 0-7 описывают seed 0 и сохранены как были.

Данные: `outputs\\runs\\<M>_lopo-<плоскость>_0\\` (`metrics.json`, `predictions.csv`, `metrics_maskbrain.json`), код: `src/eda/13_analyze.py` (CPU, read-only на `outputs/runs/`). Модели: A классификатор, B U-Net, C совместная (CE + λ·Dice/BCE по маске, λ=1), один и тот же ResNet34-энкодер, те же аугментации и бюджет (см. `src/README.md`).

## 0. Короткий ответ (по seed 0; итог по двум seeds в разделе 8)

- **Улучшает ли совместное обучение переносимость на невиданную плоскость? Убедительных доказательств нет.** Классификация: C лучше A на coronal (ΔMacro-F1 {fd(CMP['coronal']['C_vs_A_extra']['macro_f1'])}, интервал едва выше нуля) и не отличима на sagittal ({fd(CMP['sagittal']['C_vs_A_extra']['macro_f1'])}), но **хуже на axial** ({fd(CMP['axial']['C_vs_A_extra']['macro_f1'])}). По всем трём плоскостям вместе разница в Macro-F1 {fd(cF)} включает ноль.
- **Сегментацию совместное обучение не улучшает, а ухудшает или не меняет:** ΔDice (C − B) на axial {fd(CMP['axial']['C_vs_B_extra']['dice'])}, на sagittal {fd(CMP['sagittal']['C_vs_B_extra']['dice'])}, на coronal {fd(CMP['coronal']['C_vs_B_extra']['dice'])} (без различия). Вместе: {fd(cD)}.
- **Главная проблема не в выборе модели, а в гипофизе на axial.** Если ни одного axial-снимка в обучении нет, гипофиз узнаётся почти никак (recall A {g('A','axial','recall_pituitary'):.3f}, C {g('C','axial','recall_pituitary'):.3f}); то же самое A при axial в обучении даёт recall {kf.get('recall', float('nan')):.3f} (n={kf.get('n', '?')}). Это не ошибка кода, а настоящий предел переноса между плоскостями. На 82% разрыва Dice между C и B на axial приходится именно на гипофиз.
- **Фон как рабочая подсказка не используется, но остаточная связь с фоном есть:** при обнулении головы все модели отвечают «нет опухоли» (кроме одного снимка в двух axial-прогонах), решения не меняются. AUROC при этом лежит в диапазоне 0.34-0.55, у трёх из шести моделей интервал целиком ниже 0.5. Это слабая зависимость от мелких остатков фона (раздел 6), а не работающее «читерство».

## 1. Проверка протокола: held-out плоскость действительно не участвовала в обучении

{t_leak()}
Проверено утверждениями (`assert`) в `13_analyze.py`: из манифеста и `config.json` заново построены разбиения `make_splits(...)`; в train и val нет ни одного снимка held-out плоскости, test содержит только её, и `group_id` train/val не пересекается с test. Эпоха и порог 95% specificity выбираются на валидации из обучающих плоскостей, поэтому **порог не подогнан под невиданную плоскость** (см. ниже, почему он на неё плохо переносится).

### Проверка «быстрых чисел» из задания

{t_verify()}
Все 12 чисел совпадают с `metrics.json` (до 3 знаков). Pituitary recall на axial: A {g('A','axial','recall_pituitary'):.3f}, C {g('C','axial','recall_pituitary'):.3f}. AUROC в mask-brain: {min(M[f'{m}_{p}']['maskbrain']['test']['auroc_tumor_vs_no_tumor'] for m in 'AC' for p in PLANES):.3f}-{max(M[f'{m}_{p}']['maskbrain']['test']['auroc_tumor_vs_no_tumor'] for m in 'AC' for p in PLANES):.3f}.

## 2. Метрики на held-out плоскости (95% CI: bootstrap по `group_id`, 500 повторов)

{t_metrics()}
Замечания. (а) AUROC «опухоль против нет опухоли» у A и C ≈ 1 на всех плоскостях, то есть ранжирование опухоль/нет работает везде. (б) Порог «95% specificity», выбранный на валидации обученных плоскостей, **не переносится**: достигнутая specificity на невиданной плоскости от {min(g(m,pl,'tumor_spec_at_thr') for m in 'AC' for pl in PLANES):.2f} до {max(g(m,pl,'tumor_spec_at_thr') for m in 'AC' for pl in PLANES):.2f} вместо 0.95. Если пользоваться порогом на новой плоскости, нужна перекалибровка. (в) HD95 у C на axial огромен из-за пустых масок (по определению HD95 пустой маски равен диагонали 724 px).

## 3. Парные сравнения (n=1 seed, предварительно)

Разница считается как «C минус другая модель». Для Macro-F1, Recall, Dice, HD95: bootstrap по `group_id` (2000 повторов, одни и те же группы для обеих моделей). Для HD95 отрицательное число значит, что C лучше. McNemar считается по одному вердикту на снимок. Wilcoxon: по средним на `group_id`. Holm внутри каждого сравнения (семейство из bootstrap + McNemar для C − A; bootstrap + Wilcoxon Dice + Wilcoxon HD95 для C − B). Сверх того по главным метрикам через три плоскости: Holm для Macro-F1 (C − A) axial/coronal/sagittal = {holm['C_vs_A_extra:macro_f1']['axial']:.3f} / {holm['C_vs_A_extra:macro_f1']['coronal']:.3f} / {holm['C_vs_A_extra:macro_f1']['sagittal']:.3f}; для Dice (C − B) = {holm['C_vs_B_extra:dice']['axial']:.3f} / {holm['C_vs_B_extra:dice']['coronal']:.3f} / {holm['C_vs_B_extra:dice']['sagittal']:.3f}. Строка «pooled» объединяет три разных тестовых набора (872 снимка, каждый ровно один раз) и показана как вторичная.

{t_compare()}
Как читать: Macro-F1 на axial у C ниже при **одинаковом числе верных ответов** (McNemar 10 против 9). Причина в том, куда «уходит» гипофиз: A отправляет его почти целиком в менингиому, C делит между менингиомой ({pc_['pred_counts'].get('meningioma', 0)}) и глиомой ({pc_['pred_counts'].get('glioma', 0)}), что обесценивает точность класса «глиома»:

{f1_table()}
## 4. Матрицы ошибок и «обвал» гипофиза на axial

![Матрицы ошибок](figures/13_fig2_confusion.png)

{t_pit()}
- На axial **{pa['pred_counts'].get('meningioma', 0)} из {pa['n']}** гипофизов A называет менингиомой (средняя вероятность менингиомы {pa['mean_p_meningioma']:.2f}); C: {pc_['pred_counts'].get('meningioma', 0)} менингиома, {pc_['pred_counts'].get('glioma', 0)} глиома, {pc_['pred_counts'].get('no_tumor', 0)} «нет опухоли», {pc_['pred_counts'].get('pituitary', 0)} гипофиз.
- В обратную сторону ошибки нет: **ни один** не-гипофиз на axial не назван гипофизом ({PIT['A_axial_predicted_pituitary_from_other']} у A, {PIT['C_axial_predicted_pituitary_from_other']} у C). Модель не путает, она просто не знает, как гипофиз выглядит в этой проекции.
- Эффект зависит от плоскости: recall гипофиза на невиданной плоскости A/C: axial {g('A','axial','recall_pituitary'):.2f}/{g('C','axial','recall_pituitary'):.2f}, sagittal {g('A','sagittal','recall_pituitary'):.2f}/{g('C','sagittal','recall_pituitary'):.2f}, coronal {g('A','coronal','recall_pituitary'):.2f}/{g('C','coronal','recall_pituitary'):.2f}.

**Это не баг, а предел переноса между плоскостями. Доводы:**
1. Тот же код, те же данные, тот же тестовый набор: A из K-fold-прогона (fold 0), где axial в обучении есть, даёт на этих же 122 axial-гипофизах recall **{kf.get('recall', float('nan')):.3f}**. Это делает сквозную ошибку (метки, предобработка, индексация классов) маловероятной.
2. Проверено по манифесту и конфигам: в обучении нет ни одного axial-снимка (раздел 1); при этом обучающих гипофизов 825 (coronal + sagittal), то есть класс не «голодает».
3. Валидация внутри обучающих плоскостей почти идеальна (recall гипофиза на val прогона C-axial {M['C_axial']['val']['recall_pituitary']:.2f}), то есть обучение сошлось; провал возникает только при смене проекции.
4. Размер не объясняет: медианная площадь гипофиза в тесте {PIT['pituitary_area_px_median_by_plane']['axial']:.0f} px на axial, {PIT['pituitary_area_px_median_by_plane']['sagittal']:.0f} на sagittal, {PIT['pituitary_area_px_median_by_plane']['coronal']:.0f} на coronal, а recall на sagittal в {g('A','sagittal','recall_pituitary')/g('A','axial','recall_pituitary'):.0f}-{g('C','sagittal','recall_pituitary')/g('C','axial','recall_pituitary'):.0f} раз выше (A-C).
5. Механизм (гипотеза, не доказана): гипофиз находится у основания черепа; на coronal и sagittal срезах он выглядит как небольшое пятно в седле на фоне характерных соседних структур, на axial в тех же срезах рядом совсем другая анатомия. Модель, никогда не видевшая такой картины, относит пятно к самому близкому из знакомых классов (менингиома, «объёмное образование рядом с костью»).

![Гипофиз: ошибки на axial и обучающие примеры](figures/13_fig3_pituitary_grid.png)

## 5. Сегментация: почему C проваливается на axial (Dice 0.43 против 0.65 у B)

{t_seg_axial()}
![Dice по размеру и доля пустых масок](figures/13_fig4_segmentation.png)

- **Главный источник:** {SEG['axial_gap_share_pituitary']:.0%} суммарной потери Dice (C − B) на axial приходится на гипофиз (ΔDice гипофиза {fd(CMP['axial']['C_vs_B_extra']['dice_pituitary'])}). У B гипофиз на axial обводится прилично (Dice {SEG['B_axial']['by_class']['pituitary']['dice']:.2f}), у C почти половина масок гипофиза пустая ({SEG['C_axial']['by_class']['pituitary']['empty']:.0%}).
- **Пустые предсказания:** у C {SEG['C_axial']['empty_pred_share']:.1%} масок на опухолях пусты против {SEG['B_axial']['empty_pred_share']:.1%} у B. Если исключить пустые, Dice C {SEG['C_axial']['dice_nonempty_only']:.3f}, у B {SEG['B_axial']['dice_nonempty_only']:.3f}: остальной разрыв маленький.
- **Связь с классификатором:** Dice C {SEG['C_axial']['dice_when_cls_correct']:.2f}, когда её классификатор прав, и {SEG['C_axial']['dice_when_cls_wrong']:.2f}, когда он ошибается (на axial ошибаются {SEG['C_axial']['n_cls_wrong']} из {SEG['C_axial']['n_tumor']} опухолей). Гипотеза: в совместной модели обводка опирается на те же признаки, что и тип опухоли; если признаки «гипофиза» не распознаны, обводка тоже «молчит». B без классификации не обязана «узнавать гипофиз», ей достаточно найти пятно. Проверить это напрямую (абляции с другим λ, замороженный энкодер) в этом прогоне нельзя.
- **Размер опухоли:** у C потери растут с уменьшением опухоли (Δ Dice по квартилям размера C − B на axial: {', '.join(f'{SEG["axial_C_minus_B_by_size"][str(q)]:+.2f}' for q in range(4))}, от малых к крупным). Но малые опухоли на axial в основном гипофизы ({pit_q1} из {n_q1} в Q1 и {pit_q2} из {n_q2} в Q2), поэтому размер и класс здесь переплетены.
- **Ложные маски на снимках без опухоли.** Обе сегментационные головы почти всегда рисуют маску на no_tumor, потому что снимков без опухоли в сегментационном обучении нет (m=0):

{t_fm()}
Если маску показывать только когда классификатор не сказал «нет опухоли», у C ложных масок 0%. Но то же получится и у связки A + B (A на no_tumor почти безошибочна: recall no_tumor {', '.join(f'{g("A", pl, "recall_no_tumor"):.3f}' for pl in PLANES)}), то есть это преимущество пайплайна «классификатор, затем маска», а не именно совместного обучения.

## 6. Проверка «читерства по фону» (mask-brain)

Тестовые снимки подаются с обнулённым внутренним объёмом головы, остаётся только фон; порог берётся с чистой валидации. Честный нулевой результат: AUROC около 0.5, Macro-F1 около «всегда нет опухоли» (доля no_tumor в тесте 11-17%).

{t_mb()}
![mask-brain](figures/13_fig5_maskbrain.png)

Как это читать:
- **Решения по фону не принимаются:** все 6 моделей назвали «нет опухоли» на всех снимках, кроме одного снимка в каждом из двух axial-прогонов; Macro-F1 0.05-0.07 это уровень «всегда один класс».
- **Почему AUROC не ровно 0.5.** У {1 - surv['share_with_any_head_px']:.0%} проверенных снимков (каждый 4-й тестовый, n={surv['n_images']}) после обнуления головы в входе не остаётся ничего (все нули), и модель выдаёт один и тот же ответ. У остальных {surv['share_with_any_head_px']:.0%} остаются мелкие обрывки фона (обычно десятки-сотни пикселей из 262 144, изредка тысячи, рисунок ниже). Их доля зависит от класса: глиома {surv['by_label_share_with_head_px']['glioma']:.0%}, менингиома {surv['by_label_share_with_head_px']['meningioma']:.0%}, гипофиз {surv['by_label_share_with_head_px']['pituitary']:.0%}, но no_tumor только {surv['by_label_share_with_head_px']['no_tumor']:.0%}. Значит, остатки сами несут информацию о классе (у «опухолевых» снимков фон шумнее, это тот же отпечаток источника из отчёта 10). Баллы моделей почти постоянны (std {min(res['maskbrain_detail'][f'{m}_{p}']['score_std'] for m in 'AC' for p in PLANES):.4f}-{max(res['maskbrain_detail'][f'{m}_{p}']['score_std'] for m in 'AC' for p in PLANES):.3f}), и AUROC определяется только разницей между «ничего не осталось» и «что-то осталось».
- **AUROC ниже 0.5 (A coronal {mbA_c['test']['auroc_tumor_vs_no_tumor']:.3f} [{mbA_c['test_ci95']['auroc_tumor_vs_no_tumor'][0]:.3f}; {mbA_c['test_ci95']['auroc_tumor_vs_no_tumor'][1]:.3f}], C sagittal {mbC_s['test']['auroc_tumor_vs_no_tumor']:.3f} [{mbC_s['test_ci95']['auroc_tumor_vs_no_tumor'][0]:.3f}; {mbC_s['test_ci95']['auroc_tumor_vs_no_tumor'][1]:.3f}], C coronal 0.461 [0.419; 0.500]):** интервалы лежат ниже 0.5, значит, это не простой шум выборки. Одновременно A sagittal даёт 0.547 [0.508; 0.593] выше 0.5, а оба axial-прогона накрывают 0.5. **Знак эффекта непостоянен**, поэтому единого «направленного ярлыка» нет. Честный вывод: остатки фона слегка сдвигают балл «опухоль» (в трёх прогонах вниз, в одном вверх) и этот сдвиг связан с классом, потому что остатки встречаются у опухолевых снимков заметно чаще. Масштаб малый (средние баллы опухоль / no_tumor различаются на {dmin:.5f}-{dmax:.3f}, std баллов 0.0001-0.051) и **ни одно решение не меняется**. Мы не утверждаем, что связь с фоном равна нулю: она есть, но на уровне решений неэксплуатируема. Почему именно вниз в трёх случаях, мы не знаем (гипотеза: для модели «странные редкие пиксели» ближе к no_tumor, чем к опухоли; не проверялась).

![Что остаётся от снимка после обнуления головы (красным: непустая маска головы пересчитанная на таком снимке)](figures/13_maskbrain_leftovers.png)

## 7. Что это значит и что остаётся открытым

**Ответ.** По этому одному прогону совместное обучение (C) не даёт надёжного выигрыша в переносе между плоскостями:
- классификация: coronal лучше (маргинально), sagittal без различий, axial хуже по Macro-F1 при равной accuracy; в целом по трём плоскостям нет значимой разницы по Macro-F1;
- сегментация: C никогда не лучше B, на axial и sagittal значимо хуже;
- общий предел, который не снимает ни одна из моделей: **гипофиз на плоскости, которой не было в обучении** (axial: recall около 0).

**Открыто.**
1. Seeds 1-2 для LOPO: нужно проверить, что порядок A/C на coronal и sagittal не случаен (разница 0.03-0.04 Macro-F1 может оказаться того же порядка, что и разброс между seeds; без повторов это оценить нельзя).
2. K-fold: насколько C помогает, когда все плоскости есть в обучении (в этом случае слабая «регуляризация» маской может оказаться полезной).
3. Гипотеза про связь обводки и классификации в C (раздел 5) не проверена прямой абляцией.
4. Порог 95% specificity надо калибровать на новой плоскости; для клинического использования это отдельный вопрос.
5. Mask-brain проверяет только входной фон; Grad-CAM на мозговой части ещё не смотрели.
6. Эпоха и порог выбирались на валидации из обучающих плоскостей, тестовые снимки для выбора не использовались.

{sec8}
{sec9}
*Это учебное исследование, а не медицинский прибор.*
"""
    (R / "13_results_lopo.md").write_text(md, encoding="utf-8", newline="\n")

    # ============ HTML fragments for report.html (technical) and report_simple.html
    def uri(name):
        im = Image.open(R / name).convert("RGB")
        if im.width > 1400:
            im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=88, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode(), im.size

    def fig(name, cap):
        u, (w, h) = uri(name)
        return f'<figure><img src="{u}" width="{w}" height="{h}" alt="{cap}"><figcaption>{cap}</figcaption></figure>'

    FIGS = {"![Разности по seeds](figures/13_fig7_seeds_forest.png)": ("13_fig7_seeds_forest.png", "Разности C − A и C − B: кружки отдельные seeds, ромбы среднее по двум seeds с 95% CI."),
            "![Разброс между seeds и разность моделей](figures/13_fig8_seed_variability.png)": ("13_fig8_seed_variability.png", "Разброс между seeds у одной модели рядом с разностью между моделями."),
            "![mask-brain, два seeds](figures/13_fig10_maskbrain_seeds.png)": ("13_fig10_maskbrain_seeds.png", "mask-brain: AUROC опухоль/нет по фону, seeds 0 (круг) и 1 (квадрат)."),
            "![LOPO против K-fold](figures/13_fig9_kfold_vs_lopo.png)": ("13_fig9_kfold_vs_lopo.png", "Разность C − A и C − B при невиданной плоскости (LOPO) и когда все плоскости видны (K-fold)."),
            "![Матрицы ошибок](figures/13_fig2_confusion.png)": ("13_fig2_confusion.png", "Матрицы ошибок A и C на held-out плоскости (в клетках число снимков, цвет доля строки). gl глиома, me менингиома, pi гипофиз, no нет опухоли."),
            "![Гипофиз: ошибки на axial и обучающие примеры](figures/13_fig3_pituitary_grid.png)": ("13_fig3_pituitary_grid.png", "Гипофиз: ошибки на axial и обучающие примеры (красный контур: маска)."),
            "![Dice по размеру и доля пустых масок](figures/13_fig4_segmentation.png)": ("13_fig4_segmentation.png", "Dice по квартилям размера опухоли и доля пустых масок по классам, B и C."),
            "![mask-brain](figures/13_fig5_maskbrain.png)": ("13_fig5_maskbrain.png", "Проверка только по фону: AUROC с 95% CI и доля снимков с остатками фона."),
            "![Что остаётся от снимка после обнуления головы (красным: непустая маска головы пересчитанная на таком снимке)](figures/13_maskbrain_leftovers.png)": ("13_maskbrain_leftovers.png", "Что остаётся от снимка после обнуления головы (красным: остаток, который попал в пересчитанную маску головы; яркость усилена в 8 раз).")}
    FIGS["![LOPO, 3 seeds](figures/13_fig11_final_lopo.png)"] = ("13_fig11_final_lopo.png", "LOPO, 3 seeds: разности C − A и C − B; ромбы среднее, усы 95% CI с учётом разброса seeds, кружки отдельные seeds.")
    FIGS["![K-fold, 5 фолдов](figures/13_fig12_final_kfold.png)"] = ("13_fig12_final_kfold.png", "K-fold, 5 фолдов: разности C − A и C − B; зелёная полоса ±1 п.п.")
    FIGS["![mask-brain, все прогоны](figures/13_fig13_maskbrain_all.png)"] = ("13_fig13_maskbrain_all.png", "mask-brain: AUROC опухоль/нет по фону во всех прогонах A и C.")

    def to_html(text, forest=False):
        text = re.sub(r"(?m)^## ", "### ", text)
        text = re.sub(r"(?m)^(?![-\d]|\s|\|)(.+)\n(?=(?:- |\d+\. ))", r"\1\n\n", text)  # python-markdown needs a blank line before a list
        present = [k for k in FIGS if k in text]
        for k in present:
            text = text.replace(k, "<div>FIGX</div>\n\n" + k)
        if forest:
            text = text.replace("### 3. Парные сравнения (n=1 seed, предварительно)", "### 3. Парные сравнения (n=1 seed, предварительно)\n\n<div>FIGFOREST</div>")
        out_ = markdown.markdown(text, extensions=["tables", "sane_lists"])
        for k in present:
            n, cap = FIGS[k]
            out_ = re.sub(r"<p><img[^>]*" + re.escape(n) + r"[^>]*></p>", "", out_)
            out_ = out_.replace("<div>FIGX</div>", fig(n, cap), 1)
        out_ = out_.replace("<div>FIGFOREST</div>", fig("13_fig1_forest.png", "Разности метрик C − A и C − B с 95% CI по плоскостям (ноль: нет различий)."))
        assert "FIGX" not in out_ and "FIGFOREST" not in out_
        NUM = re.compile(r"^[\d\s.,%/()×–≈≥≤+\-−;±\[\]<>—a-zа-я]*\d[\d\s.,%/()×–≈≥≤+\-−;±\[\]<>—]*$")
        out_ = re.sub(r"<td>(.*?)</td>", lambda m: f'<td class="num">{m[1]}</td>' if NUM.match(re.sub(r"<[^>]+>", "", m[1])) and len(m[1]) < 70 else m[0], out_)
        return out_.replace("<table>", '<div class="tw"><table>').replace("</table>", "</table></div>")

    older_md = md.split("\n", 1)[1].split("## 9. 3 seeds")[0]
    final_md = md.split("## 9. 3 seeds", 1)[1].split("*Это учебное исследование")[0].split("\n", 1)[1]  # drop the H2 line (the fragment has its own)
    body_final = to_html(final_md)
    body_older = to_html(older_md, forest=True)
    tech_html = ('<h2 id="s6">Результаты: совместное обучение против раздельного (3 seeds LOPO + 5-fold K-fold)</h2>\n' + body_final +
                 '\n<details><summary>Промежуточные этапы анализа (seed 0; 2 seeds + 2 фолда): заменены итогом выше, оставлены для прозрачности; пометки «предварительно» в них относятся к тем этапам</summary>\n' + body_older + '\n</details>\n')
    (R / "13_html_tech.html").write_text(tech_html, encoding="utf-8", newline="\n")

    # --- simple (plain Russian)
    ax_, co_, sa_ = (CMP[p] for p in PLANES)
    cgl = [x for x in F["kfold_criteria"] if x["model"] == "C" and "Dice glioma" in x["criterion"]][0]
    simple = f"""
<h2 id="results">Результаты: итог после всех запусков</h2>
<p><b>Главный ответ в одном предложении:</b> учить программу сразу двум заданиям (называть тип опухоли и обводить её) <b>не помогает</b> ей лучше справляться с видом головы, которого она не видела: тип она называет так же хорошо, как программа только с этой задачей, а обводит заметно хуже.</p>
<p>Мы довели обучение до конца: каждую связку повторили три раза (с разной «случайностью» при обучении), а схему «все виды видны» проверили на пяти частях данных. Теперь это уже не предварительная картина.</p>

<h3>Как мы проверяли</h3>
<p>Помните план «учим на двух видах головы, проверяем на третьем»? Сверху, спереди и сбоку по очереди становились «экзаменом», и так три раза подряд. Сравнивали три программы: <b>A</b> только называет тип опухоли, <b>B</b> только обводит её, <b>C</b> учится обоим заданиям сразу. Мы убедились проверкой в программе, что ни одного снимка «экзаменационного» вида в учебной части не было.</p>
{fig("13_fig14_simple_final.png", "Столбики: средняя оценка на виде, которого программа не видела (три запуска). Усы показывают, как сильно оценка прыгает от запуска к запуску. Слева: как верно названы типы (чем больше, тем лучше). Справа: как хорошо обведено пятно (чем больше, тем лучше). Синий (C, оба задания) то же самое или ниже серого и оранжевого.")}

<h3>Что получилось</h3>
<ul>
<li><b>Называть тип.</b> Всё вместе C не лучше A: разница {pl9['C_vs_A']['macro_f1']['mean']:+.3f} по оценке F1 (от {pl9['C_vs_A']['macro_f1']['ci95_hier'][0]:+.2f} до {pl9['C_vs_A']['macro_f1']['ci95_hier'][1]:+.2f}). Спереди в первом запуске было заметное преимущество C, но в двух других оно почти пропало, а сбоку третий запуск показал обратное. Одна и та же программа A при повторном обучении меняет оценку на сопоставимую величину (сбоку от {min(x['macro_f1'] for x in sa9['models']['A']['per_rep']):.2f} до {max(x['macro_f1'] for x in sa9['models']['A']['per_rep']):.2f}).</li>
<li><b>Обводить.</b> C хуже B: сверху на {abs(ax9['C_vs_B']['dice']['mean']):.2f} по Dice, сбоку на {abs(sa9['C_vs_B']['dice']['mean']):.2f}, спереди такая же. Все три запуска дают одно и то же.</li>
<li><b>Требования, которые мы записали до экспериментов.</b> Нужен был прирост хотя бы на 2 процентных пункта по типу или 0.02 по Dice, уверенно выше нуля. Этого нет, гипотеза «совместное обучение помогает переносу» <b>не подтвердилась</b>.</li>
</ul>
<p>Аналогия: ученик, которого одновременно учат математике и физике по одному учебнику. Мы хотели проверить, поможет ли ему это на новом, незнакомом типе задач. Не помогло: на математике он не лучше, а на физике хуже.</p>

<h3>Самое слабое место: опухоль гипофиза «сверху»</h3>
<p>Когда программы никогда не видели вид сверху, опухоль гипофиза на нём почти не узнаётся (верно не более {max(P9[f'{m}_s{sd}']['recall'] for m in 'AC' for sd in (0, 1, 2)):.0%} случаев ни в одном из шести обучений). Её чаще всего называют менингиомой. Но <b>если вид сверху был в учебной части, та же программа узнаёт гипофиз почти всегда</b> ({np.mean(F['pituitary_axial']['kfold_axial_pituitary']['A']):.0%}). Значит, это не поломка: ребёнок, который видел кошку только спереди и сбоку, не узнаёт её на фото сверху.</p>
{fig("13_fig3_pituitary_grid.png", "Две верхние строки: снимки сверху, на которых гипофиз не узнан (красный контур показывает, где он на самом деле). Нижние три: обучающие примеры гипофиза спереди, сбоку и сверху.")}
<p>Из-за этого у совместной программы на виде сверху <b>пустые обводки</b>: в {P9['C_s0']['tumour_empty']:.0%}, {P9['C_s1']['tumour_empty']:.0%} и {P9['C_s2']['tumour_empty']:.0%} случаев (три запуска) она вообще ничего не рисует, а B почти всегда рисует ({P9['B_s0']['tumour_empty']:.0%}, {P9['B_s1']['tumour_empty']:.0%}, {P9['B_s2']['tumour_empty']:.0%}). Именно гипофиз даёт большую часть потери C по сравнению с B на этом виде.</p>

<h3>А если все виды есть в учебной части?</h3>
<p>Тогда проблем нет, и разницы между подходами тоже нет. Оценка называния типа около {np.mean([x['macro_f1'] for x in kfa]):.2f} у обеих программ, обводка около {np.mean([x['dice'] for x in F['kfold_abs']['B']]):.2f} у обеих. Это как ученик, которому на экзамене достались только знакомые задачи: получается одинаково хорошо, как бы его ни учили.</p>
{fig("13_fig12_final_kfold.png", "Разница между совместной программой и отдельной в пяти частях данных, когда все виды видны. Точки отдельные части, зелёная полоса показывает разницу в один процентный пункт: все результаты внутри неё или рядом.")}

<h3>Прошли ли программы «зачёт»?</h3>
<p>Мы заранее записали пороги. Результат на схеме «все виды видны» (пять частей):</p>
<ul>
<li><b>Называть тип</b> (оценка F1 не ниже 0.95, каждый класс не хуже 0.92): <b>выполнено</b> обеими A и C (около 0.98).</li>
<li><b>Отличать опухоль от «нет опухоли»</b> (находить не менее 98% опухолей при 5% ложных тревог): <b>выполнено</b> обеими. Но без внешнего набора снимков это не доказывает клиническую пользу.</li>
<li><b>Обводить</b> (в среднем Dice не ниже 0.80, по каждому типу не ниже 0.75): в среднем <b>выполнено</b> (B {np.mean([x['dice'] for x in F['kfold_abs']['B']]):.2f}, C {np.mean([x['dice'] for x in kfc]):.2f}). По типам: глиома у C {cgl['mean']:.3f}, то есть чуть ниже порога 0.75, <b>не выполнено</b>; у B {bglio['mean']:.3f}, выполнено в среднем, но в одной части данных чуть ниже порога.</li>
<li><b>«Не ухудшить»</b> (C не хуже отдельных программ более чем на один процентный пункт): по средним <b>выполнено</b>.</li>
<li><b>Основная гипотеза</b> (совместное обучение лучше переносится на новый вид): <b>не подтверждена</b>.</li>
</ul>

<h3>Нет ли «шпаргалки по фону»?</h3>
<p>У снимков «без опухоли» был другой фон. Мы убрали из снимков саму голову и оставили только фон, на всех 42 обученных программах. Если бы они жульничали по фону, они бы всё равно угадывали. На деле все они отвечают «нет опухоли» почти на каждый такой снимок, то есть <b>решений по фону нет</b>. Но «угадывающая» оценка не всегда ровно 0.5: у программ A она чуть выше, у программ C чуть ниже, и это повторяется от запуска к запуску. Значит, слабый след фона в программах остаётся (меньше, чем до наших мер, но не нулевой). На ответы он не влияет, но мы не утверждаем, что фон совсем ни при чём.</p>

<h3>Что мы не смогли проверить</h3>
<ul>
<li>У данных нет номеров пациентов, поэтому снимки одного человека могли попасть и в обучение, и в проверку; цифры около 0.98 могут быть слишком хорошими.</li>
<li>Тип снимка (T1 или другой) проверен только выборочно.</li>
<li>Порог «5% ложных тревог» хорошо работает на знакомых видах и плохо переносится на незнакомый.</li>
<li>Почему у совместной программы «пустые» обводки, мы не выяснили (нужен отдельный опыт).</li>
<li>Набор данных один, внешнего нет.</li>
</ul>
<p><b>Что дальше:</b> проверить причину пустых обводок, показать программам больше гипофиза «сверху», настроить порог для нового вида, найти внешний набор. Это учебное исследование, а не медицинский прибор.</p>
"""
    (R / "13_html_simple.html").write_text(simple, encoding="utf-8", newline="\n")
    print("report done")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("stats", "report", "mbex", "seeds", "final"):
        sys.exit(__doc__)
    if sys.argv[1] == "stats":
        stats()
    elif sys.argv[1] == "final":
        final()
    elif sys.argv[1] == "seeds":
        seeds()
    elif sys.argv[1] == "mbex":
        mbex()
    else:
        report()
