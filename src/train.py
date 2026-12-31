"""Train model A (classifier) / B (U-Net) / C (multi-task) with identical encoder, augmentations and budget.

  python src/train.py --model C --fold 0 --seed 0
  python src/train.py --model C --planes axial coronal --seed 0      # LOPO: train on two planes, test on the third
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler

import evaluate as ev
from data import MRIDataset, get_reference, load_manifest, make_splits, worker_init
from models import build_model, total_loss
from metrics import summarize

ROOT = Path(__file__).resolve().parents[1]  # project root, so defaults work from any folder


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["A", "B", "C"])
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--planes", nargs="+", help="train planes (LOPO); the other plane(s) form the test set")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8, help="fits 6 GB at 512 with AMP; lower for bigger sizes")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--lam", type=float, default=1.0, help="seg loss weight (model C)")
    p.add_argument("--flips", action="store_true", help="enable horizontal flips (off by default)")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data", default=str(ROOT / "data_clean"))
    p.add_argument("--out", default=str(ROOT / "outputs" / "runs"))
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--resume", action="store_true", help="continue from <run>/last.pt if it exists")
    p.add_argument("--force", action="store_true", help="retrain even if metrics.json already exists")
    return p.parse_args(argv)


def opt_step(scaler, opt, sched, loss):
    """Backward + optimizer step; the LR schedule advances only if AMP did not skip the step (inf/nan grads)."""
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    before = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    stepped = scaler.get_scale() >= before  # a skipped step makes the scaler shrink its scale
    if stepped:
        sched.step()
    return stepped


def save_atomic(obj, path):
    torch.save(obj, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def main(argv=None):
    a = get_args(argv)
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_manifest(a.data)
    tr, va, te, tag = make_splits(df, a.fold, 5, a.planes)
    run = Path(a.out) / f"{a.model}_{tag}_{a.seed}"
    if (run / "metrics.json").exists() and not a.force:
        print(f"skip {run}: metrics.json exists", flush=True)
        with open(run / "metrics.json") as f:
            return json.load(f), run
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "config.json", "w") as f:
        json.dump({**vars(a), "train_planes": a.planes, "tag": tag, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}, f, indent=2)
    ref = get_reference(tr, a.data, Path(a.out) / "_cache")  # reference CDF from this run's TRAIN images only
    np.save(run / "ref_cdf.npy", ref)

    n_epoch = len(tr)  # budget = images per epoch of the full table, for every model
    if a.model == "B":  # tumor images only, resampled so B sees as many samples per epoch as A and C
        tr = tr[tr.mask_path != ""].reset_index(drop=True)
    va_sel = va[va.mask_path != ""].reset_index(drop=True) if a.model == "B" else va  # epoch selection set
    ds = MRIDataset(tr, a.data, a.img_size, train=True, flips=a.flips, seed=a.seed, ref=ref)
    sampler = RandomSampler(ds, replacement=True, num_samples=n_epoch) if a.model == "B" else None
    dl = DataLoader(ds, a.batch_size, shuffle=sampler is None, sampler=sampler, num_workers=a.workers, drop_last=True,
                    worker_init_fn=worker_init, persistent_workers=a.workers > 0, pin_memory=dev == "cuda")
    vw = min(a.workers, 2)  # validation loader is built once and kept alive across epochs
    va_dl = ev.make_eval_loader(va_sel, a.data, a.img_size, a.batch_size, vw, ref, dev, persistent=True)

    model = build_model(a.model, not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.1)
    use_amp = dev == "cuda" and not a.no_amp
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best, log, start = -1.0, [], 0
    if a.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"]), scaler.load_state_dict(ck["scaler"])
        best, log, start = ck["best"], ck["log"], ck["epoch"] + 1
        print(f"resumed {run} at epoch {start}", flush=True)
    for ep in range(start, a.epochs):
        model.train()
        t0, tot, n_ok = time.time(), 0.0, 0
        for x, m, has, y, _ in dl:
            x, m, has, y = (t.to(dev, non_blocking=True) for t in (x, m, has, y))
            with torch.autocast("cuda", enabled=use_amp):
                cls, seg = model(x)
            loss = total_loss(a.model, cls.float() if cls is not None else None, seg.float() if seg is not None else None, y, m, has, a.lam)
            if not torch.isfinite(loss):  # never backprop a non-finite loss
                opt.zero_grad(set_to_none=True)
                continue
            opt_step(scaler, opt, sched, loss)
            tot, n_ok = tot + loss.item(), n_ok + 1
        pv = ev.predict(model, va_sel, a.data, a.model, a.img_size, dev, a.batch_size, hd=False, ref=ref, loader=va_dl)
        s = summarize(pv)
        score = {"A": s.get("macro_f1"), "B": s.get("dice"), "C": ((s.get("macro_f1", 0) + s.get("dice", 0)) / 2)}[a.model]
        score = float("nan") if score is None else float(score)
        log.append({"epoch": ep, "loss": tot / max(n_ok, 1), "val_score": score, **s})
        print(f"ep {ep} loss {tot / max(n_ok, 1):.4f} val {score:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if np.isfinite(score) and score > best:
            best = score
            save_atomic(model.state_dict(), run / "best.pt")
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                     "epoch": ep, "best": best, "log": log}, run / "last.pt")
    with open(run / "train_log.json", "w") as f:
        json.dump(log, f, indent=1)
    del dl, va_dl
    if not (run / "best.pt").exists():  # every validation score was non-finite: fall back to the last weights
        print("WARNING: no finite validation score, using last weights as best.pt", flush=True)
        save_atomic(model.state_dict(), run / "best.pt")

    model.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    pv = ev.predict(model, va, a.data, a.model, a.img_size, dev, a.batch_size, a.workers, ref=ref).assign(eval_split="val")
    pt = ev.predict(model, te, a.data, a.model, a.img_size, dev, a.batch_size, a.workers, ref=ref).assign(eval_split="test")
    pd.concat([pv, pt]).to_csv(run / "predictions.csv", index=False)
    return ev.write_metrics(run, pv, pt, a.n_boot), run


if __name__ == "__main__":
    main()
