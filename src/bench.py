"""Timing on real data: N training batches (+ data-loading-only speed) per model.  python src/bench.py [--n 20] [--workers 4]"""
from pathlib import Path
import argparse
import time

import torch
from torch.utils.data import DataLoader, RandomSampler

import evaluate as ev
from data import MRIDataset, get_reference, load_manifest, make_splits, worker_init
from models import build_model, total_loss
from train import opt_step

ROOT = Path(__file__).resolve().parents[1]  # project root, so defaults work from any folder

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--data", default=str(ROOT / "data_clean"))
a = ap.parse_args()
if __name__ == "__main__":
    df = load_manifest(a.data)
    tr, va, _, _ = make_splits(df, 0)
    ref = get_reference(tr, a.data, str(ROOT / "outputs" / "runs" / "_cache"))
    for name in "ABC":
        t = tr[tr.mask_path != ""].reset_index(drop=True) if name == "B" else tr
        ds = MRIDataset(t, a.data, 512, train=True, ref=ref)
        dl = DataLoader(ds, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, worker_init_fn=worker_init, pin_memory=True, persistent_workers=True)
        model = build_model(name).cuda()
        opt = torch.optim.AdamW(model.parameters(), 3e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=1000)
        scaler = torch.amp.GradScaler()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        t0 = time.time()
        for i, (x, m, has, y, _) in enumerate(dl):
            x, m, has, y = (v.cuda(non_blocking=True) for v in (x, m, has, y))
            with torch.autocast("cuda"):
                cls, seg = model(x)
            loss = total_loss(name, cls.float() if cls is not None else None, seg.float() if seg is not None else None, y, m, has)
            opt_step(scaler, opt, sched, loss)
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
            t0 = time.time()
            if i + 1 == a.n:
                break
        steady = sum(ts[5:]) / (len(ts) - 5)
        n_batch = len(tr) // a.bs
        t1 = time.time()
        vl = ev.make_eval_loader(va.iloc[:200], a.data, 512, a.bs, 2, ref, "cuda")
        ev.predict(model, va.iloc[:200], a.data, name, 512, "cuda", hd=False, ref=ref, loader=vl)
        val_s = (time.time() - t1) * len(va) / 200
        print(f"{name}: first batch {ts[0]:.1f}s, steady {steady:.3f}s/batch -> train {steady * n_batch:.0f}s/epoch, "
              f"val ~{val_s:.0f}s (incl. worker spawn), peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB", flush=True)
        del dl, vl, model
