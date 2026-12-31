"""Throwaway sanity check for code review: time 20 train batches + 1 val pass for A, B, C on real data_clean."""
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import evaluate as ev  # noqa: E402
from data import MRIDataset, load_manifest, make_splits, worker_init  # noqa: E402
from models import build_model, total_loss  # noqa: E402
from metrics import summarize  # noqa: E402


def bench_model(model_name, df, data_root="data_clean", batch_size=8, img_size=512, workers=4, n_batches=20):
    dev = "cuda"
    tr, va, te, tag = make_splits(df, fold=0, k=5)
    n_epoch = len(tr)
    if model_name == "B":
        tr = tr[tr.mask_path != ""].reset_index(drop=True)
    va_sel = va[va.mask_path != ""].reset_index(drop=True) if model_name == "B" else va

    ds = MRIDataset(tr, data_root, img_size, train=True, flips=False, seed=0)
    sampler = RandomSampler(ds, replacement=True, num_samples=n_epoch) if model_name == "B" else None
    dl = DataLoader(
        ds, batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=workers, drop_last=True, worker_init_fn=worker_init,
        persistent_workers=workers > 0, pin_memory=True,
    )
    total_batches = len(dl)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = build_model(model_name, pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=30 * total_batches, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=True)

    model.train()
    t_start = time.perf_counter()
    t_after_warmup = None
    losses = []
    it = iter(dl)
    for b in range(n_batches + 1):  # 1 warmup + n_batches timed
        x, m, has, y, _ = next(it)
        x, m, has, y = (t.to(dev, non_blocking=True) for t in (x, m, has, y))
        with torch.autocast("cuda", enabled=True):
            cls, seg = model(x)
        loss = total_loss(
            model_name,
            cls.float() if cls is not None else None,
            seg.float() if seg is not None else None,
            y, m, has, 1.0,
        )
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(float(loss.item()))
        if b == 0:
            torch.cuda.synchronize()
            t_after_warmup = time.perf_counter()

    torch.cuda.synchronize()
    t_train_end = time.perf_counter()
    del it, dl

    train_warmup_s = t_after_warmup - t_start
    train_20_s = t_train_end - t_after_warmup
    s_per_batch = train_20_s / n_batches
    est_train_epoch_s = s_per_batch * total_batches

    # Time 1 validation pass (same as train.py line 84)
    t_val0 = time.perf_counter()
    pv = ev.predict(model, va_sel, data_root, model_name, img_size, dev, batch_size, workers, hd=False)
    s_val = summarize(pv)
    t_val_s = time.perf_counter() - t_val0

    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)

    del model, opt, sched, scaler
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "n_train_batches_per_epoch": total_batches,
        "n_val_images": len(va_sel),
        "train_warmup_s": round(train_warmup_s, 2),
        "train_20_batches_s": round(train_20_s, 2),
        "s_per_batch": round(s_per_batch, 4),
        "est_train_epoch_s": round(est_train_epoch_s, 1),
        "val_pass_s": round(t_val_s, 2),
        "est_total_epoch_s": round(est_train_epoch_s + t_val_s, 1),
        "peak_alloc_mb": round(peak_alloc_mb, 1),
        "peak_reserved_mb": round(peak_reserved_mb, 1),
        "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4),
        "val_summary_keys": list(s_val.keys()),
    }


def main():
    out_dir = ROOT / "outputs" / "runs" / "_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_manifest(str(ROOT / "data_clean"))
    results = []
    for m in ("A", "B", "C"):
        print(f"=== Benchmarking model {m} ===", flush=True)
        r = bench_model(m, df, data_root=str(ROOT / "data_clean"))
        print(json.dumps(r, indent=2), flush=True)
        results.append(r)
    with open(out_dir / "sanity_check.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
