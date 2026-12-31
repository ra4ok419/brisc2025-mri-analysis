import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import QS, augment, head_mask, preprocess_array  # noqa: E402


def fake_head(seed=0, n=512):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n]
    inside = (yy - n / 2) ** 2 + (xx - n / 2) ** 2 < 180**2
    img = (inside * rng.integers(60, 200, (n, n))).astype(np.uint8)
    img[np.abs(yy - 100) < 3] = np.maximum(img[np.abs(yy - 100) < 3], 3)  # faint structure in the air
    return img + rng.integers(0, 3, (n, n)).astype(np.uint8)  # exterior noise


def test_deterministic_and_zero_outside():
    img = fake_head()
    ref = np.sort(np.random.default_rng(1).normal(size=len(QS))).astype(np.float32)
    a, b = preprocess_array(img, ref), preprocess_array(img.copy(), ref)
    assert np.array_equal(a, b) and a.dtype == np.float32
    m = head_mask(img)
    assert (a[~m] == 0).all() and (a[m] != 0).mean() > 0.9
    assert 0.0 < m.mean() < 0.6


def test_normalisation_uses_head_pixels_only():
    img = fake_head()
    a = preprocess_array(img)  # no reference: pure clip + z-score over head pixels
    v = a[head_mask(img)]
    assert abs(v.mean()) < 1e-3 and abs(v.std() - 1) < 1e-2


def test_quantile_matching_hits_reference():
    img = fake_head()
    ref = np.linspace(-2, 3, len(QS)).astype(np.float32)
    v = preprocess_array(img, ref)[head_mask(img)]
    assert v.min() >= -2 - 1e-4 and v.max() <= 3 + 1e-4
    assert abs(np.median(v) - 0.5) < 0.3


def test_augment_keeps_geometry_contract():
    img = fake_head()
    mask = (img > 150).astype(np.uint8)
    x, m = augment(img, mask, np.random.default_rng(3))
    assert x.shape == img.shape and x.dtype == np.uint8 and set(np.unique(m)) <= {0, 1}
    out = preprocess_array(x)  # whatever the augmentation did, outside the head is still hard zero
    assert (out[~head_mask(x)] == 0).all()


def test_blank_interior_is_all_zero():
    img = fake_head()
    assert not preprocess_array(np.where(head_mask(img), 0, img).astype(np.uint8)).any()


def test_scheduler_guard_cpu_stepped():
    from train import opt_step
    net = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(net.parameters(), 0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=10)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    assert opt_step(scaler, opt, sched, net(torch.ones(1, 2)).sum()) is True
    assert sched.last_epoch == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GradScaler needs CUDA")
def test_scheduler_not_stepped_when_amp_skips():
    from train import opt_step
    net = torch.nn.Linear(2, 1).cuda()
    opt = torch.optim.SGD(net.parameters(), 0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=10)
    scaler = torch.amp.GradScaler("cuda")
    w = net.weight.detach().clone()
    assert opt_step(scaler, opt, sched, net(torch.ones(1, 2, device="cuda")).sum() * float("inf")) is False
    assert sched.last_epoch == 0 and torch.equal(w, net.weight.detach())  # no LR step, no weight update
    assert opt_step(scaler, opt, sched, net(torch.ones(1, 2, device="cuda")).sum()) is True
    assert sched.last_epoch == 1
