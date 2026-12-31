import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import dice_iou, hd95, holm, sens_spec_at, threshold_at_spec  # noqa: E402


def sq(r0, r1, c0, c1, n=20):
    m = np.zeros((n, n), bool)
    m[r0:r1, c0:c1] = True
    return m


def test_dice_iou():
    a, b = sq(0, 4, 0, 4), sq(0, 4, 2, 6)  # 16 px each, overlap 8
    d, i = dice_iou(a, b)
    assert np.isclose(d, 0.5) and np.isclose(i, 8 / 24)
    assert dice_iou(a, a) == (1.0, 1.0)
    assert dice_iou(np.zeros_like(a), a)[0] == 0.0


def test_hd95():
    a = sq(5, 10, 5, 10)
    assert hd95(a, a) == 0.0
    # same square shifted 3 px right: every boundary point is within 3 px of the other surface
    assert 0 < hd95(a, sq(5, 10, 8, 13)) <= 4
    assert np.isclose(hd95(np.zeros_like(a), a), np.hypot(20, 20))  # empty prediction -> diagonal


def test_sensitivity_at_specificity():
    neg = np.linspace(0, 0.5, 20)             # 20 no_tumor scores
    pos = np.array([0.1] * 2 + [0.9] * 8)      # 10 tumors, 2 of them buried among negatives
    y = np.r_[np.zeros(20), np.ones(10)]
    s = np.r_[neg, pos]
    t = threshold_at_spec(y, s, 0.95)
    sens, spec = sens_spec_at(y, s, t)
    assert spec >= 0.95
    assert np.isclose(sens, 0.8)


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_threshold_without_negatives_is_nan():
    assert np.isnan(threshold_at_spec(np.ones(4), np.arange(4.0)))
