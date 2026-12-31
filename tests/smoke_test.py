"""End-to-end smoke test on a tiny synthetic dataset (temp folder, never data_clean): 1 epoch of A, B, C on GPU
plus --compare. Run: .venv\\Scripts\\python tests\\smoke_test.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate as ev  # noqa: E402
import train  # noqa: E402

CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
PLANES = ["axial", "coronal", "sagittal"]


def make_dataset(root, n_per=(8, 8, 8, 8)):  # per class per plane would be 3x; keep tiny
    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True), (root / "masks").mkdir()
    rows, g = [], 0
    yy, xx = np.mgrid[:512, :512]
    for split, mult in (("train", 2), ("test", 1)):
        for ci, c in enumerate(CLASSES):
            for pl in PLANES:
                for k in range(n_per[ci] // 4 * mult):
                    head = ((yy - 256) ** 2 + (xx - 256) ** 2 < 200**2)
                    img = (head * rng.integers(60, 120, (512, 512))).astype(np.uint8)
                    name = f"{split}_{c}_{pl}_{k}.png"
                    mp = ""
                    if c != "no_tumor":
                        cy, cx = rng.integers(180, 330, 2)
                        m = ((yy - cy) ** 2 + (xx - cx) ** 2 < 30**2)
                        img[m] = 220
                        Image.fromarray((m * 255).astype(np.uint8)).save(root / "masks" / name)
                        mp = f"masks/{name}"
                    Image.fromarray(img).save(root / "images" / name)
                    rows.append(dict(filename=name, split=split, label=c, plane=pl, image_path=f"images/{name}", mask_path=mp,
                                     group_id=f"g{g}", orig_width=512, orig_height=512, sequence_check="ok"))
                    g += 1
    pd.DataFrame(rows).to_csv(root / "manifest_clean.csv", index=False)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "data", Path(tmp) / "runs"
        make_dataset(root)
        common = ["--data", str(root), "--out", str(out), "--epochs", "1", "--workers", "0", "--n-boot", "20",
                  "--batch-size", "4", "--no-pretrained"]
        for m in "ABC":
            metrics, run = train.main(["--model", m, "--fold", "0", *common])
            print(m, json.dumps({k: round(v, 3) for k, v in metrics["test"].items() if isinstance(v, float)}))
            assert (run / "best.pt").exists() and (run / "predictions.csv").exists()
        # LOPO path + re-evaluation from checkpoint + compare
        train.main(["--model", "C", "--planes", "axial", "coronal", *common])
        ev.evaluate_run(out / "C_f0_0", root, 20, workers=0)
        for m in "ABC":
            r = ev.mask_brain_check(out / f"{m}_f0_0", root, 20, workers=0)
            assert (out / f"{m}_f0_0" / "metrics_maskbrain.json").exists()
        t_before = (out / "A_f0_0" / "last.pt").stat().st_mtime_ns
        train.main(["--model", "A", "--fold", "0", *common])  # finished run: must be skipped, not retrained
        assert (out / "A_f0_0" / "last.pt").stat().st_mtime_ns == t_before
        # resume: crash during epoch 1 validation (after last.pt of epoch 0 was written), then --resume with identical args
        ep2, real, calls = [x if x != "1" else "2" for x in common], ev.predict, []

        def crashing(*a, **k):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("simulated crash")
            return real(*a, **k)
        ev.predict = crashing
        try:
            train.main(["--model", "A", "--fold", "1", *ep2])
            raise AssertionError("crash expected")
        except RuntimeError:
            pass
        ev.predict = real
        train.main(["--model", "A", "--fold", "1", "--resume", *ep2])
        assert len(json.load(open(out / "A_f1_0" / "train_log.json"))) == 2
        for m in "AB":
            r = ev.compare([out / "A_f0_0"], [out / "C_f0_0"]) if m == "A" else ev.compare([out / "B_f0_0"], [out / "C_f0_0"])
            print("compare vs C", m, json.dumps(r)[:300])
    print("SMOKE OK")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU smoke test: needs CUDA")
def test_smoke_cuda():
    main()


if __name__ == "__main__":
    main()
