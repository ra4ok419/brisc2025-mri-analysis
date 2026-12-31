"""Hash every image (not masks) in archive.zip, in memory. Cache -> <out.pkl>."""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]  # project root; paths work from any folder
FIG = ROOT / "outputs" / "figures"
import hashlib, io, sys, zipfile
import imagehash, numpy as np, pandas as pd
from PIL import Image

rows, thumbs = [], []
with zipfile.ZipFile(ROOT / "archive.zip") as z:
    for n in sorted(z.namelist()):
        p = n.split("/")
        if n.endswith("/") or "masks" in p or not n.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        task, split = p[1], p[2]
        code = p[-1].rsplit(".", 1)[0].split("_")[3]
        label = p[3] if task == "classification_task" else {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no_tumor"}[code]
        b = z.read(n)
        im = Image.open(io.BytesIO(b))
        g = im.convert("L")
        h = int(str(imagehash.phash(im)), 16)
        rows.append((n, task, split, p[-1], label, code, hashlib.md5(b).hexdigest(),
                     hashlib.md5(repr(g.size).encode() + g.tobytes()).hexdigest(), h, im.width, im.height, im.mode))
        thumbs.append(np.asarray(g.resize((64, 64), Image.BILINEAR), dtype=np.float32).ravel())
df = pd.DataFrame(rows, columns="path task split name label code md5 pixmd5 phash w h mode".split())
pd.to_pickle((df, np.stack(thumbs)), sys.argv[1])
print(df.groupby(["task", "split", "label"]).size())
print("label/code mismatches:", sum({"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no_tumor"}[c] != l for c, l in zip(df.code, df.label)))
