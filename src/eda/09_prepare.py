"""Build data_clean/ from archive.zip (read in memory). Run from the project root: python -I src/eda/09_prepare.py"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]  # project root; paths work from any folder
FIG = ROOT / "outputs" / "figures"
import hashlib, io, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageFilter, ImageOps

OUT = ROOT / "data_clean"
S = 512
PLANE = {"ax": "axial", "co": "coronal", "sa": "sagittal"}
LABEL = {"gl": "glioma", "me": "meningioma", "pi": "pituitary", "no": "no_tumor"}
CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
EXCLUDE_SEQ = {"CT", "FLAIR", "T2", "unclear"}

z = zipfile.ZipFile(ROOT / "archive.zip")
names = sorted(n for n in z.namelist() if n.startswith("brisc2025/classification_task/") and n.endswith(".jpg"))
meta = []
for n in names:
    p = n.split("/")
    b = p[-1][:-4].split("_")
    meta.append(dict(filename=p[-1][:-4] + ".png", stem=p[-1][:-4], jpg=p[-1], split=p[2], label=p[3], plane=PLANE[b[4]], zpath=n))
df = pd.DataFrame(meta)
assert len(df) == 6000 and (df.label == df.stem.str.split("_").str[3].map(LABEL)).all()
by_jpg = df.set_index("jpg")

# ---------- exclusions
pairs = pd.read_csv(ROOT / "outputs" / "02_leakage_pairs.csv")
pairs = pairs[(pairs.task_a == "classification_task") & (pairs.task_b == "classification_task")].copy()
pairs["a"] = pairs.path_a.str.rsplit("/", n=1).str[1]
pairs["b"] = pairs.path_b.str.rsplit("/", n=1).str[1]
same = (pairs.thumb_corr >= 0.99) | pairs.pixels_equal | pairs.md5_equal
excl = {}  # jpg -> reason

for r in pairs[same & pairs.cross_split].itertuples():
    t = r.a if r.split_a == "test" else r.b
    excl[t] = "test image is a same-slice copy of a train image"

def components(edges, nodes):
    parent = {n: n for n in nodes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        parent[find(a)] = find(b)
    comp = {}
    for n in sorted(nodes):
        comp.setdefault(find(n), []).append(n)
    return list(comp.values())

tt = pairs[same & (pairs.split_a == "test") & (pairs.split_b == "test")]
for grp in components(zip(tt.a, tt.b), set(tt.a) | set(tt.b)):
    alive = [n for n in grp if n not in excl]
    for n in alive[1:]:  # keep the first (by name) not already dropped
        excl[n] = "duplicate inside test (kept one copy)"

seq = pd.read_csv(ROOT / "outputs" / "08_sequence_labels.csv").set_index("filename")
for r in seq[(seq["class"] == "no_tumor") & seq.label.isin(EXCLUDE_SEQ)].itertuples():
    excl.setdefault(r.Index, f"not T1: sequence check says {r.label}")
excl.setdefault("brisc2025_train_01395_me_ax_t1.jpg", "not T1: FLAIR found in tumor spot check")

excluded = pd.DataFrame([dict(filename=j[:-4] + ".png", split=by_jpg.loc[j, "split"], label=by_jpg.loc[j, "label"], reason=r) for j, r in sorted(excl.items())])
keep = df[~df.jpg.isin(excl)].copy()

# ---------- group ids: patient proxy
grp_edges = pairs[((pairs.phash_dist <= 8) & (pairs.thumb_corr >= 0.95)) | pairs.md5_equal | pairs.pixels_equal]
gid = {}
for split, tag in (("train", "tr"), ("test", "te")):
    nodes = set(df.jpg[df.split == split])
    e = grp_edges[(grp_edges.split_a == split) & (grp_edges.split_b == split)]
    comps = sorted(components(zip(e.a, e.b), nodes), key=lambda c: c[0])
    for k, c in enumerate(comps):
        for n in c:
            gid[n] = f"{tag}{k:04d}"
keep["group_id"] = keep.jpg.map(gid)

# ---------- image/mask processing
def head_box(g):
    a = np.asarray(g.filter(ImageFilter.GaussianBlur(2)), np.float32)
    thr = max(10.0, 0.06 * np.percentile(a, 99.5))
    ys, xs = np.nonzero(a > thr)
    if len(ys) < 0.01 * a.size:  # shortcut: no usable head found, keep the whole frame
        return 0, 0, a.shape[1], a.shape[0]
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1

def square(im, box, fill=0):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    side = max(w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx, sy = round(cx - side / 2), round(cy - side / 2)
    canvas = Image.new("L", (side, side), fill)
    canvas.paste(im.crop((max(sx, 0), max(sy, 0), min(sx + side, im.width), min(sy + side, im.height))),
                 (max(-sx, 0), max(-sy, 0)))  # zero padding where the square leaves the frame
    return canvas

PNG = dict(format="PNG", compress_level=6)
for sp in ("train", "test"):
    (OUT / sp / "images").mkdir(parents=True, exist_ok=True)
    (OUT / sp / "masks").mkdir(parents=True, exist_ok=True)

rows = []
for r in keep.itertuples():
    im = Image.open(io.BytesIO(z.read(r.zpath)))
    ow, oh = im.size
    g = ImageOps.exif_transpose(im).convert("L")
    mask = None
    if r.label != "no_tumor":
        mp = f"brisc2025/segmentation_task/{r.split}/masks/{r.stem}.png"
        m = Image.open(io.BytesIO(z.read(mp))).convert("L")
        assert m.size == g.size
        mask = m.point(lambda v: 255 if v >= 128 else 0)  # binarize BEFORE geometry
    x0, y0, x1, y1 = head_box(g)
    if mask is not None:  # never cut the tumor
        mb = mask.getbbox()
        x0, y0, x1, y1 = min(x0, mb[0]), min(y0, mb[1]), max(x1, mb[2]), max(y1, mb[3])
    mg = round(0.04 * max(x1 - x0, y1 - y0))
    box = (x0 - mg, y0 - mg, x1 + mg, y1 + mg)
    sq = square(g, box)
    sq.resize((S, S), Image.BILINEAR).save(OUT / r.split / "images" / r.filename, **PNG)
    mpath = ""
    if mask is not None:
        square(mask, box).resize((S, S), Image.NEAREST).save(OUT / r.split / "masks" / r.filename, **PNG)
        mpath = f"{r.split}/masks/{r.filename}"
    if r.label == "no_tumor":
        sc = seq.loc[r.jpg, "label"]
    else:
        sc = "spot_T1" if r.jpg in seq.index else "unchecked"
    rows.append(dict(filename=r.filename, split=r.split, label=r.label, plane=r.plane, image_path=f"{r.split}/images/{r.filename}",
                     mask_path=mpath, group_id=r.group_id, orig_width=ow, orig_height=oh, sequence_check=sc))

man = pd.DataFrame(rows, columns="filename,split,label,plane,image_path,mask_path,group_id,orig_width,orig_height,sequence_check".split(","))
man.to_csv(OUT / "manifest_clean.csv", index=False)
excluded.to_csv(OUT / "excluded.csv", index=False)

# ---------- self-checks
md5 = {}
for r in man.itertuples():
    p = OUT / r.image_path
    with Image.open(p) as im:
        assert im.size == (S, S) and im.mode == "L", p
        assert not im.getexif() and not {"exif", "icc_profile"} & set(im.info), p
    md5[r.filename] = hashlib.md5(p.read_bytes()).hexdigest()
    if r.label == "no_tumor":
        assert r.mask_path == "" or pd.isna(r.mask_path)
    else:
        with Image.open(OUT / r.mask_path) as m:
            assert m.size == (S, S) and m.mode == "L"
            u = np.unique(np.asarray(m))
            assert set(u) <= {0, 255} and 255 in u, (r.mask_path, u)
assert not set(man.filename) & set(excluded.filename)
assert not {f.name for f in OUT.glob("*/*/*.png")} & set(excluded.filename)
assert len(list(OUT.glob("*/images/*.png"))) == len(man) and len(list(OUT.glob("*/masks/*.png"))) == (man.label != "no_tumor").sum()
trh = {md5[f] for f in man.filename[man.split == "train"]}
dup = [f for f in man.filename[man.split == "test"] if md5[f] in trh]
assert not dup, dup
assert list(man.columns) == "filename,split,label,plane,image_path,mask_path,group_id,orig_width,orig_height,sequence_check".split(",")
assert len(man) + len(excluded) == 6000
print("ALL SELF-CHECKS PASSED")

def table(d):
    return d.groupby(["split", "label", "plane"]).size().unstack("plane", fill_value=0).reindex(columns=list(PLANE.values()))
before, after = table(df), table(man)
print("BEFORE\n", before, "\nAFTER\n", after, sep="")
print(excluded.groupby(["split", "label", "reason"]).size())
print("excluded", len(excluded), "kept", len(man), man.groupby("split").size().to_dict())
for sp in ("train", "test"):
    g = man[man.split == sp].group_id
    print(sp, "groups", g.nunique(), "largest", g.value_counts().max(), "singletons", (g.value_counts() == 1).sum())
print(man.sequence_check.value_counts().to_dict())
