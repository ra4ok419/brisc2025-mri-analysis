"""Duplicate / leakage analysis. Run 02_hash.py <cache.pkl> first, then: python -I 02_leakage.py <cache.pkl>.
Reads archive.zip in memory, writes 02_leakage_pairs.csv, 02_leakage_examples.png, and prints the numbers."""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]  # project root; paths work from any folder
FIG = ROOT / "outputs" / "figures"
import hashlib, io, sys, zipfile
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

df, T = pd.read_pickle(sys.argv[1])
H = df.phash.to_numpy(np.uint64)
T = T - T.mean(1, keepdims=True)
T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9   # dot product = Pearson correlation of 64x64 grey thumbnails
CORR = 0.99   # calibrated by eye: >= 0.99 was the same slice (re-encode/rescale/shift) in every sampled pair
N = len(df)
task, split, label, name = (df[c].to_numpy() for c in ("task", "split", "label", "name"))
md5, pix = df.md5.to_numpy(), df.pixmd5.to_numpy()

# all-pairs, vectorised in chunks (exhaustive, so no BK-tree needed)
pc = np.array([bin(i).count("1") for i in range(256)], np.uint8)
out = []
for s in range(0, N, 500):
    d = pc[(H[s:s + 500, None] ^ H[None, :]).view(np.uint8)].reshape(-1, N, 8).sum(2)
    c = T[s:s + 500] @ T.T
    a, b = np.nonzero((d <= 8) | (c >= CORR) | (md5[s:s + 500, None] == md5[None, :]))
    k = a + s < b
    out.append(np.rec.fromarrays([a[k] + s, b[k], d[a[k], b[k]], c[a[k], b[k]]], names="i,j,d,c"))
p = pd.DataFrame(np.concatenate(out))
assert all(bin(int(H[r.i]) ^ int(H[r.j])).count("1") == r.d for r in p.sample(200, random_state=0).itertuples())
i, j = p.i.to_numpy(), p.j.to_numpy()
p["md5eq"], p["pixeq"] = md5[i] == md5[j], pix[i] == pix[j]
p["same_task"], p["cross_split"], p["cross_label"] = task[i] == task[j], split[i] != split[j], label[i] != label[j]
p = p[p.same_task | (name[i] != name[j])]   # drop the trivial cls<->seg copy of one file
i, j = p.i.to_numpy(), p.j.to_numpy()

def q(msg, m):
    a, b = p.i[m].to_numpy(), p.j[m].to_numpy()
    both = np.concatenate([a, b])
    u = np.unique(both)
    print(f"{msg}: pairs={int(m.sum())} files={len(u)} test_files={(split[u] == 'test').sum()} train_files={(split[u] == 'train').sum()}")

for t in ("classification_task", "segmentation_task"):
    n = df[task == t]
    print("\n=====", t, len(n), n.split.value_counts().to_dict())
    base = p.same_task & (task[p.i] == t)
    scopes = {"within train": base & (split[p.i] == "train") & (split[p.j] == "train"),
              "within test": base & (split[p.i] == "test") & (split[p.j] == "test"),
              "train-test": base & p.cross_split}
    for s, m in scopes.items():
        for crit, c in (("md5", p.md5eq), ("decoded-pixel", p.pixeq), ("phash<=4", p.d <= 4), ("phash<=8", p.d <= 8),
                        ("phash<=4 & corr>=.99", (p.d <= 4) & (p.c >= CORR)), ("phash<=8 & corr>=.99", (p.d <= 8) & (p.c >= CORR)),
                        ("corr>=.99 (any phash)", p.c >= CORR), ("phash<=8 & .95<=corr<.99", (p.d <= 8) & (p.c >= .95) & (p.c < CORR))):
            q(f"[{s}] {crit}", m & c)
    for s in ("train", "test"):
        g = n[n.split == s].groupby("md5").size()
        print(f"md5 groups {s}: groups={(g > 1).sum()} redundant_files={(g - 1).sum()} max_group={g.max()}")
    for crit, c in (("md5", p.md5eq), ("pixel", p.pixeq), ("phash<=4", p.d <= 4), ("phash<=8", p.d <= 8),
                    ("phash<=8 & corr>=.95", (p.d <= 8) & (p.c >= .95)), ("phash<=8 & corr>=.99", (p.d <= 8) & (p.c >= CORR)),
                    ("corr>=.99", p.c >= CORR)):
        m = base & p.cross_label & c
        q(f"CROSS-LABEL {crit} (all)", m)
        q(f"CROSS-LABEL {crit} (train-test)", m & p.cross_split)
    # test images that have a train twin
    for crit, c in (("md5", p.md5eq), ("pixel", p.pixeq), ("phash<=4", p.d <= 4), ("phash<=8", p.d <= 8),
                    ("corr>=.99", p.c >= CORR), ("corr>=.95 & phash<=8, or corr>=.99", ((p.c >= .95) & (p.d <= 8)) | (p.c >= CORR))):
        m = scopes["train-test"] & c
        hit = np.unique(np.where(split[p.i[m]] == "test", p.i[m], p.j[m]))
        tot = df[(task == t) & (split == "test")].label.value_counts()
        print(f"TEST images with train twin, {crit}: {len(hit)}/{(n.split == 'test').sum()}",
              {k: f"{v}/{tot[k]}" for k, v in df.label.iloc[hit].value_counts().items()})

print("\n===== classification vs segmentation")
C, S = df[task == "classification_task"], df[task == "segmentation_task"]
print("unique names cls", C.name.nunique(), "seg", S.name.nunique(), "unique md5 cls", C.md5.nunique(), "seg", S.md5.nunique())
m = C.merge(S, on="name", suffixes=("_c", "_s"))
print("shared filenames", len(m), "same md5", (m.md5_c == m.md5_s).sum(), "diff split", (m.split_c != m.split_s).sum(), "diff label", (m.label_c != m.label_s).sum())
print("seg names not in cls", (~S.name.isin(C.name)).sum(), "cls names not in seg", (~C.name.isin(S.name)).sum(), C[~C.name.isin(S.name)].label.value_counts().to_dict())
print("seg files whose md5 is in cls", S.md5.isin(C.md5).sum(), "cls files whose md5 is in seg", C.md5.isin(S.md5).sum(), "shared md5 values", len(set(C.md5) & set(S.md5)))
for a, b in (("test", "train"), ("train", "test")):
    s, c = S[S.split == a], C[C.split == b]
    print(f"seg {a} in cls {b}: by name {s.name.isin(c.name).sum()}, by md5 {s.md5.isin(c.md5).sum()}")
    for crit, mask in (("phash<=4", p.d <= 4), ("phash<=8", p.d <= 8), ("corr>=.99", p.c >= CORR)):
        x = p[mask & ~p.same_task & p.cross_split]
        ii, jj = x.i.to_numpy(), x.j.to_numpy()
        seg = np.where(task[ii] == "segmentation_task", ii, jj)
        print(f"   seg {a} with twin in cls {b} (different filename) {crit}: {len(np.unique(seg[split[seg] == a]))}")

# manifest integrity
with zipfile.ZipFile(ROOT / "archive.zip") as z:
    man = pd.read_csv(io.BytesIO(z.read("brisc2025/manifest.csv")))
    sha = {"brisc2025/" + r.replace("\\", "/"): s for r, s in zip(man.relative_path, man.sha256)}
    bad = sum(sha.get(f) != hashlib.sha256(z.read(f)).hexdigest() for f in df.path)
    print("\nmanifest columns:", list(man.columns), "\nimages with missing/wrong sha256 in manifest:", bad)

    cols = ["path", "task", "split", "label"]
    csv = pd.concat([df[cols].iloc[p.i].add_suffix("_a").reset_index(drop=True),
                     df[cols].iloc[p.j].add_suffix("_b").reset_index(drop=True),
                     p[["md5eq", "pixeq", "d", "c", "cross_split", "cross_label"]].reset_index(drop=True)], axis=1)
    csv = csv.rename(columns={"md5eq": "md5_equal", "pixeq": "pixels_equal", "d": "phash_dist", "c": "thumb_corr"}).round({"thumb_corr": 4})
    csv = csv[csv.task_a.eq(csv.task_b) | csv.cross_split]   # cross-task rows only matter when they cross splits
    csv.sort_values(["cross_split", "md5_equal", "thumb_corr"], ascending=False).to_csv(str(ROOT / "outputs" / "02_leakage_pairs.csv"), index=False)
    print("csv rows", len(csv))

    # 8 classification train-test examples, one test image each
    m = p[p.same_task & (task[p.i] == "classification_task") & p.cross_split & (p.d <= 8)]
    rng, picks, used = np.random.default_rng(0), [], set()
    for sel, k in ((m.cross_label & (m.c >= CORR), 2), (m.md5eq, 2), (~m.md5eq & (m.c >= .999), 2),
                   (~m.md5eq & (m.c >= CORR) & (m.c < .995), 2), (~m.md5eq & (m.c >= .95) & (m.c < CORR), 2)):
        got = 0
        for r in m[sel].sample(frac=1, random_state=1).itertuples():
            t_i = r.i if split[r.i] == "test" else r.j
            if got < k and t_i not in used and md5[t_i] not in used:
                used |= {t_i, md5[t_i]}; picks.append(r); got += 1
    picks = picks[:10]
    sheet = Image.new("RGB", (1064, 290 * ((len(picks) + 1) // 2)), "white")
    for n, r in enumerate(picks):
        x, y = (n % 2) * 544, (n // 2) * 290
        d = ImageDraw.Draw(sheet)
        a, b = (r.i, r.j) if split[r.i] == "test" else (r.j, r.i)
        for k, f in enumerate((a, b)):
            sheet.paste(Image.open(io.BytesIO(z.read(df.path[f]))).convert("RGB").resize((256, 256)), (x + 258 * k, y))
            d.text((x + 258 * k + 2, y + 258), f"{split[f]}/{label[f]}  {name[f][10:-4]}", fill="black")
        d.text((x + 2, y + 272), f"md5_equal={r.md5eq}  phash_dist={r.d}  corr={r.c:.4f}", fill="black")
    sheet.save(str(FIG / "02_leakage_examples.png"))
    print("examples", len(picks))
