"""MRI sequence check of no_tumor (+ 100 tumor spot check). Run from the project root: python -I src/eda/08_sequence_check.py
Writes 08_sequence_labels.csv and 08_examples.png. With argument --sheets DIR it also rewrites the contact sheets that were labelled.
The labels below are hand-made from those sheets by an AI model (Claude), not by a radiologist."""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]  # project root; paths work from any folder
FIG = ROOT / "outputs" / "figures"
import io, random, sys, zipfile
import numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont

Z = zipfile.ZipFile(ROOT / "archive.zip")
ALL = [n for n in Z.namelist() if n.startswith("brisc2025/classification_task/") and n.endswith(".jpg")]
key = lambda n: (n.split("_")[-2], n.split("/")[2], n)  # plane, split, name: the sheet order
NO = sorted((n for n in ALL if "/no_tumor/" in n), key=key)
SAMPLE = random.Random(0).sample([n for n in ALL if "/no_tumor/" not in n], 160)
REF, SPOT = SAMPLE[:60], sorted(SAMPLE[60:], key=key)
assert len(NO) == 1207

def load(n):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(Z.read(n)))).convert("L")

def idx(s):
    for part in s.split():
        a, _, b = part.partition("-")
        yield from range(int(a), int(b or a) + 1)

# file index -> non-T1 label. Indices are unique within no_tumor (test 561-700, train 2477-3543). Everything else is T1.
NON_T1 = {
    "FLAIR": "590 593 594 597-600 607 610 611 "
             "2546 2547 2551 2553-2557 2562-2564 2566 2567 2569 2573-2575 2578-2585 2587-2589 2591 2596 2599 2600 2602 2603 "
             "2606-2613 2615 2617 2619 2620 2622 2623 2625 2629 2631 2632 2634 2638 2639 2642 2646-2648 2653 2654 2656 2657 2659 "
             "2665 2667-2669 2674 2675 2677-2679 2686 2687 2696 2697 2701 2703-2705 2708-2710 2714-2716 2719 2722 2724 2727 2729 "
             "2734 2735 2738 2739 2741 2742 2748 2749 2751 2752 2754 2759 2765-2767 2772 2786 2789 2799 2801 2804 2808 2810 "
             "2814-2816 2820 2822-2827 2830 2838 2848 2857 2860 2866 2870 3462 3477 3485 3493 3515 3516 3522 3523 3534 3535",
    "CT": "596 601 602 604 605 "
          "2545 2548 2559 2560 2568 2570 2571 2592 2627 2628 2636 2640 2643 2645 2651 2652 2655 2660 2662 2670 2673 2682 2683 "
          "2690-2692 2694 2702 2711 2717 2731-2733 2740 2744 2753 2756 2758 2763 2769 2773 2776 2780 2782 2787 2788 2800 2802 "
          "2805 2807 2811-2813 2817 2818 2828",
    "T2": "2590 2594 2663 2680 2681 2693 2713 2718 2728 2737 2743 2746 2793 2809",
    "T1c": "609 2601 2618 2635 2649 2661 2698 2760 2762 2770 2779 2785 2792 2803 2833 2845 2864 2875",
    "unclear": "592 612 2626 2641 2650 2671 2699 2720 2721 2757 2761 2764 2771 2774 2778 2790 2794 2795 3542",
}
LOW = set(idx("2641 2699 2757 2778 3542 3480"))
MEDIUM = set(idx("590 2557 2589 2649 2668 2703 2734 2752 2766 2770 2792 2810 2814 2822 2825 2826 2829-2877 3462-3543"))

lab = {}
for label, s in NON_T1.items():
    for i in idx(s):
        assert i not in lab, i
        lab[i] = label
assert set(lab) <= {int(n.split("_")[-4]) for n in NO}

def row(n):
    b = n.rsplit("/", 1)[1][:-4].split("_")  # brisc2025 split index code plane t1
    split, i, code, plane = b[1], int(b[2]), b[3], b[4]
    if code == "no":
        label = lab.get(i, "T1")
        conf = "low" if i in LOW else "medium" if i in MEDIUM or label in ("T1c", "T2", "unclear") else "high"
    else:  # tumor spot check: T1 and T1c are not separated here
        label, conf = ("FLAIR", "high") if (split, i) == ("train", 1395) else ("T1", "medium")
    return dict(filename=n.rsplit("/", 1)[1], split=split, plane={"ax": "axial", "co": "coronal", "sa": "sagittal"}[plane],
                **{"class": n.split("/")[3]}, label=label, confidence=conf, path=n)

df = pd.DataFrame([row(n) for n in NO + SPOT])
df.drop(columns="path").to_csv(str(ROOT / "outputs" / "08_sequence_labels.csv"), index=False)
no = df[df["class"] == "no_tumor"].reset_index(drop=True)

ORDER = ["T1", "T1c", "T2", "FLAIR", "CT", "unclear"]
print(pd.crosstab([no.split, no.plane], no.label, margins=True).reindex(columns=ORDER + ["All"], fill_value=0))
print(no.label.value_counts(), no.confidence.value_counts(), sep="\n")
print("spot", df[df["class"] != "no_tumor"].label.value_counts().to_dict())

# ---- automatic cross-check: unsupervised clusters of intensity/layout features, labels used only to name clusters
def feats(n):
    g = load(n)
    bb = g.point(lambda v: 255 * (v > 20)).getbbox()
    a = np.asarray(ImageOps.pad(g.crop(bb), (64, 64)), float)
    fg = a[a > 10]
    a = a / (np.percentile(fg, 99) + 1e-9)
    hist = np.histogram(a[a > 0.05], bins=24, range=(0.05, 1.0))[0] / (a > 0.05).sum()
    yy, xx = np.mgrid[:64, :64]
    r = np.hypot(yy - 31.5, xx - 31.5)
    rings = [a[(r >= lo) & (r < lo + 6)].mean() for lo in range(0, 36, 6)]
    return np.r_[hist, rings, (fg >= 240).mean()]

X = np.array([feats(n) for n in no.path])
X = (X - X.mean(0)) / (X.std(0) + 1e-9)

def kmeans(X, k, seed):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), 1)]
    for _ in range(k - 1):  # k-means++ start
        d = ((X[:, None] - C) ** 2).sum(2).min(1)
        C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
    for _ in range(100):
        a = ((X[:, None] - C) ** 2).sum(2).argmin(1)
        C = np.array([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    return a, ((X - C[a]) ** 2).sum()

known = no.label != "unclear"
group = no.label.map({"T1": "T1/T1c", "T1c": "T1/T1c", "T2": "FLAIR/T2", "FLAIR": "FLAIR/T2", "CT": "CT"}).fillna("unclear")
for k in (8, 12, 20):
    a = min((kmeans(X, k, s) for s in range(10)), key=lambda t: t[1])[0]
    major = group[known].groupby(a[known]).agg(lambda s: s.mode()[0])
    pred = pd.Series(a).map(major).fillna("T1/T1c")
    rec = {g: round((pred[group == g] == g).mean(), 3) for g in ("T1/T1c", "FLAIR/T2", "CT")}
    print(f"kmeans k={k}: agreement={(pred[known] == group[known]).mean():.3f} (all-T1 baseline {(group[known] == 'T1/T1c').mean():.3f}) "
          f"recall={rec} non-T1 binary agreement={((pred[known] != 'T1/T1c') == (group[known] != 'T1/T1c')).mean():.3f}")

# ---- what it changes for the test set (the 104 leaked images contain no no_tumor)
t = no[no.split == "test"]
tr = no[no.split == "train"]
for name, d in (("test", t), ("train", tr)):
    print(name, "no_tumor", len(d), "T1/T1c", d.label.isin(["T1", "T1c"]).sum(), "non-T1", d.label.isin(["T2", "FLAIR", "CT"]).sum(),
          "unclear", (d.label == "unclear").sum())

# ---- examples
F = ImageFont.load_default(size=22)
rows = [("T1 reference (tumor classes)", REF[:6])]
for label in ORDER:
    c = list(no.path[(no.label == label) & (no.confidence != "low")])
    rows.append((f"no_tumor: {label} (n={(no.label == label).sum()})", c[::max(1, len(c) // 6)][:6]))
sheet = Image.new("RGB", (6 * 240, len(rows) * 272), "white")
d = ImageDraw.Draw(sheet)
for y, (title, files) in enumerate(rows):
    d.text((6, y * 272 + 3), title, fill="black", font=F)
    for x, n in enumerate(files):
        sheet.paste(ImageOps.pad(load(n), (236, 236)).convert("RGB"), (x * 240 + 2, y * 272 + 32))
sheet.save(str(FIG / "08_examples.png"))

if "--sheets" in sys.argv:
    out = sys.argv[sys.argv.index("--sheets") + 1]
    for files, pre in ((REF, "ref"), (NO, "no"), (SPOT, "tu")):
        for s in range(0, len(files), 48):
            im = Image.new("RGB", (6 * 260, 8 * 284), (40, 90, 40))
            d = ImageDraw.Draw(im)
            for k, n in enumerate(files[s:s + 48]):
                x, y = k % 6 * 260, k // 6 * 284
                im.paste(ImageOps.pad(load(n), (256, 256)).convert("RGB"), (x + 2, y + 2))
                b = n.rsplit("/", 1)[1].split("_")
                d.text((x + 6, y + 260), f"#{k}  {b[1]}_{b[2]} {b[4]}", fill="white", font=F)
            im.save(f"{out}/{pre}{s // 48:02d}.jpg", quality=90)
