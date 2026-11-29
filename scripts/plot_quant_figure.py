import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import sys

# Match the paper's body font (TeX Gyre Termes, a Times clone)
for f in fm.findSystemFonts():
    if "texgyretermes" in f.lower().replace("-", ""): fm.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "TeX Gyre Termes", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})
BLUE, GRAY, INK = "#1f4e8c", "#a6a6a6", "#000000"

fig, (a, b) = plt.subplots(1, 2, figsize=(3.25, 1.75),
                           gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.38})

# (a) exact match vs model size (GPU, unseen formats)
xs, ys, names = [6.7, 3.9, 2.5], [88.7, 86.7, 73.7], ["fp16", "int8", "nf4"]
a.plot(xs, ys, color=BLUE, lw=1.2, marker="o", ms=3.8, zorder=3)
pos = {"fp16": (-3, 5, "left", "bottom"), "int8": (0, 5, "center", "bottom"),
       "nf4": (-5, 0, "right", "center")}
for x, y, n in zip(xs, ys, names):
    dx, dy, ha, va = pos[n]
    a.annotate(f"{n} ({y})", (x, y), xytext=(dx, dy), textcoords="offset points",
               ha=ha, va=va, fontsize=7)
a.set_xlim(7.4, 2.0); a.set_ylim(65, 92)
a.set_xticks([6.7, 3.9, 2.5]); a.set_yticks([65, 70, 75, 80, 85, 90])
a.set_xlabel("Model size (GB)"); a.set_ylabel("Exact match (%)")
a.grid(axis="y", color="#dddddd", lw=0.4); a.set_axisbelow(True)
a.text(0.04, 0.40, "fp16 = 16-bit (full)\nint8 = 8-bit\nnf4 = 4-bit",
       transform=a.transAxes, ha="left", va="bottom", fontsize=6.3, linespacing=1.3,
       bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="#bbbbbb", lw=0.5))
a.text(0.5, -0.42, "(a)", transform=a.transAxes, ha="center", fontsize=8)

# (b) nf4 model: which four layers are kept in fp16
labels, vals = ["None", "Random", "Circuit"], [73.7, 68.7, 75.3]
bars = b.bar(range(3), vals, width=0.55, color=[GRAY, GRAY, BLUE], zorder=3)
for i, v in enumerate(vals):
    b.text(i, v + 0.6, f"{v}", ha="center", va="bottom", fontsize=7)
# bracket: Circuit vs Random
y0 = 79.5
b.plot([1, 1, 2, 2], [y0 - 0.8, y0, y0, y0 - 0.8], color=INK, lw=0.6)
b.text(1.5, y0 + 0.4, "+6.6", ha="center", va="bottom", fontsize=7)
b.set_xticks(range(3)); b.set_xticklabels(labels)
b.set_ylim(65, 92); b.set_yticks([65, 70, 75, 80, 85, 90])
b.set_xlabel("Layers kept in fp16 (nf4)")
b.grid(axis="y", color="#dddddd", lw=0.4); b.set_axisbelow(True)
b.text(0.5, -0.42, "(b)", transform=b.transAxes, ha="center", fontsize=8)

out = sys.argv[1] if len(sys.argv) > 1 else "quant_size_acc.pdf"
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
if len(sys.argv) > 2: fig.savefig(sys.argv[2], dpi=300, bbox_inches="tight")
