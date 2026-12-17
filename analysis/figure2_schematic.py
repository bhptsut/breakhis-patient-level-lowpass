"""Draw Figure 2 (architecture of the scratch-trained CNN and the downsampling operators compared).

Usage: python analysis/figure2_schematic.py   -> results/figures/Figure2_cnn_architecture.png
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "savefig.dpi": 400, "savefig.bbox": "tight"})

fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")


def box(x, y, w, h, text, fs=7.5, fc="#f3f4f6"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec="0.25", lw=0.8))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.35)


def arrow(x0, x1, y):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="0.25"))


y0, h = 36, 14
box(0.5, y0, 12.5, h, "RGB input\n224 × 224\n× 3")
xs = [16.5, 32, 47.5, 63]
for x, (n, c, s, d) in zip(xs, [("Block 1", 32, "112 × 112", 0.3), ("Block 2", 64, "56 × 56", 0.3),
                                ("Block 3", 128, "28 × 28", 0.4), ("Block 4", 256, "14 × 14", 0.5)]):
    box(x, y0, 12.5, h, f"{n}\n{c} channels\n{s}\ndropout {d}")
box(78.5, y0, 21, h, "Flatten (50,176)\nDense 512, ReLU\nDropout 0.5\nSoftmax, 8 classes")
yc = y0 + h / 2
arrow(13.3, 16.2, yc)
for x, nxt in zip(xs, xs[1:] + [78.5]):
    arrow(x + 12.8, nxt - 0.3, yc)
ax.text(50, 31.5, "Each block: 3 × 3 convolution with ReLU → batch normalization → downsampling (stride 2) → dropout",
        ha="center", fontsize=8)
box(0.5, 6.5, 99, 21, "", fc="white")
ax.text(50, 24.6, "Downsampling operator: the only component that differs between configurations",
        ha="center", fontsize=8, fontweight="bold")
left = ("Max pooling, 2 × 2, stride 2, no padding\nAverage pooling, 2 × 2, stride 2, no padding\n"
        "Strided convolution, 3 × 3, stride 2 (learnable)\nSymlet2 kernel K (gain 2), zero padding")
right = ("Symlet2 kernel K/2 (gain 1), zero padding\nSymlet2 kernel K/2 (gain 1), symmetric padding\n"
         "Binomial blur [1, 3, 3, 1] (gain 1), zero padding\nFixed filters have no trainable weights")
ax.text(4, 21.5, left, ha="left", va="top", fontsize=7.5, linespacing=1.5)
ax.text(52, 21.5, right, ha="left", va="top", fontsize=7.5, linespacing=1.5)
ax.text(50, 2.2, "L2 penalty 0.01 on convolution and hidden dense kernels · 26,085,064 parameters "
        "(26,868,904 with strided convolution)", ha="center", fontsize=7.5, color="0.25")
fig.savefig(OUT / "Figure2_cnn_architecture.png"); plt.close(fig)
print("wrote", OUT / "Figure2_cnn_architecture.png")
