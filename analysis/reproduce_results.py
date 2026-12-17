"""Regenerate every table and data figure of the revised manuscript from the released run files.

Usage (from the repository root):
    python analysis/reproduce_results.py            # writes results/tables/*.csv and results/figures/*.png

Inputs : runs/<config>_fold<k>/test_predictions.csv, history.csv, done.json (50 runs)
Outputs: results/tables/pooled_oof_metrics.csv          (Table 3: accuracy, balanced accuracy, macro-F1; final and best-val)
         results/tables/pooled_oof_bootstrap_ci.csv     (Table 3: macro-F1 with 95% patient-cluster bootstrap interval)
         results/tables/paired_differences.csv          (Table 4: 14 paired contrasts, bootstrap interval, per-fold Wilcoxon)
         results/tables/per_class_metrics.csv           (Table 5: per-class precision, recall, F1, support)
         results/tables/per_fold_metrics.csv            (per-fold metrics, descriptive)
         results/tables/cost_and_training.csv           (Table 3 cost columns; Section 4.5)
         results/figures/Figure1_lowpass_filters.png, Figure4_macro_f1_summary.png,
         Figure5_confusion_matrices_cnn.png, Figure6_confusion_matrices_densenet121.png, Figure7_learning_curves.png

Figure 2 (architecture schematic) is drawn by analysis/figure2_schematic.py. Figure 3 shows example
BreaKHis images and is not redistributed here (see README).
Needs: numpy, pandas, scipy, matplotlib, PyWavelets (requirements-analysis.txt). Runs in about a minute on a laptop CPU.
"""
import glob
import json
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

CLS = ["adenosis", "ductal_carcinoma", "fibroadenoma", "lobular_carcinoma",
       "mucinous_carcinoma", "papillary_carcinoma", "phyllodes_tumor", "tubular_adenoma"]
ABBR = ["A", "DC", "F", "LC", "MC", "PC", "PT", "TA"]
NC = 8
CFG = ["max", "avg", "sym2_K", "sym2_K2", "sym2_K2_sym", "blur4", "sconv", "dn_avg", "dn_sym2_K2", "dn_blur4"]
PAIRS = [("sym2_K2", "max"), ("sym2_K2", "avg"), ("sym2_K", "avg"), ("sym2_K2", "sym2_K"), ("avg", "max"),
         ("sym2_K2", "blur4"), ("blur4", "avg"), ("sym2_K2_sym", "sym2_K2"), ("sym2_K2", "sconv"), ("sconv", "avg"),
         ("dn_sym2_K2", "dn_avg"), ("dn_blur4", "dn_avg"), ("dn_sym2_K2", "dn_blur4"), ("dn_avg", "sym2_K2")]
BOOT_SEED, B = 12523, 5000

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})


def conf(y, p):
    return np.bincount(y * NC + p, minlength=NC * NC).reshape(NC, NC)


def mets(C):
    tp = np.diag(C).astype(float); pp = C.sum(0); ap = C.sum(1)
    pr = np.divide(tp, pp, out=np.zeros(NC), where=pp > 0)
    rc = np.divide(tp, ap, out=np.zeros(NC), where=ap > 0)
    f1 = np.divide(2 * pr * rc, pr + rc, out=np.zeros(NC), where=(pr + rc) > 0)
    m = ap > 0
    return dict(acc=tp.sum() / C.sum(), bal_acc=rc[m].mean(), macro_f1=f1[m].mean()), pr, rc, f1


def batch_macro_f1(C):
    tp = np.einsum("bii->bi", C); pp = C.sum(1); ap = C.sum(2)
    pr = np.where(pp > 0, tp / np.maximum(pp, 1), 0); rc = np.where(ap > 0, tp / np.maximum(ap, 1), 0)
    return np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0).mean(1)


# ---------------------------------------------------------------- load
P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RUNS / "*" / "test_predictions.csv")))])
metas = [json.load(open(f)) for f in sorted(glob.glob(str(RUNS / "*" / "done.json")))]
assert len(metas) == 50, f"expected 50 runs, found {len(metas)}"
fin = P[P.ckpt == "final"]
for c in CFG:  # every image predicted exactly once per configuration
    assert fin[fin.config == c].file.is_unique and len(fin[fin.config == c]) == 1931, c

# ---------------------------------------------------------------- pooled metrics (Table 3)
rows, pcl = [], []
for ck in ("final", "best_val"):
    for c in CFG:
        d = P[(P.config == c) & (P.ckpt == ck)]
        m, pr, rc, f1 = mets(conf(d.class_index.values, d.pred.values))
        rows.append(dict(ckpt=ck, config=c, **m))
        if ck == "final":
            C = conf(d.class_index.values, d.pred.values)
            for k in range(NC):
                pcl.append(dict(config=c, cls=CLS[k], support=int(C[k].sum()), precision=pr[k], recall=rc[k], f1=f1[k]))
pooled = pd.DataFrame(rows); pcl = pd.DataFrame(pcl)

# ---------------------------------------------------------------- patient-cluster bootstrap
pats = fin[fin.config == "max"].groupby("patient_id").subtype.first()
pid = list(pats.index); pidx = {p: i for i, p in enumerate(pid)}
PC = {}
for c in CFG:
    A = np.zeros((len(pid), NC, NC))
    for p, g in fin[fin.config == c].groupby("patient_id"):
        A[pidx[p]] = conf(g.class_index.values, g.pred.values)
    PC[c] = A
rng = np.random.default_rng(BOOT_SEED)
Wt = np.zeros((B, len(pid)))  # resample patients within each subtype; same weights for all configurations
for s in CLS:
    g = np.array([pidx[p] for p in pats[pats == s].index])
    dr = rng.integers(0, len(g), size=(B, len(g)))
    np.add.at(Wt, (np.repeat(np.arange(B), len(g)), g[dr].ravel()), 1)
BS = {c: batch_macro_f1(np.einsum("bp,pij->bij", Wt, PC[c])) for c in CFG}
pt = {c: mets(PC[c].sum(0))[0]["macro_f1"] for c in CFG}
ci = pd.DataFrame([dict(config=c, macro_f1=100 * pt[c], lo=100 * np.percentile(BS[c], 2.5),
                        hi=100 * np.percentile(BS[c], 97.5)) for c in CFG])

# ---------------------------------------------------------------- paired contrasts (Table 4) and per-fold metrics
pf = pd.DataFrame([dict(config=c, fold=f, **mets(conf(g.class_index.values, g.pred.values))[0])
                   for (c, f), g in fin.groupby(["config", "fold"])])
wide = pf.pivot(index="fold", columns="config", values="macro_f1")
diff = []
for a, b in PAIRS:
    dd = BS[a] - BS[b]
    w = wilcoxon(wide[a], wide[b]) if (wide[a] != wide[b]).any() else None
    diff.append(dict(comparison=f"{a} - {b}", delta_pp=100 * (pt[a] - pt[b]),
                     lo_pp=100 * np.percentile(dd, 2.5), hi_pp=100 * np.percentile(dd, 97.5),
                     share_gt0=(dd > 0).mean(), folds_a_better=int((wide[a] > wide[b]).sum()),
                     wilcoxon_p=w.pvalue if w else np.nan))
diff = pd.DataFrame(diff)

# ---------------------------------------------------------------- cost and training (Table 3, Section 4.5)
m = pd.DataFrame([dict(config=x["config"], fold=x["fold"], params=x["params"], macs=x["macs"]["total"],
                       train_min=x["train_seconds"] / 60, infer_ms=x["test_inference_ms_per_image"],
                       updates=x["optimizer_updates"], final_lr=x["final_lr"], best_val_epoch=x["best_val_epoch"])
                  for x in metas])
cost = m.groupby("config").agg(params=("params", "first"), gmacs=("macs", lambda s: s.iloc[0] / 1e9),
                               train_min_mean=("train_min", "mean"), infer_ms_mean=("infer_ms", "mean"),
                               updates_min=("updates", "min"), updates_max=("updates", "max"),
                               final_lr_min=("final_lr", "min"), final_lr_max=("final_lr", "max"),
                               best_val_epoch_min=("best_val_epoch", "min"),
                               best_val_epoch_max=("best_val_epoch", "max")).loc[CFG].reset_index()

pooled.to_csv(TAB / "pooled_oof_metrics.csv", index=False)
ci.to_csv(TAB / "pooled_oof_bootstrap_ci.csv", index=False)
diff.to_csv(TAB / "paired_differences.csv", index=False)
pcl.to_csv(TAB / "per_class_metrics.csv", index=False)
pf.to_csv(TAB / "per_fold_metrics.csv", index=False)
cost.to_csv(TAB / "cost_and_training.csv", index=False)
print(ci.round(1).to_string(index=False))
print(diff[["comparison", "delta_pp", "lo_pp", "hi_pp"]].round(1).to_string(index=False))
print("total GPU hours:", round(m.train_min.sum() / 60, 1))

# ---------------------------------------------------------------- figures
LAB = {"max": "Max", "sconv": "Strided convolution", "avg": "Average", "sym2_K": "Symlet2 K (gain 2)",
       "blur4": "BlurPool (gain 1)", "sym2_K2": "Symlet2 K/2 (gain 1)", "sym2_K2_sym": "Symlet2 K/2, symmetric padding",
       "dn_avg": "Average (original)", "dn_sym2_K2": "Symlet2 K/2", "dn_blur4": "BlurPool"}
FOCAL = "#b2182b"


def letter(ax, s, dx=-0.12, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# Figure 1: filters and frequency responses
import pywt
filt = {"Average pooling (2×2)": np.array([0.5, 0.5]),
        "Symlet2 K/2": np.array(pywt.Wavelet("sym2").dec_lo) / np.sqrt(2),
        "BlurPool [1,3,3,1]": np.array([1, 3, 3, 1]) / 8}
col = {"Average pooling (2×2)": "#6a8caf", "Symlet2 K/2": FOCAL, "BlurPool [1,3,3,1]": "#d4a65a"}
off = {"Average pooling (2×2)": -0.22, "Symlet2 K/2": 0.0, "BlurPool [1,3,3,1]": 0.22}
w = np.linspace(0, np.pi, 1024)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.4]))
for n, h in filt.items():
    x = np.arange(len(h)) + off[n]
    a.vlines(x, 0, h, color=col[n], lw=1.6); a.plot(x, h, "o", color=col[n], ms=4)
    H = np.abs(np.exp(-1j * np.outer(w, np.arange(len(h)))) @ h)
    b.plot(w / np.pi, H, color=col[n], lw=1.6 if "Symlet" in n else 1.2, label=n)
a.axhline(0, color="0.6", lw=0.6); a.set_xticks(range(4)); a.set_xlabel("Tap index"); a.set_ylabel("Coefficient")
a.set_title("One-dimensional low-pass filters", loc="left"); a.margins(x=0.08, y=0.08)
b.axvline(0.5, color="0.5", lw=0.8, ls="--"); b.text(0.51, 0.93, "Nyquist after\nstride 2", fontsize=7, color="0.35", va="top")
b.set_xlabel("Normalised frequency (×π rad/sample)"); b.set_ylabel("Magnitude |H(ω)|")
b.set_title("Frequency response (gain 1 at ω = 0)", loc="left"); b.set_xlim(0, 1); b.margins(y=0.04)
b.legend(loc="lower left")
letter(a, "a", -0.18); letter(b, "b", -0.13)
fig.savefig(FIG / "Figure1_lowpass_filters.png"); plt.close(fig)

# Figure 4: macro-F1 with 95% patient-cluster intervals
cnn = ["max", "sconv", "avg", "sym2_K", "blur4", "sym2_K2", "sym2_K2_sym"]; dn = ["dn_avg", "dn_sym2_K2", "dn_blur4"]
cix = ci.set_index("config")
ypos = {c: i for i, c in enumerate(reversed(dn))}
ypos.update({c: i + len(dn) + 1 for i, c in enumerate(reversed(cnn))})
fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
for c in cnn + dn:
    focal = c in ("sym2_K2", "dn_sym2_K2"); mm, lo, hi = cix.loc[c, ["macro_f1", "lo", "hi"]]
    ax.errorbar(mm, ypos[c], xerr=[[mm - lo], [hi - mm]], fmt="o", color=FOCAL if focal else "0.35",
                ms=5 if focal else 4, capsize=2, lw=1.2)
ax.set_yticks([ypos[c] for c in cnn + dn], [LAB[c] for c in cnn + dn])
ax.axhline(len(dn), color="0.8", lw=0.8)
ax.text(49.5, len(dn) + len(cnn) + 0.1, "Original CNN, from scratch", ha="right", va="top", fontsize=8, color="0.3")
ax.text(13.5, len(dn) - 0.45, "DenseNet121, ImageNet-pretrained", ha="left", va="center", fontsize=8, color="0.3")
ax.axvline(12.5, color="0.7", lw=0.8, ls=":")
ax.text(12.8, -0.6, "chance level (12.5%)", fontsize=7, color="0.45", va="center")
ax.set_xlim(10, 50); ax.set_ylim(-1.0, len(dn) + len(cnn) + 0.5)
ax.set_xlabel("Macro-F1 (%), pooled out-of-fold, 95% patient-cluster CI")
fig.savefig(FIG / "Figure4_macro_f1_summary.png"); plt.close(fig)


def cm_panel(ax, c, title, fs=7):
    d = fin[fin.config == c]; C = conf(d.class_index.values, d.pred.values); R = 100 * C / C.sum(1, keepdims=True)
    im = ax.imshow(R, cmap="Blues", vmin=0, vmax=100)
    for i in range(NC):
        for j in range(NC):
            ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=fs, color="white" if R[i, j] > 55 else "black")
    ax.set_xticks(range(NC), ABBR); ax.set_yticks(range(NC), ABBR); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("Predicted class"); ax.set_title(title, loc="left")
    return im


# Figure 5: CNN confusion matrices (max, average, Symlet2 K, Symlet2 K/2)
LAB5 = {"max": "Max", "avg": "Average", "sym2_K": "Symlet2 (K)", "sym2_K2": "Symlet2 (K/2)"}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.0), constrained_layout=True)
for ax, c, L in zip(axs.ravel(), LAB5, "abcd"):
    im = cm_panel(ax, c, f"{LAB5[c]}: macro-F1 {cix.loc[c, 'macro_f1']:.1f}%"); ax.set_ylabel("True class"); letter(ax, L, -0.16)
cb = fig.colorbar(im, ax=axs, shrink=0.5, location="right"); cb.set_label("Share of true class (%)"); cb.set_ticks([0, 25, 50, 75, 100])
fig.savefig(FIG / "Figure5_confusion_matrices_cnn.png"); plt.close(fig)

# Figure 6: DenseNet121 confusion matrices
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), constrained_layout=True)
for ax, c, L in zip(axs, dn, "abc"):
    cm_panel(ax, c, f"{LAB[c]}: {cix.loc[c, 'macro_f1']:.1f}%")
    if c == "dn_avg": ax.set_ylabel("True class")
    letter(ax, L, -0.12, 1.06)
fig.savefig(FIG / "Figure6_confusion_matrices_densenet121.png"); plt.close(fig)

# Figure 7: learning curves (training and validation accuracy, 5 folds)
cols = {"max": "#9e9e9e", "avg": "#6a8caf", "sym2_K": "#d4a65a", "sym2_K2": FOCAL}
H = {(c, f): pd.read_csv(RUNS / f"{c}_fold{f}" / "history.csv") for c in cols for f in range(5)}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, constrained_layout=True)
for ax, key, ttl, L in zip(axs, ("accuracy", "val_accuracy"), ("Training patients (augmented)", "Validation patients"), "ab"):
    for c in cols:
        M = np.stack([H[(c, f)][key].values for f in range(5)]); ep = np.arange(1, M.shape[1] + 1)
        for r in M: ax.plot(ep, 100 * r, color=cols[c], lw=0.4, alpha=0.25)
        ax.plot(ep, 100 * M.mean(0), color=cols[c], lw=1.6 if c == "sym2_K2" else 1.1, label=LAB5[c])
    ax.set_title(ttl, loc="left"); ax.set_xlabel("Epoch"); ax.set_xlim(0, 150); ax.margins(y=0.04); letter(ax, L, -0.14)
axs[0].set_ylabel("Accuracy (%)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=4)
fig.savefig(FIG / "Figure7_learning_curves.png"); plt.close(fig)
print("wrote", sorted(p.name for p in TAB.glob("*.csv")), sorted(p.name for p in FIG.glob("*.png")))
