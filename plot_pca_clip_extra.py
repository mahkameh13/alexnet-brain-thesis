"""Extra figures for the CLIP-PCA K sweep (row 3 setup), from whatever RSA files exist in results/pca_clip/.

  rsa_over_training.png  RSA (fc2) over training, epochs 0-20, per age group (columns) and region (rows: VVC,
                         EVC, infant whole brain); one line per K, mean over seeds with a band of +-1 sd
  rsa_delta_rois.png     rho(coarsest K) - rho(K=1000) at epoch 20, fc2, for all 14 vision ROIs + whole brain x
                         age group; red = coarse higher, blue = 1000 classes higher
  rsa_layers.png         RSA at epoch 20 for every layer (conv1 ... fc2), per age group (columns) and region
                         (rows: VVC, EVC); one line per K
Raw Spearman rho; compare within one age group only (infant data is noisier).
Usage:  ./venv/bin/python plot_pca_clip_extra.py
"""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

OUT = "results/pca_clip"
AGES = ["twomonth", "ninemonth", "adult"]
AGE_NAMES = {"twomonth": "2-month", "ninemonth": "9-month", "adult": "adult"}
LAYERS = ["conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2"]
ROIS = ["V1", "V2dv", "V3v", "hV4", "EVC", "VO1", "PHC", "FG2", "FG4", "VVC", "LO", "LOCla", "LOClp", "LOC",
        "wholebrain"]
# fixed colour per K (validated: CVD dE >= 10.8; contrast < 3:1, so every line also gets a marker and a label)
K_COLORS = {2: "#f47230", 4: "#00b894", 8: "#6a4ce2", 16: "#f2a600", 32: "#ee7fac", 64: "#008a17", 1000: "#257de0"}
K_MARKERS = {2: "o", 4: "s", 8: "^", 16: "D", 32: "v", 64: "P", 1000: "X"}
INK, MUTED, GRID = "#1B2433", "#5A6372", "#E2DFD8"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False})

df = pd.concat([pd.read_csv(f) for f in glob.glob(f"{OUT}/rsa_K*_bnimagenet_seed*.csv")], ignore_index=True)
Ks = sorted(df.K.unique())
seeds = df.groupby("K").seed.nunique().to_dict()
klabel = lambda k: f"K = {k}" + ("" if seeds[k] == 3 else f" ({seeds[k]} seed{'s' if seeds[k] > 1 else ''})")


def region_title(r):
    return "infant whole brain" if r == "wholebrain" else r


# ------------------------------------------------------------------ 1. over training
regions = ["VVC", "EVC", "wholebrain"]
fig, axes = plt.subplots(len(regions), 3, figsize=(15, 9.6), sharex=True)
fc2 = df[df.layer == "fc2"]
for i, region in enumerate(regions):
    for j, g in enumerate(AGES):
        ax = axes[i, j]
        d = fc2[(fc2.region == region) & (fc2.group == g)]
        if not len(d):
            ax.text(0.5, 0.5, "no adult voxel data", ha="center", va="center", color=MUTED, transform=ax.transAxes)
            ax.axis("off")  # not set_xticks([]): with sharex that would clear every panel's ticks
            continue
        ends = []
        for k in Ks:
            s = d[d.K == k].groupby("epoch").rho.agg(["mean", "std"]).reset_index()
            ax.fill_between(s.epoch, s["mean"] - s["std"].fillna(0), s["mean"] + s["std"].fillna(0),
                            color=K_COLORS[k], alpha=0.15, lw=0)
            ax.plot(s.epoch, s["mean"], color=K_COLORS[k], lw=2, marker=K_MARKERS[k], ms=4, markevery=4,
                    label=klabel(k))
            ends.append([s["mean"].iloc[-1], k, s.epoch.iloc[-1]])
        # end labels, pushed apart so they never overlap (min gap 7% of the panel's y range)
        lo, hi = ax.get_ylim(); gap = 0.07 * (hi - lo)
        ends.sort()
        for n in range(1, len(ends)):
            ends[n][0] = max(ends[n][0], ends[n - 1][0] + gap)
        for y, k, x in ends:
            ax.annotate(f"K={k}", (x, y), xytext=(6, 0), textcoords="offset points", fontsize=10, color=INK,
                        va="center")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_xlim(0, 23)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.tick_params(labelbottom=True)
        if i == 0:
            ax.set_title(AGE_NAMES[g], fontsize=14, fontweight="bold")
        if j == 0:
            ax.set_ylabel(f"{region_title(region)}\nRSA (Spearman ρ)")
        if i == len(regions) - 1:
            ax.set_xlabel("training epoch")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=len(Ks), frameon=False, fontsize=12)
fig.suptitle("RSA over training, layer fc2 (mean over seeds ± 1 sd; BatchNorm re-estimated)", fontsize=14, color=INK)
fig.tight_layout(rect=(0, 0.05, 1, 0.96))
fig.savefig(f"{OUT}/rsa_over_training.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ 2. all ROIs: coarse minus fine
kc = min(Ks)
e20 = fc2[fc2.epoch == 20].groupby(["K", "region", "group"]).rho.mean()
M = np.full((len(ROIS), 3), np.nan)
for a, r in enumerate(ROIS):
    for b, g in enumerate(AGES):
        if (kc, r, g) in e20.index and (1000, r, g) in e20.index:
            M[a, b] = e20[(kc, r, g)] - e20[(1000, r, g)]
cmap = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#6aabf1", "#efefef", "#f08a6a", "#b0281f"])
cmap.set_bad("#FFFFFF")
lim = np.nanmax(np.abs(M))
fig, ax = plt.subplots(figsize=(7.2, 9.6))
im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
for a in range(len(ROIS)):
    for b in range(3):
        v = M[a, b]
        ax.text(b, a, "no data" if np.isnan(v) else f"{v:+.2f}", ha="center", va="center", fontsize=11,
                color=MUTED if np.isnan(v) else ("#FFFFFF" if abs(v) > 0.6 * lim else INK))
ax.set_xticks(range(3), [AGE_NAMES[g] for g in AGES], fontsize=12)
ax.set_yticks(range(len(ROIS)), [region_title(r) for r in ROIS], fontsize=12)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, 3), minor=True); ax.set_yticks(np.arange(-0.5, len(ROIS)), minor=True)
ax.grid(which="minor", color="#FFFFFF", lw=2)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
cb.set_label(f"ρ(K = {kc}) − ρ(K = 1000)\nred: coarse higher · blue: 1000 classes higher", fontsize=11)
ax.set_title(f"Coarse (K = {kc}) minus fine (K = 1000)\nfc2, epoch 20, mean over seeds", fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUT}/rsa_delta_rois.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ 3. layer profile
regions = ["VVC", "EVC"]
fig, axes = plt.subplots(len(regions), 3, figsize=(15, 6.6), sharex=True)
last = df[df.epoch == 20]
for i, region in enumerate(regions):
    for j, g in enumerate(AGES):
        ax = axes[i, j]
        d = last[(last.region == region) & (last.group == g)]
        for k in Ks:
            s = d[d.K == k].groupby("layer").rho.agg(["mean", "std"]).reindex(LAYERS)
            x = np.arange(len(LAYERS))
            ax.errorbar(x, s["mean"], yerr=s["std"].fillna(0), color=K_COLORS[k], marker=K_MARKERS[k], ms=6,
                        lw=2, capsize=2, label=klabel(k))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_xticks(range(len(LAYERS)), LAYERS, fontsize=10)
        if i == 0:
            ax.set_title(AGE_NAMES[g], fontsize=14, fontweight="bold")
        if j == 0:
            ax.set_ylabel(f"{region}\nRSA (Spearman ρ)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=len(Ks), frameon=False, fontsize=12)
fig.suptitle("RSA by layer at epoch 20 (mean over seeds ± 1 sd)", fontsize=14, color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(f"{OUT}/rsa_layers.png", dpi=150)
plt.close(fig)
print("wrote rsa_over_training.png, rsa_delta_rois.png, rsa_layers.png; K with data:", Ks, seeds)
