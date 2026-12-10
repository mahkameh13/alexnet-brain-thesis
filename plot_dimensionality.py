"""Tables and figures for the dimensionality of the K-sweep models (advisor step 4).

Reads   results/dimensionality/dim_K<K>_seed<S>.csv   (dimensionality_checkpoints.py)
Writes  results/dimensionality/
          dim_quadratic.csv        quadratic coefficient of the 2nd-order polynomial of each measure against relative depth
                                   (layer index / 7), per K, seed, epoch, readout and measure. Negative = the dimensionality
                                   collapses in the late layers (Galella et al. 2025)
          dim_summary.csv          mean over seeds (+ sd, n seeds) of every measure, per K, epoch, layer and readout
          dim_vs_depth.png         ED and ID against depth at epoch 20, one line per K, untrained (epoch 0) dotted
          dim_over_training.png    ED and ID against epoch for fc2 and conv5
          dim_quadratic_vs_K.png   quadratic coefficient against K (epoch 20, with the untrained value as a dotted line)
          dim_controls.png         supplementary: the main readout (gap) next to the two controls (units, randproj)
Seeds are averaged (mean) and shown as the sd over seeds (shaded or error bars). CPU only.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = os.environ.get("DIM_OUT", "results/dimensionality")
LAYERS = ["conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2"]
DEPTH = {l: (i + 1) / len(LAYERS) for i, l in enumerate(LAYERS)}
# same colours and markers as plot_pca_clip_extra.py (copied: that file runs its plots at import)
K_COLORS = {2: "#f47230", 4: "#00b894", 8: "#6a4ce2", 16: "#f2a600", 32: "#ee7fac", 64: "#008a17", 1000: "#257de0"}
K_MARKERS = {2: "o", 4: "s", 8: "^", 16: "D", 32: "v", 64: "P", 1000: "X"}
INK, MUTED = "#1B2433", "#5A6372"
MEASURES = {"ED": "effective dimensionality", "ID": "intrinsic dimensionality"}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False})


def load():
    files = sorted(glob.glob(f"{OUT}/dim_K*_seed*.csv"))
    assert files, f"no files in {OUT}"
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["layer"] = pd.Categorical(df.layer, LAYERS, ordered=True)
    return df


def quadratic(df):
    """Quadratic coefficient per (K, seed, epoch, readout, measure); needs all 7 layers finite."""
    rows = []
    for key, d in df.groupby(["K", "seed", "epoch", "readout", "measure"], observed=True):
        d = d.sort_values("layer")
        if len(d) != len(LAYERS) or d["mean"].isna().any():
            continue
        x = np.array([DEPTH[l] for l in d.layer])
        rows.append(dict(zip(["K", "seed", "epoch", "readout", "measure"], key))
                    | {"quad_coef": np.polyfit(x, d["mean"].to_numpy(), 2)[0]})
    return pd.DataFrame(rows)


def over_seeds(df, by):
    g = df.groupby(by, observed=True)["mean"]
    return g.agg(["mean", "std", "count"]).rename(columns={"std": "sd_seeds", "count": "n_seeds"}).reset_index()


def legend_ks(ax, Ks):
    ax.legend([plt.Line2D([], [], color=K_COLORS[k], marker=K_MARKERS[k], lw=2, ms=5) for k in Ks],
              [f"K = {k}" for k in Ks], frameon=False, fontsize=9, loc="best")


def fig_vs_depth(summ, path, readouts=("gap",), last_epoch=20):
    Ks = sorted(summ.K.unique())
    fig, axes = plt.subplots(len(readouts), 2, figsize=(11, 4.2 * len(readouts)), squeeze=False)
    for r, ro in enumerate(readouts):
        for c, m in enumerate(MEASURES):
            ax = axes[r, c]
            for k in Ks:
                for ep, ls, a in ((last_epoch, "-", 1.0), (0, ":", 0.8)):
                    s = summ[(summ.K == k) & (summ.epoch == ep) & (summ.readout == ro) & (summ.measure == m)]
                    s = s.sort_values("layer")
                    if s.empty:
                        continue
                    x = [DEPTH[l] for l in s.layer]
                    ax.fill_between(x, s["mean"] - s.sd_seeds.fillna(0), s["mean"] + s.sd_seeds.fillna(0),
                                    color=K_COLORS[k], alpha=0.12, lw=0) if ep == last_epoch else None
                    ax.plot(x, s["mean"], ls, color=K_COLORS[k], alpha=a, lw=2 if ep == last_epoch else 1.5,
                            marker=K_MARKERS[k] if ep == last_epoch else None, ms=5)
            ax.set_xticks(list(DEPTH.values()), LAYERS, fontsize=9)
            ax.set_xlabel("layer (relative depth)")
            ax.set_ylabel(MEASURES[m])
            ax.set_title(f"{m}, readout '{ro}'", loc="left", fontsize=11)
            if r == 0 and c == 0:
                legend_ks(ax, Ks)
    fig.suptitle(f"Dimensionality against depth: epoch {last_epoch} (solid, mean ± sd over 3 seeds) and untrained "
                 "epoch 0 (dotted)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_over_training(summ, path, layers=("fc2", "conv5"), readout="gap"):
    Ks = sorted(summ.K.unique())
    fig, axes = plt.subplots(len(layers), 2, figsize=(11, 4.0 * len(layers)), squeeze=False)
    for r, layer in enumerate(layers):
        for c, m in enumerate(MEASURES):
            ax = axes[r, c]
            for k in Ks:
                s = summ[(summ.K == k) & (summ.layer == layer) & (summ.readout == readout) & (summ.measure == m)]
                s = s.sort_values("epoch")
                ax.fill_between(s.epoch, s["mean"] - s.sd_seeds.fillna(0), s["mean"] + s.sd_seeds.fillna(0),
                                color=K_COLORS[k], alpha=0.12, lw=0)
                ax.plot(s.epoch, s["mean"], color=K_COLORS[k], lw=2, marker=K_MARKERS[k], ms=4, markevery=4)
            ax.set_xlabel("epoch (0 = untrained)")
            ax.set_ylabel(MEASURES[m])
            ax.set_title(f"{m}, {layer}", loc="left", fontsize=11)
            if r == 0 and c == 0:
                legend_ks(ax, Ks)
    fig.suptitle("Dimensionality over training (mean ± sd over 3 seeds)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_quadratic(quad, path, readout="gap", last_epoch=20):
    q = quad[quad.readout == readout]
    Ks = sorted(q.K.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, m in zip(axes, MEASURES):
        for ep, ls, lab in ((last_epoch, "-", f"epoch {last_epoch}"), (0, ":", "untrained (epoch 0)")):
            s = q[(q.epoch == ep) & (q.measure == m)]
            g = s.groupby("K").quad_coef.agg(["mean", "std"]).reindex(Ks)
            ax.errorbar(range(len(Ks)), g["mean"], yerr=g["std"].fillna(0), color=INK if ep else MUTED, ls=ls,
                        marker="o", ms=5, capsize=3, label=lab, alpha=1 if ep else 0.8)
            if ep == last_epoch:
                for i, k in enumerate(Ks):
                    v = s[s.K == k].quad_coef
                    ax.scatter([i] * len(v), v, color=K_COLORS[k], marker=K_MARKERS[k], s=28, zorder=3)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(range(len(Ks)), [str(k) for k in Ks])
        ax.set_xlabel("number of classes K")
        ax.set_ylabel("quadratic coefficient (negative = late collapse)")
        ax.set_title(m, loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Shape of dimensionality against depth: 2nd-order polynomial coefficient (points = seeds)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_controls(summ, path, last_epoch=20):
    Ks = sorted(summ.K.unique())
    readouts = ["gap", "units", "randproj"]
    names = {"gap": "main: pooled channels (5,000 images)", "units": "control: single units (500 images)",
             "randproj": "control: random projection (500 images)"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharey="row")
    for r, m in enumerate(MEASURES):
        for c, ro in enumerate(readouts):
            ax = axes[r, c]
            for k in Ks:
                s = summ[(summ.K == k) & (summ.epoch == last_epoch) & (summ.readout == ro) & (summ.measure == m)]
                s = s.sort_values("layer")
                x = [DEPTH[l] for l in s.layer]
                ax.fill_between(x, s["mean"] - s.sd_seeds.fillna(0), s["mean"] + s.sd_seeds.fillna(0),
                                color=K_COLORS[k], alpha=0.12, lw=0)
                ax.plot(x, s["mean"], color=K_COLORS[k], lw=2, marker=K_MARKERS[k], ms=4)
            ax.set_xticks(list(DEPTH.values()), LAYERS, fontsize=8)
            ax.set_title(f"{m}, {names[ro]}", loc="left", fontsize=10)
            if c == 0:
                ax.set_ylabel(MEASURES[m])
            if r == 0 and c == 0:
                legend_ks(ax, Ks)
    fig.suptitle(f"Robustness of the readout (epoch {last_epoch}, mean ± sd over 3 seeds)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = load()
    print(f"{df.groupby(['K', 'seed']).epoch.nunique().to_string()}")
    summ = over_seeds(df, ["K", "epoch", "layer", "readout", "measure"])
    summ.to_csv(f"{OUT}/dim_summary.csv", index=False)
    quad = quadratic(df)
    quad.to_csv(f"{OUT}/dim_quadratic.csv", index=False)
    fig_vs_depth(summ, f"{OUT}/dim_vs_depth.png")
    fig_over_training(summ, f"{OUT}/dim_over_training.png")
    fig_quadratic(quad, f"{OUT}/dim_quadratic_vs_K.png")
    fig_controls(summ, f"{OUT}/dim_controls.png")
    last = quad[(quad.epoch == 20) & (quad.readout == "gap")].groupby(["measure", "K"]).quad_coef.mean().round(2)
    print("quadratic coefficient, epoch 20, gap:\n" + last.unstack("measure").to_string())
    print(f"wrote 2 tables and 4 figures to {OUT}/")


if __name__ == "__main__":
    main()
