"""Answer the two K-sweep questions from the RSA of the CLIP-PCA models (slide 3, row 3 setup, BatchNorm re-estimated).

  Q1  Do infants (2-month, 9-month) align best with models trained on coarser objectives (small K)?
  Q2  Do adults align equally well with coarse (K = 2..64) and fine (K = 1000) models?

Inputs   results/pca_clip/rsa_K<K>_bnimagenet_seed<S>.csv   (rsa_checkpoints_paper.py; K = 1000 is row 3 itself)
         cache/model_rdms/...npz                             (model RDMs, for the bootstrap)
Measure  raw RSA (Spearman rho). Each question compares models within ONE age group, so no noise-ceiling
         correction is needed; levels are NOT compared across age groups (infant data is noisier, so infant rho is
         lower for every model).
Main     epoch 20, layer fc2 (as in earlier weeks); the best layer and each run's peak epoch are supplements.
CIs      1000 bootstrap resamples of the 36 images (pairs of an image with itself dropped, as rsa_bootstrap_ci);
         the same resample for every model, so differences between K are paired. Seeds are averaged first.

Outputs (results/pca_clip/)
  summary_epoch20.csv     mean and sd over seeds of rho, per K x age group x region, for fc2 and the best layer
  summary_peak.csv        the same for each run's peak epoch (fc2)
  q1_infants.csv          per infant group x region: best K, bootstrap share of each K being best, slope of rho
                          against log2 K with 95% CI (negative slope = coarser is better)
  q2_adults.csv           per region x K: rho(K) - rho(1000) with 95% CI; 'equal' if the CI lies within +-0.05
  rsa_vs_K_fc2.png, rsa_vs_K_bestlayer.png   rho against log2 K, one line per age group, one panel per region
Usage:   ./venv/bin/python analyze_pca_clip.py [--n-boot 1000]
Works on partial results: K values without data yet are left out.
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from rsa_lib import AGE_GROUPS, load_brain_rdms

OUT = "results/pca_clip"
MAIN_REGIONS = ["wholebrain", "EVC", "V1", "LOC", "VVC"]
GROUP_NAMES = {"twomonth": "2-month", "ninemonth": "9-month", "adult": "adult"}
COLORS = {"twomonth": "#d1495b", "ninemonth": "#edae49", "adult": "#00798c"}
EQUIV = 0.05

p = argparse.ArgumentParser()
p.add_argument("--n-boot", type=int, default=1000)
args = p.parse_args()

df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/rsa_K*_bnimagenet_seed*.csv"))], ignore_index=True)
Ks = sorted(int(k) for k in df.K.unique())
final = df[df.epoch == 20]
print(f"K values with data: {Ks}; runs at epoch 20: {final.groupby('K').seed.nunique().to_dict()}")

# ------------------------------------------------------------------ descriptive tables
fc2 = final[final.layer == "fc2"].assign(layer_choice="fc2")
best = (final.loc[final.groupby(["K", "seed", "region", "group"]).rho.idxmax()].assign(layer_choice="best"))
summ = (pd.concat([fc2, best]).groupby(["layer_choice", "K", "group", "region"]).rho
        .agg(["mean", "std", "count"]).reset_index())
summ.to_csv(f"{OUT}/summary_epoch20.csv", index=False)

peak = (df[df.layer == "fc2"].groupby(["K", "seed", "region", "group"]).rho.max().reset_index()
        .groupby(["K", "group", "region"]).rho.agg(["mean", "std", "count"]).reset_index())
peak.to_csv(f"{OUT}/summary_peak.csv", index=False)

untrained = df[(df.epoch == 0) & (df.layer == "fc2")].groupby(["group", "region"]).rho.mean()

# ------------------------------------------------------------------ bootstrap (fc2, epoch 20)
brain = load_brain_rdms()
for g in AGE_GROUPS:
    if os.path.exists(f"data/brain_rdms_wholebrain/{g}.npy"):
        brain[g]["wholebrain"] = np.load(f"data/brain_rdms_wholebrain/{g}.npy")


def model_rdms(k):
    """fc2 RDMs at epoch 20 of every seed of K."""
    out = []
    for f in sorted(glob.glob(f"cache/model_rdms/*_cfg{k}_seed*_bnimagenet_epoch20.npz")):
        if k == 1000 and "alexnet_paper_recipe" not in f:
            continue
        out.append(np.load(f)["fc2"])
    return out


rdms = {k: model_rdms(k) for k in Ks}
Ks_boot = [k for k in Ks if rdms[k]]
rng = np.random.default_rng(0)
n = 36
a, b = np.triu_indices(n, k=1)
samples = []
for _ in range(args.n_boot):
    idx = rng.integers(0, n, n)
    keep = idx[a] != idx[b]
    samples.append((idx[a][keep], idx[b][keep]))
samples.insert(0, (a, b))  # sample 0 = the original data (point estimate)


def spearman_many(model_vecs, brain_vec):
    """Spearman rho of each row of model_vecs with brain_vec."""
    rb = rankdata(brain_vec)
    rb = (rb - rb.mean()) / rb.std()
    rm = rankdata(model_vecs, axis=1)
    rm = (rm - rm.mean(1, keepdims=True)) / rm.std(1, keepdims=True)
    return (rm * rb).mean(1)


logk = np.log2(np.array(Ks_boot, dtype=float))
q1_rows, q2_rows = [], []
boot = {}  # (group, region) -> array (n_samples, n_K) of seed-mean rho
for g in AGE_GROUPS:
    for region in MAIN_REGIONS:
        if region not in brain[g]:
            continue
        bm = brain[g][region]
        res = np.zeros((len(samples), len(Ks_boot)))
        for s, (ia, ib) in enumerate(samples):
            bv = bm[ia, ib]
            for j, k in enumerate(Ks_boot):
                res[s, j] = spearman_many(np.stack([m[ia, ib] for m in rdms[k]]), bv).mean()
        boot[(g, region)] = res
        point, dist = res[0], res[1:]
        # one slope per sample; needs at least 3 K values to mean anything
        slope = np.polyfit(logk, res.T, 1)[0] if len(Ks_boot) >= 3 else np.full(len(samples), np.nan)
        if g != "adult":
            best_k = np.array(Ks_boot)[dist.argmax(1)]
            row = dict(group=g, region=region, best_K=Ks_boot[int(point.argmax())],
                       slope_per_doubling=slope[0], slope_lo=np.percentile(slope[1:], 2.5),
                       slope_hi=np.percentile(slope[1:], 97.5))
            row |= {f"share_best_K{k}": float(np.mean(best_k == k)) for k in Ks_boot}
            q1_rows.append(row)
        else:
            if 1000 not in Ks_boot:
                continue
            j1000 = Ks_boot.index(1000)
            for j, k in enumerate(Ks_boot):
                if k == 1000:
                    continue
                d = dist[:, j] - dist[:, j1000]
                lo, hi = np.percentile(d, [2.5, 97.5])
                q2_rows.append(dict(region=region, K=k, rho_K=point[j], rho_1000=point[j1000],
                                    diff=point[j] - point[j1000], diff_lo=lo, diff_hi=hi,
                                    equal=bool(lo > -EQUIV and hi < EQUIV), K_better=bool(lo > 0), K_worse=bool(hi < 0)))
            q2_rows.append(dict(region=region, K="slope", diff=slope[0],
                                diff_lo=np.percentile(slope[1:], 2.5), diff_hi=np.percentile(slope[1:], 97.5)))

pd.DataFrame(q1_rows).to_csv(f"{OUT}/q1_infants.csv", index=False)
pd.DataFrame(q2_rows).to_csv(f"{OUT}/q2_adults.csv", index=False)


# ------------------------------------------------------------------ figures
def figure(layer_choice, fname):
    regions = [r for r in MAIN_REGIONS if r in summ.region.unique()]
    fig, axes = plt.subplots(1, len(regions), figsize=(3.3 * len(regions), 3.4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, region in zip(axes, regions):
        for g in AGE_GROUPS:
            d = summ[(summ.layer_choice == layer_choice) & (summ.group == g) & (summ.region == region)].sort_values("K")
            if not len(d):
                continue
            x = np.log2(d.K.astype(float))
            ax.errorbar(x, d["mean"], yerr=d["std"].fillna(0), marker="o", ms=4, capsize=2, color=COLORS[g],
                        label=GROUP_NAMES[g])
            if (g, region) in untrained.index:
                ax.axhline(untrained[(g, region)], color=COLORS[g], ls=":", lw=1)
            if (g, region) in boot and layer_choice == "fc2":
                lo, hi = np.percentile(boot[(g, region)][1:], [2.5, 97.5], axis=0)
                ax.fill_between(np.log2(np.array(Ks_boot, float)), lo, hi, color=COLORS[g], alpha=0.08, lw=0)
        ax.set_xticks(np.log2(np.array(Ks, float)))
        ax.set_xticklabels([str(k) for k in Ks], fontsize=8)
        ax.set_title("whole brain (infants only)" if region == "wholebrain" else region, fontsize=10)
        ax.set_xlabel("number of training classes K")
        ax.axhline(0, color="0.7", lw=0.6)
    axes[0].set_ylabel(f"RSA (Spearman rho), {'fc2' if layer_choice == 'fc2' else 'best layer'}, epoch 20")
    handles = [plt.Line2D([], [], color=COLORS[g], marker="o", label=GROUP_NAMES[g]) for g in AGE_GROUPS]
    handles.append(plt.Line2D([], [], color="0.4", ls=":", label="untrained network (epoch 0)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("CustomCNN on CLIP-PCA labels, BatchNorm re-estimated (row 3 setup); K = 1000 is row 3. "
                 "Dots: mean of 3 seeds ± sd; band: 95% bootstrap CI over images; dotted: untrained network. "
                 "Compare within an age group only.", fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(f"{OUT}/{fname}", dpi=150)
    plt.close(fig)


figure("fc2", "rsa_vs_K_fc2.png")
figure("best", "rsa_vs_K_bestlayer.png")
print(pd.DataFrame(q1_rows)[["group", "region", "best_K", "slope_per_doubling", "slope_lo", "slope_hi"]].round(3).to_string(index=False)
      if q1_rows else "Q1: no data")
print(pd.DataFrame(q2_rows).round(3).to_string(index=False) if q2_rows else "Q2: needs K = 1000 and at least one coarse K")
