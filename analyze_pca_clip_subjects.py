"""Noise ceilings, ceiling-normalised RSA and across-SUBJECT CIs / tests for the CLIP-PCA K sweep (advisor steps 1-3).

Last week (analyze_pca_clip.py) the CIs resampled the 36 IMAGES. Here the uncertainty comes from the SUBJECTS
(adults: 17; infants ROI: 44 nine-month, 101 two-month; infants whole brain: 36 / 83), with the 36 images and the
trained networks fixed. Both kinds of uncertainty are valid; they answer different questions.

Why not one RSA score per subject: a subject's own matrix is dominated by within-run noise, and a "subject vs the
rest" matrix shares the other subjects between all scores (the naive across-subject SE is about half the true one).
So the statistic stays the number already reported, rho = Spearman(model RDM, group brain RDM) averaged over the 3
seeds, and its uncertainty is estimated by leaving out one subject at a time (delete-one jackknife of the whole
pipeline, including the ceiling). The group brain RDM for subject weights w is built in build_subject_pairs.py.

  Noise ceiling      split the subjects into two halves with no subject in both, build a group RDM from each
                     half, r_half = mean Spearman between the two over random splits (1000; 200 fixed splits
                     inside every jackknife round); Spearman-Brown r = 2 r_half / (1 + r_half); ceiling = sqrt(r).
                     This is the ceiling for exactly the group-RDM number reported. nc_ok is False when the
                     one-sided 95% lower bound of r_half is not above 0 (no normalisation, nothing is clipped).
  Normalisation      rho_norm = rho / ceiling, with the ceiling recomputed in every jackknife round. A ceiling common
                     to all K cannot change comparisons between K, so every TEST uses the raw rho.
  CI, tests          SE = sqrt((n-1)/n * sum((theta_(-s) - mean)^2)); CI = estimate +- t(n-1, .975) SE;
                     p from t(n-1). Tests: each K against 0 (one-sided, fc2), each K against K = 1000 (two-sided,
                     paired), slope of rho per doubling of K (Q1, two-sided), Q2 'equal' = CI within +-0.05 (as
                     last week) plus a TOST p. Benjamini-Hochberg per age group within each family: the 5 main
                     regions (whole brain, EVC, V1, LOC, VVC) over K are one family; the other 10 ROIs are a separate
                     exploratory family; the per-epoch tests (all 21 epochs) are their own families.
  se_boot            cross-check: SD of rho over 200 bootstrap resamples of the subjects (epoch 20).

Inputs   data/brain_subject_pairs/*.npz       (build_subject_pairs.py)
         cache/model_rdms/*_bnimagenet_epoch<E>.npz   (model RDMs of all 21 epochs, 7 K x 3 seeds)
         results/pca_clip/summary_epoch20.csv         (only for the consistency check)
Outputs (results/pca_clip/, all new files)
  noise_ceiling.csv            per age group x region: n subjects, r_half with SE and CI, ceiling, nc_ok
  subjects_rsa.csv             epoch 20, fc2 and best layer: rho (= summary_epoch20.csv), subject SE and CI, p,
                               corrected p, sd over seeds, normalised rho with CI
  subjects_slopes.csv          Q1: slope of rho per doubling of K, with subject CI and p
  subjects_K_vs_1000.csv       Q2: rho(K) - rho(1000), with subject CI, p, equal, TOST p
  subjects_rsa_epochs.csv      fc2 at every epoch 0-20: rho, CI, normalised rho, p vs 0 and vs K = 1000
  rsa_vs_K_fc2_subjects.png, rsa_vs_K_fc2_normalised.png, rsa_over_training_subjects.png
Usage:   ./venv/bin/python analyze_pca_clip_subjects.py [--self-test] [--n-boot 200]
CPU only, 4 threads, about 10 minutes.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")  # shared machine

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, rankdata
from scipy.stats import t as tdist

OUT = "results/pca_clip"
PAIRS = "data/brain_subject_pairs"
IU = np.triu_indices(36, k=1)
NV = len(IU[0])  # 630 image pairs
KS = [2, 4, 8, 16, 32, 64, 1000]
SEEDS = [1, 2, 3]
N_EPOCHS = 21
LAYERS = ["conv1", "conv2", "conv3", "conv4", "conv5", "fc1", "fc2"]
FC2 = LAYERS.index("fc2")
GROUPS = ["twomonth", "ninemonth", "adult"]
GROUP_NAMES = {"twomonth": "2-month", "ninemonth": "9-month", "adult": "adult"}
MAIN_REGIONS = ["wholebrain", "EVC", "V1", "LOC", "VVC"]
ALL_ROIS = ["V1", "V2dv", "V3v", "hV4", "VO1", "PHC", "FG2", "FG4", "LOCla", "LOClp", "LOC", "LO", "EVC", "VVC"]
EQUIV = 0.05
N_SPLITS_FULL, N_SPLITS_JACK = 1000, 200
CX = np.log2(KS) - np.log2(KS).mean()  # centred log2 K, for the slope per doubling
COLORS = {"twomonth": "#d1495b", "ninemonth": "#edae49", "adult": "#00798c"}
K_COLORS = {2: "#f47230", 4: "#00b894", 8: "#6a4ce2", 16: "#f2a600", 32: "#ee7fac", 64: "#008a17", 1000: "#257de0"}
K_MARKERS = {2: "o", 4: "s", 8: "^", 16: "D", 32: "v", 64: "P", 1000: "X"}


# ------------------------------------------------------------------------------ basics
def zrank(x):
    """Rank-transform rows, centre and scale to unit length: a dot product of two rows is their Spearman rho."""
    r = rankdata(x, axis=-1)
    r = r - r.mean(-1, keepdims=True)
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


class Pairs:
    """Per-subject-pair sums P and counts N of one region (see build_subject_pairs.py); builds group matrices."""

    def __init__(self, P, N, ps, pt, n):
        self.n, self.ps, self.pt = n, ps, pt
        self.PN = np.hstack([P, N.astype(np.float64)])                     # (n_pairs, 2*630)
        self.full = np.zeros((n, n, 2 * NV))                                 # symmetric lookup, zero diagonal
        self.full[ps, pt] = self.PN
        self.full[pt, ps] = self.PN

    def num(self, W, chunk=256):
        """W (m, n) subject weights -> (m, 1260): sum over subject pairs of w_s w_t [P | N]."""
        out = np.empty((len(W), 2 * NV))
        for i in range(0, len(W), chunk):
            w = W[i:i + chunk]
            out[i:i + chunk] = (w[:, self.ps] * w[:, self.pt]) @ self.PN
        return out


def similarity(num):
    """(m, 1260) sums -> (m, 630) group similarity P / N. A pair without any data (rare) gets the row mean."""
    with np.errstate(divide="ignore", invalid="ignore"):
        g = num[:, :NV] / num[:, NV:]
    bad = ~np.isfinite(g)
    if bad.any():
        g = np.where(bad, np.nanmean(np.where(bad, np.nan, g), axis=1, keepdims=True), g)
    return g


def split_labels(rng, m, n):
    """m random partitions of n subjects into two halves (0 / 1)."""
    base = np.array([0] * (n // 2) + [1] * (n - n // 2))
    return rng.permuted(np.tile(base, (m, 1)), axis=1)


def split_half(pr, labels, jack):
    """Mean Spearman between the group RDMs of the two halves, over the partitions in `labels`; with jack=True also
    the same quantity with each subject left out in turn (the subject is dropped from its half)."""
    mA = (labels == 0).astype(float)
    mB = 1.0 - mA
    nA, nB = pr.num(mA), pr.num(mB)

    def mean_r(a, b):
        return (zrank(-similarity(a)) * zrank(-similarity(b))).sum(1).mean()

    r_full = mean_r(nA, nB)
    if not jack:
        return r_full, None
    r_j = np.empty(pr.n)
    for s in range(pr.n):
        inA = mA[:, s] > 0
        a2, b2 = nA.copy(), nB.copy()
        a2[inA] -= mA[inA] @ pr.full[s]        # s was in half A: remove its pairs with the rest of A
        b2[~inA] -= mB[~inA] @ pr.full[s]
        r_j[s] = mean_r(a2, b2)
    return r_full, r_j


def ceiling(r):
    """Spearman-Brown corrected, square-rooted split-half correlation; NaN if r <= 0."""
    r = np.asarray(r, float)
    with np.errstate(invalid="ignore"):
        return np.where(r > 0, np.sqrt(2 * r / (1 + r)), np.nan)


def jack_se(theta_j):
    n = len(theta_j)
    return np.sqrt((n - 1) / n * ((theta_j - theta_j.mean(0)) ** 2).sum(0))


def derive(rho, nc):
    """rho (R, 7 K, 3 seeds, 21 epochs, 7 layers) over R replicates, nc (R,) -> statistics (leading axis R)."""
    fc2 = rho[..., FC2].mean(2)                         # (R, 7, 21)   mean over seeds
    best = rho[:, :, :, N_EPOCHS - 1, :].max(-1).mean(2)  # (R, 7)       best layer per seed, epoch 20
    denom = CX @ CX
    return dict(fc2=fc2, best=best,
                d_fc2=fc2[:, :6] - fc2[:, 6:], d_best=best[:, :6] - best[:, 6:],
                s_fc2=np.einsum("rke,k->re", fc2, CX) / denom, s_best=best @ CX / denom,
                n_fc2=fc2 / nc[:, None, None], n_best=best / nc[:, None])


def analyze_region(pr, Mz, rng, n_boot=0):
    """Everything for one (age group, region). Returns dict with point estimates, jackknife SEs, ceilings."""
    n = pr.n
    W = np.vstack([np.ones((1, n)), 1.0 - np.eye(n)])   # row 0: all subjects, row s+1: subject s left out
    rho = (-zrank(similarity(pr.num(W)))) @ Mz.T        # Spearman(model, brain dissimilarity = -similarity)
    rho = rho.reshape(n + 1, len(KS), len(SEEDS), N_EPOCHS, len(LAYERS))

    labels = split_labels(rng, N_SPLITS_FULL, n)
    r_full, _ = split_half(pr, labels, jack=False)
    r_200, r_j = split_half(pr, labels[:N_SPLITS_JACK], jack=True)
    nc = np.concatenate([ceiling([r_full]), ceiling(r_j)])
    se_r = jack_se(r_j)
    tcrit = tdist.ppf(0.975, n - 1)
    nc_ok = bool(r_full - tdist.ppf(0.95, n - 1) * se_r > 0)
    stats = derive(rho, nc if nc_ok else np.full(n + 1, np.nan))
    res = dict(n=n, r_half=r_full, r_half_se=se_r, nc=nc[0], nc_se=jack_se(nc[1:]) if nc_ok else np.nan, nc_ok=nc_ok,
               tcrit=tcrit, point={k: v[0] for k, v in stats.items()},
               se={k: jack_se(v[1:]) for k, v in stats.items()},
               seed_rho=rho[0])                           # (7, 3, 21, 7) per seed, for sd_seed
    if n_boot:
        Wb = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(float)
        rb = ((-zrank(similarity(pr.num(Wb)))) @ Mz.T).reshape(n_boot, len(KS), len(SEEDS), N_EPOCHS, len(LAYERS))
        sb = derive(rb, np.ones(n_boot))
        res["se_boot"] = {"fc2": sb["fc2"].std(0, ddof=1)[:, N_EPOCHS - 1], "best": sb["best"].std(0, ddof=1)}
    return res


# ------------------------------------------------------------------------------ data
def load_models():
    """Model RDM upper triangles (7 K, 3 seeds, 21 epochs, 7 layers, 630) -> rank-standardised (3087, 630)."""
    M = np.empty((len(KS), len(SEEDS), N_EPOCHS, len(LAYERS), NV), np.float32)
    for i, k in enumerate(KS):
        run = "alexnet_paper_recipe" if k == 1000 else "customcnn_pca_clip2012"
        for j, s in enumerate(SEEDS):
            for e in range(N_EPOCHS):
                z = np.load(f"cache/model_rdms/{run}_cfg{k}_seed{s}_bnimagenet_epoch{e}.npz")
                for li, name in enumerate(LAYERS):
                    M[i, j, e, li] = z[name][IU]
    return zrank(M.reshape(-1, NV).astype(np.float64))


def region_data(group):
    """Yield (region, Pairs) for every region of an age group (ROIs, plus whole brain for infants)."""
    for source in ("rois", "wholebrain"):
        path = f"{PAIRS}/{group}_{source}.npz"
        if not os.path.exists(path):
            continue
        z = np.load(path)
        regions = list(z["regions"])
        n = int(z["subject_ids"].shape[0])
        P, N = z["P"], z["N"]
        for i, r in enumerate(regions):
            yield r, Pairs(P[i], N[i], z["pair_s"], z["pair_t"], n)


# ------------------------------------------------------------------------------ tables
def ci(theta, se, tcrit):
    return theta - tcrit * se, theta + tcrit * se


def p_one_sided(theta, se, n):
    return tdist.sf(theta / se, n - 1)


def p_two_sided(theta, se, n):
    return 2 * tdist.sf(np.abs(theta / se), n - 1)


def tost_p(theta, se, n, margin=EQUIV):
    return max(tdist.sf((theta + margin) / se, n - 1), tdist.cdf((theta - margin) / se, n - 1))


def rows_for_region(group, region, res):
    """Records for the four tables from one analyze_region result."""
    n, tc, pt, se = res["n"], res["tcrit"], res["point"], res["se"]
    base = dict(group=group, region=region, n_subjects=n,
                family="main" if region in MAIN_REGIONS else "other")
    rsa, slopes, k1000, epochs = [], [], [], []
    nc_ok = res["nc_ok"]
    last = N_EPOCHS - 1
    seed_fc2 = res["seed_rho"][:, :, last, FC2]                 # (7, 3)
    seed_best = res["seed_rho"][:, :, last, :].max(-1)          # (7, 3)
    for choice, seed_v in (("fc2", seed_fc2), ("best", seed_best)):
        theta = pt["fc2"][:, last] if choice == "fc2" else pt["best"]
        s_ = se["fc2"][:, last] if choice == "fc2" else se["best"]
        nth = pt["n_fc2"][:, last] if choice == "fc2" else pt["n_best"]
        nse = se["n_fc2"][:, last] if choice == "fc2" else se["n_best"]
        for i, k in enumerate(KS):
            lo, hi = ci(theta[i], s_[i], tc)
            nlo, nhi = ci(nth[i], nse[i], tc)
            rsa.append(base | dict(layer_choice=choice, K=k, rho=theta[i], se=s_[i], ci_lo=lo, ci_hi=hi,
                                   p_vs0=p_one_sided(theta[i], s_[i], n) if choice == "fc2" else np.nan,
                                   sd_seed=seed_v[i].std(ddof=1), seeds_same_sign=bool(np.all(seed_v[i] > 0) or np.all(seed_v[i] < 0)),
                                   se_boot=res["se_boot"][choice][i] if "se_boot" in res else np.nan,
                                   nc=res["nc"], nc_ok=nc_ok,
                                   rho_norm=nth[i] if nc_ok else np.nan, norm_lo=nlo if nc_ok else np.nan,
                                   norm_hi=nhi if nc_ok else np.nan))
        slope = pt["s_fc2"][last] if choice == "fc2" else pt["s_best"]
        sslope = se["s_fc2"][last] if choice == "fc2" else se["s_best"]
        lo, hi = ci(slope, sslope, tc)
        slopes.append(base | dict(layer_choice=choice, slope_per_doubling=slope, se=sslope, ci_lo=lo, ci_hi=hi,
                                  p=p_two_sided(slope, sslope, n)))
        diff = pt["d_fc2"][:, last] if choice == "fc2" else pt["d_best"]
        sdiff = se["d_fc2"][:, last] if choice == "fc2" else se["d_best"]
        for i, k in enumerate(KS[:-1]):
            lo, hi = ci(diff[i], sdiff[i], tc)
            k1000.append(base | dict(layer_choice=choice, K=k, diff=diff[i], se=sdiff[i], ci_lo=lo, ci_hi=hi,
                                     p=p_two_sided(diff[i], sdiff[i], n), equal=bool(lo > -EQUIV and hi < EQUIV),
                                     tost_p=tost_p(diff[i], sdiff[i], n)))
    for i, k in enumerate(KS):
        for e in range(N_EPOCHS):
            th, s_ = pt["fc2"][i, e], se["fc2"][i, e]
            lo, hi = ci(th, s_, tc)
            nth, nse = pt["n_fc2"][i, e], se["n_fc2"][i, e]
            nlo, nhi = ci(nth, nse, tc)
            row = base | dict(K=k, epoch=e, rho=th, se=s_, ci_lo=lo, ci_hi=hi, p_vs0=p_one_sided(th, s_, n),
                              nc=res["nc"], nc_ok=nc_ok, rho_norm=nth if nc_ok else np.nan,
                              norm_lo=nlo if nc_ok else np.nan, norm_hi=nhi if nc_ok else np.nan)
            if k != 1000:
                d, sd = pt["d_fc2"][i, e], se["d_fc2"][i, e]
                row |= dict(diff_vs1000=d, diff_se=sd, diff_p=p_two_sided(d, sd, n))
            epochs.append(row)
    ceil = base | dict(r_half=res["r_half"], r_half_se=res["r_half_se"],
                       r_half_lo=res["r_half"] - tc * res["r_half_se"], r_half_hi=res["r_half"] + tc * res["r_half_se"],
                       nc=res["nc"] if nc_ok else np.nan, nc_se=res["nc_se"], nc_ok=nc_ok)
    return rsa, slopes, k1000, epochs, ceil


def add_fdr(df, family_cols, p_col, out_col):
    df[out_col] = np.nan
    for _, idx in df.groupby(family_cols).groups.items():
        p = df.loc[idx, p_col].to_numpy(float)
        ok = np.isfinite(p)
        if ok.any():
            q = np.full(len(p), np.nan)
            q[ok] = false_discovery_control(p[ok], method="bh")
            df.loc[idx, out_col] = q
    return df


# ------------------------------------------------------------------------------ figures
def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="0.8", lw=0.6)


def fig_vs_K(rsa, value, lo, hi, ylabel, fname, note):
    d0 = rsa[(rsa.layer_choice == "fc2")]
    fig, axes = plt.subplots(1, len(MAIN_REGIONS), figsize=(3.4 * len(MAIN_REGIONS), 3.6))
    for ax, region in zip(axes, MAIN_REGIONS):
        style_axes(ax)
        shown = False
        for g in GROUPS:
            d = d0[(d0.group == g) & (d0.region == region)].sort_values("K")
            d = d[np.isfinite(d[value])]
            if not len(d):
                continue
            shown = True
            x = np.log2(d.K.astype(float))
            ax.errorbar(x, d[value], yerr=[d[value] - d[lo], d[hi] - d[value]], marker="o", ms=4, capsize=2,
                        color=COLORS[g], label=GROUP_NAMES[g])
        ax.set_xticks(np.log2(KS))
        ax.set_xticklabels([str(k) for k in KS], fontsize=8)
        ax.set_xlabel("number of training classes K")
        ax.set_title("whole brain (infants)" if region == "wholebrain" else region, fontsize=10)
        if not shown:
            ax.text(0.5, 0.5, "ceiling not estimable", ha="center", va="center", transform=ax.transAxes, color="0.4")
    axes[0].set_ylabel(ylabel)
    handles = [plt.Line2D([], [], color=COLORS[g], marker="o", label=GROUP_NAMES[g]) for g in GROUPS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(note, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(f"{OUT}/{fname}", dpi=150)
    plt.close(fig)


def fig_over_training(epochs):
    fig, axes = plt.subplots(len(GROUPS), len(MAIN_REGIONS), figsize=(3.4 * len(MAIN_REGIONS), 3.0 * len(GROUPS)),
                             sharex=True)
    for i, g in enumerate(GROUPS):
        for j, region in enumerate(MAIN_REGIONS):
            ax = axes[i, j]
            d = epochs[(epochs.group == g) & (epochs.region == region)]
            if not len(d):
                ax.axis("off")
                continue
            style_axes(ax)
            for k in KS:
                s = d[d.K == k].sort_values("epoch")
                ax.fill_between(s.epoch, s.ci_lo, s.ci_hi, color=K_COLORS[k], alpha=0.15, lw=0)
                ax.plot(s.epoch, s.rho, color=K_COLORS[k], marker=K_MARKERS[k], ms=3, lw=1.2,
                        label=f"K = {k}" if (i, j) == (0, 0) else None)
            if i == 0:
                ax.set_title("whole brain (infants)" if region == "wholebrain" else region, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{GROUP_NAMES[g]}\nRSA (fc2)")
            if i == len(GROUPS) - 1:
                ax.set_xlabel("epoch")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=7, fontsize=9, frameon=False)
    fig.suptitle("RSA over training; bands: 95% CI across subjects (leave-one-subject-out), mean of 3 seeds. "
                 "Compare within an age group only.", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(f"{OUT}/rsa_over_training_subjects.png", dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------------------ main
def main(n_boot):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    Mz = load_models()
    print(f"model RDMs loaded: {Mz.shape}", flush=True)
    rng = np.random.default_rng(0)
    rsa, slopes, k1000, epochs, ceils = [], [], [], [], []
    for g in GROUPS:
        for region, pr in region_data(g):
            res = analyze_region(pr, Mz, rng, n_boot=n_boot)
            r_, s_, k_, e_, c_ = rows_for_region(g, region, res)
            rsa += r_; slopes += s_; k1000 += k_; epochs += e_; ceils.append(c_)
            print(f"{g:9s} {region:11s} n={pr.n:3d}  r_half={res['r_half']:.3f}  ceiling="
                  f"{res['nc']:.3f}  ok={res['nc_ok']}   ({time.time() - t0:.0f}s)", flush=True)
    rsa, slopes, k1000, epochs, ceils = map(pd.DataFrame, (rsa, slopes, k1000, epochs, ceils))

    add_fdr(rsa, ["group", "family", "layer_choice"], "p_vs0", "p_vs0_fdr")
    add_fdr(slopes, ["group", "family", "layer_choice"], "p", "p_fdr")
    add_fdr(k1000, ["group", "family", "layer_choice"], "p", "p_fdr")
    add_fdr(epochs, ["group", "family"], "p_vs0", "p_vs0_fdr")
    add_fdr(epochs, ["group", "family"], "diff_p", "diff_p_fdr")

    # consistency with last week: rho must equal summary_epoch20.csv (same rho, same seeds)
    old = pd.read_csv(f"{OUT}/summary_epoch20.csv")
    m = rsa.merge(old, on=["layer_choice", "K", "group", "region"], how="inner")
    err = (m.rho - m["mean"]).abs()
    print(f"consistency with summary_epoch20.csv: {len(m)} of {len(rsa)} rows compared, max |diff| = {err.max():.2e}")
    assert len(m) > 0.9 * len(rsa) and err.max() < 1e-3, "rho does not reproduce summary_epoch20.csv"

    ceils.to_csv(f"{OUT}/noise_ceiling.csv", index=False)
    rsa.to_csv(f"{OUT}/subjects_rsa.csv", index=False)
    slopes.to_csv(f"{OUT}/subjects_slopes.csv", index=False)
    k1000.to_csv(f"{OUT}/subjects_K_vs_1000.csv", index=False)
    epochs.to_csv(f"{OUT}/subjects_rsa_epochs.csv", index=False)

    ep20 = epochs[epochs.epoch == N_EPOCHS - 1].assign(layer_choice="fc2")
    fig_vs_K(rsa, "rho", "ci_lo", "ci_hi", "RSA (Spearman rho), fc2, epoch 20", "rsa_vs_K_fc2_subjects.png",
             "Mean of 3 seeds; error bars: 95% CI across subjects (leave-one-subject-out), images and networks fixed. "
             "Compare within an age group only.")
    fig_vs_K(rsa, "rho_norm", "norm_lo", "norm_hi", "RSA / noise ceiling, fc2, epoch 20",
             "rsa_vs_K_fc2_normalised.png",
             "RSA divided by the split-half noise ceiling of each region and age group; 95% CI across subjects "
             "includes the ceiling's uncertainty; regions without a usable ceiling are left out.")
    fig_over_training(epochs)
    print(f"done in {time.time() - t0:.0f}s")
    print(ceils[["group", "region", "n_subjects", "r_half", "nc", "nc_ok"]].round(3).to_string(index=False))
    q = slopes[(slopes.layer_choice == "fc2") & (slopes.family == "main")]
    print(q[["group", "region", "slope_per_doubling", "ci_lo", "ci_hi", "p", "p_fdr"]].round(4).to_string(index=False))


# ------------------------------------------------------------------------------ self-test
def synth(rng, n, truth, sd_subj, sd_pair):
    """pair (s,t) similarity = truth + e_s + e_t + noise: subject effects shared by all pairs of a subject."""
    ps, pt = np.triu_indices(n, k=1)
    e = rng.normal(0, sd_subj, (n, NV))
    P = truth + e[ps] + e[pt] + rng.normal(0, sd_pair, (len(ps), NV))
    return Pairs(P, np.ones_like(P, dtype=np.uint8), ps, pt, n)


def self_test():
    """Simulations with known signal and noise: ceiling, normalisation, jackknife SE and CI coverage."""
    rng = np.random.default_rng(1)
    n, n_sim = 24, 120
    truth = rng.normal(0, 1, NV)
    model_perfect = -truth                      # dissimilarity of the true similarity
    model_noisy = -(truth + rng.normal(0, 1.5, NV))
    rho_p, rho_n, nc_l, true_corr, se_n, ci_cover = [], [], [], [], [], []
    for _ in range(n_sim):
        pr = synth(rng, n, truth, sd_subj=2.0, sd_pair=1.0)
        W = np.vstack([np.ones((1, n)), 1 - np.eye(n)])
        G = similarity(pr.num(W))
        Mz = zrank(np.vstack([model_perfect, model_noisy]))
        rho = (-zrank(G)) @ Mz.T                # (n+1, 2)
        rho_p.append(rho[0, 0]); rho_n.append(rho[0, 1])
        se_n.append(jack_se(rho[1:, 1]))
        ci_cover.append((rho[0, 1], jack_se(rho[1:, 1])))
        labels = split_labels(rng, 200, n)
        r, _ = split_half(pr, labels, jack=False)
        nc_l.append(ceiling([r])[0])
        true_corr.append(zrank(G[0]) @ zrank(truth))
    rho_p, rho_n, nc_l, true_corr = map(np.array, (rho_p, rho_n, nc_l, true_corr))
    print(f"[ceiling]   mean split-half ceiling {nc_l.mean():.3f}   true corr(group RDM, noise-free truth) "
          f"{true_corr.mean():.3f}")
    assert abs(nc_l.mean() - true_corr.mean()) < 0.05, "ceiling does not match the true correlation with the truth"
    print(f"[normalise] perfect model: rho {rho_p.mean():.3f} / ceiling {nc_l.mean():.3f} = {rho_p.mean() / nc_l.mean():.3f}")
    assert abs(rho_p.mean() / nc_l.mean() - 1) < 0.08, "a perfect model should reach about 1 after normalisation"
    mean_se, mc_sd = np.mean(se_n), rho_n.std(ddof=1)
    print(f"[jackknife] mean jackknife SE {mean_se:.4f}   Monte Carlo SD of rho {mc_sd:.4f}   ratio {mean_se / mc_sd:.2f}")
    assert 0.75 < mean_se / mc_sd < 1.3, "jackknife SE does not match the Monte Carlo SD"
    centre, tc = rho_n.mean(), tdist.ppf(0.975, n - 1)
    cover = np.mean([abs(r - centre) <= tc * s for r, s in ci_cover])
    print(f"[coverage]  95% CI covers the true mean rho in {100 * cover:.0f}% of {n_sim} datasets "
          f"(type I error {100 * (1 - cover):.0f}%)")
    assert 0.88 < cover < 0.995, "CI coverage is off"
    # missing data: halves must still work when some pairs have fewer observations
    pr = synth(rng, n, truth, 2.0, 1.0)
    pr2 = Pairs(pr.PN[:, :NV], (rng.random((len(pr.ps), NV)) > 0.2).astype(np.uint8), pr.ps, pr.pt, n)
    r, rj = split_half(pr2, split_labels(rng, 50, n), jack=True)
    assert np.isfinite(r) and np.isfinite(rj).all()
    print("self-test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    self_test() if a.self_test else main(a.n_boot)
