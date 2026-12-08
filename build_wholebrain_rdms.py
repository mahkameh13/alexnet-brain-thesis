"""Whole-brain RDMs for the 2-month and 9-month infants from the public FOUNDCOG voxelwise betas.

FOUNDCOG (OpenNeuro ds006883) ships ROI RDMs only. Its derivatives also contain, per infant fMRI run, whole-brain
betas for the 36 images in an age-specific template space (2-month: 107,146 voxels; 9-month: 113,172), plus their
variance estimates (vcov). There is no adult voxel data in the release, so adults get no whole-brain RDM.

Recipe, following O'Doherty et al. (2025) as far as the release allows:
  * runs the dataset README lists as excluded from the paper's analysis are dropped
  * betas with vcov > 10 are masked (README: "Betas with vcov > 10 were masked from downstream RDM analyses")
  * each voxel's mean over the images is removed in every run (the released ROI RSMs have off-diagonal mean ~0,
    i.e. the pattern common to all images is not in them)
  * across-subject RSM: for every pair of runs from DIFFERENT infants, entry (i, j) is the Pearson correlation over
    voxels between image i in run A and image j in run B (symmetrised as (S + S.T) / 2); the group matrix is the
    mean over all such pairs, like the 'acrosssub' arrays of the released ROI pickles
  * the result is a similarity, so it is negated into a dissimilarity, exactly as load_brain_rdms() does

Masking detail: each image's pattern is z-scored over its own unmasked voxels and masked voxels are set to 0, so a
correlation is the mean product over the voxels unmasked in both runs (one matrix product per run pair). This is
the standard masked-correlation shortcut; it differs from re-z-scoring on each pair's common voxels only through
the ~12% masked betas.

Not identical to the paper: their NICU infants and non-consenting families are not in the public release, and their
exact masks/code are not released (ClionaOD/foundcog_analysis#3).

Usage:  ./venv/bin/python build_wholebrain_rdms.py
Reads   data/foundcog_betas/derivatives/foundcog_glm/betas/sub-*/exemplar/*/..._voxelwise_betas.pickle (download.sh)
Writes  data/brain_rdms_wholebrain/{twomonth,ninemonth}.npy  (36x36 dissimilarity, image order = rdm_xy_labels)
        data/brain_rdms_wholebrain/runs_used.csv
"""
import glob
import importlib
import os
import pickle
import re

import numpy as np
import pandas as pd

from rsa_lib import load_brain_labels, load_brain_rdms, rsa

BETAS = "data/foundcog_betas/derivatives/foundcog_glm/betas"
README = "data/ds006883/README.md"
OUT = "data/brain_rdms_wholebrain"
VCOV_MAX = 10
GROUPS = {"twomonth": "2", "ninemonth": "9"}


class NumpyOnlyUnpickler(pickle.Unpickler):
    """The beta pickles hold only numpy arrays and plain values; refuse anything else (no code execution)."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing {module}.{name}")
        return getattr(importlib.import_module(module.replace("numpy.core", "numpy._core")), name)


def excluded_runs():
    """{(sub, ses, run)} from the README table of runs excluded from the paper's analysis."""
    out = set()
    for line in open(README):
        m = re.match(r"\|\s*(sub-\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", line)
        if m:
            out.add((m[1], int(m[2]), int(m[3])))
    return out


def load_run(path, order):
    """-> (z, mask, present) or None for a file without betas. Some infant runs lack a few of the 36 images
    (trials dropped); those rows are all-masked and `present` marks which images exist."""
    with open(path, "rb") as f:  # public CC0 dataset; numpy-only unpickler above
        runs = NumpyOnlyUnpickler(f).load()["betas_perrun"]
    if not runs:
        return None
    r = runs[0]
    labels = list(r["col_labels"])
    n_vox = r["vol_betas"].shape[0]
    present = np.array([lab in labels for lab in order])
    b = np.full((len(order), n_vox), np.nan, np.float32)
    v = np.full((len(order), n_vox), np.inf, np.float32)
    for i, lab in enumerate(order):
        if present[i]:
            b[i] = r["vol_betas"][:, labels.index(lab)]
            v[i] = r["vol_vcov"][:, labels.index(lab)]
    ok = (v <= VCOV_MAX) & np.isfinite(b)
    b = np.where(ok, b, np.nan)
    # remove each voxel's mean response over the images (the pattern shared by all images, e.g. general task
    # activation); without this every image pair correlates ~0.03-0.05 and image-specific structure is buried.
    # The released ROI RSMs show this was done there too (off-diagonal mean ~0).
    b = b - np.nanmean(b, 0, keepdims=True)
    with np.errstate(invalid="ignore"):
        z = (b - np.nanmean(b, 1, keepdims=True)) / np.nanstd(b, 1, keepdims=True)
    return np.nan_to_num(z).astype(np.float32), ok.astype(np.float32), present


def main():
    os.makedirs(OUT, exist_ok=True)
    order = list(load_brain_labels())
    skip = excluded_runs()
    shipped = load_brain_rdms()
    used = []
    for group, prefix in GROUPS.items():
        runs = []
        for path in sorted(glob.glob(f"{BETAS}/sub-{prefix}*/exemplar/*/*_voxelwise_betas.pickle")):
            sub = re.search(r"(sub-\d+)", path)[1]
            ses, run = map(int, re.search(r"ses-(\d+)_run-(\d+)", path).groups())
            if (sub, ses, run) in skip:
                continue
            runs.append((sub, ses, run, path))
        print(f"{group}: {len(runs)} runs from {len({r[0] for r in runs})} infants", flush=True)
        data = [load_run(p, order) for *_, p in runs]
        runs = [r for r, d in zip(runs, data) if d is not None]
        data = [d for d in data if d is not None]
        print(f"{group}: {len(runs)} runs with betas; runs missing some images: "
              f"{sum(not d[2].all() for d in data)}", flush=True)
        total, count, n_pairs = np.zeros((36, 36)), np.zeros((36, 36)), 0
        for a in range(len(runs)):
            za, ma, pa = data[a]
            for b in range(a + 1, len(runs)):
                if runs[a][0] == runs[b][0]:  # same infant: not an across-subject pair
                    continue
                zb, mb, pb = data[b]
                s = (za @ zb.T) / np.maximum(ma @ mb.T, 1)   # (36, 36) correlations over shared voxels
                valid = np.outer(pa, pb).astype(float)       # image i in run a and image j in run b both exist
                total += s * valid + (s * valid).T           # symmetrised: (i,j) and (j,i) pool both directions
                count += valid + valid.T
                n_pairs += 1
        sim = total / count  # each entry averaged over the run pairs where both images exist
        np.save(f"{OUT}/{group}.npy", -sim)
        used += [dict(group=group, sub=s, ses=se, run=r) for s, se, r, _ in runs]
        check = {roi: rsa(-sim, shipped[group][roi]) for roi in ["EVC", "VVC", "LOC", "V1"]}
        print(f"{group}: {n_pairs} across-subject run pairs; Spearman with the published ROI RDMs: "
              + ", ".join(f"{k} {v:.2f}" for k, v in check.items()), flush=True)
    pd.DataFrame(used).to_csv(f"{OUT}/runs_used.csv", index=False)


if __name__ == "__main__":
    main()
