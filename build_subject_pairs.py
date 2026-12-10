"""Per-subject-pair brain matrices, the input for noise ceilings and across-subject statistics.

The FOUNDCOG ROI pickles store, per ROI, one 36x36 similarity matrix for every pair of runs from DIFFERENT subjects
('acrosssub'), one within-run matrix per run ('withinsub_withinrunrep') and the same-subject run pairs
('withinsub_acrossrunrep'), but no subject IDs. rsa_lib.load_brain_rdms() averages 'acrosssub' into one group
matrix. This script recovers which runs belong to which subject, and sums the pair matrices per pair of SUBJECTS:

    P[s,t] = sum of the matrices of all run pairs (run of s, run of t), NaN counted as 0
    N[s,t] = how many of those entries were finite
    group matrix for subject weights w:  G(w) = sum_{s<t} w_s w_t P[s,t] / sum_{s<t} w_s w_t N[s,t]

With all w = 1 this is exactly the group matrix used so far. Leaving a subject out (w_s = 0) or keeping one half of
the subjects gives the matrices that analyze_pca_clip_subjects.py needs.

How the grouping is recovered (the release is anonymised; nothing is looked up from outside the files)
  * 'acrosssub' is in itertools.combinations(range(n_runs), 2) order over the runs of 'withinsub_withinrunrep', with
    the same-subject pairs left out; 'withinsub_acrossrunrep' holds exactly those left-out pairs, in the same order.
  * Which runs a pair matrix A belongs to is read from a fingerprint: every run has its own noise pattern, visible in
    its within-run matrix W_r. A @ A carries the noise patterns of both runs of the pair, so its upper triangle
    correlates with W_r (minus the mean W over runs) for exactly those two runs. Scores are averaged over the 14 ROIs.
  * Adults: one run per subject (no same-subject pairs), so run = subject.
Checks (the script stops if one fails)
  * the same-subject pairs form complete groups of consecutive runs, in sorted order
  * C(n_runs, 2) - same-subject pairs == number of 'acrosssub' matrices (136 / 1995 / 14108)
  * the number of subjects equals the dataset README: 17 adults, 44 nine-month-olds, 101 two-month-olds
  * the fingerprint of at least 99.9% of the 'acrosssub' matrices names the expected two runs
  * an image missing in a run is missing in every pair matrix of that run
  * G(all w = 1) equals rsa_lib.load_brain_rdms() / data/brain_rdms_wholebrain/*.npy

Infant whole brain: the same sums from the public voxel betas (subject IDs are in the file paths), with the recipe
of build_wholebrain_rdms.py. Adults have no public voxel data, so they are ROI-only.

Usage:  ./venv/bin/python build_subject_pairs.py
Reads   data/brain_rdms/*_exemplar*.pickle, data/foundcog_betas/... (as build_wholebrain_rdms.py)
Writes  data/brain_subject_pairs/{adult,ninemonth,twomonth}_rois.npz, {ninemonth,twomonth}_wholebrain.npz
          regions (R,), pair_s / pair_t (n_pairs,) subject indices with s < t,
          P (R, n_pairs, 630) float64 and N (R, n_pairs, 630) uint8: upper triangles (np.triu_indices(36, 1)),
          run_subject (n_runs,), subject_ids (n_subjects,) (anonymous index for ROIs, sub-XXXX for whole brain)
        data/brain_subject_pairs/subjects.csv   (group, source, n_subjects, n_runs, runs per subject)
CPU only, about 5 minutes, 4 threads.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")  # shared machine

import glob
import itertools
import pickle
import re
import warnings

import numpy as np
import pandas as pd

from build_wholebrain_rdms import BETAS, GROUPS as WB_GROUPS, excluded_runs, load_run
from rsa_lib import AGE_GROUPS, RDM_DIR, load_brain_labels, load_brain_rdms

OUT = "data/brain_subject_pairs"
IU = np.triu_indices(36, k=1)
N_SUBJECTS = {"adult": 17, "ninemonth": 44, "twomonth": 101}  # dataset README
MIN_AGREE = 0.999


def _std_rows(x):
    x = x - x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def fingerprint_scores(d, key, rois):
    """(n_matrices, n_runs): how strongly each pair matrix of d[roi][key] carries each run's noise pattern."""
    total = 0.0
    for r in rois:
        w = d[r]["withinsub_withinrunrep"]
        w = np.nan_to_num(w - np.nanmean(w, axis=0))
        a = np.nan_to_num(d[r][key])
        f = a @ a
        total = total + _std_rows(f[:, IU[0], IU[1]]) @ _std_rows(w[:, IU[0], IU[1]]).T
    return total / len(rois)


def top_two(scores):
    return np.sort(np.argsort(-scores, axis=1)[:, :2], axis=1)


def recover_subjects(d, rois, group):
    """-> run_subject (n_runs,), pairs (n_acrosssub, 2) run indices of every 'acrosssub' matrix. Asserts as it goes."""
    n_runs = len(d[rois[0]]["withinsub_withinrunrep"])
    same_stack = d[rois[0]]["withinsub_acrossrunrep"]
    if same_stack.size:
        same = [tuple(int(v) for v in p) for p in top_two(fingerprint_scores(d, "withinsub_acrossrunrep", rois))]
    else:
        same = []
    assert same == sorted(same) and len(set(same)) == len(same), f"{group}: same-subject pairs not in sorted order"
    # subjects = connected groups of runs
    run_subject = np.arange(n_runs)
    for a, b in same:
        run_subject[run_subject == run_subject[b]] = run_subject[a]
    run_subject = np.unique(run_subject, return_inverse=True)[1]
    sizes = np.bincount(run_subject)
    for s, size in enumerate(sizes):
        runs = np.flatnonzero(run_subject == s)
        assert runs[-1] - runs[0] == size - 1, f"{group}: runs of subject {s} are not consecutive"
        for pair in itertools.combinations(runs.tolist(), 2):
            assert pair in same, f"{group}: subject {s} is not a complete group (pair {pair} missing)"
    assert sum(size * (size - 1) // 2 for size in sizes) == len(same), f"{group}: same-subject pairs do not add up"
    assert len(sizes) == N_SUBJECTS[group], f"{group}: {len(sizes)} subjects, README says {N_SUBJECTS[group]}"

    pairs = np.array([p for p in itertools.combinations(range(n_runs), 2) if run_subject[p[0]] != run_subject[p[1]]])
    n_across = len(d[rois[0]]["acrosssub"])
    assert len(pairs) == n_across, f"{group}: {len(pairs)} expected pairs, {n_across} matrices"

    agree = (top_two(fingerprint_scores(d, "acrosssub", rois)) == pairs).all(1)
    assert agree.mean() >= MIN_AGREE, f"{group}: only {agree.mean():.4f} of the pair fingerprints match"

    # an image missing in a run (its row in the within-run matrix is NaN) must be missing in all its pair matrices
    extra = 0
    for r in rois:
        w, a = d[r]["withinsub_withinrunrep"], d[r]["acrosssub"]
        eye = np.eye(36, dtype=bool)
        missing = np.isnan(np.where(eye, np.nan, w)).all(2)             # (n_runs, 36)
        expected = missing[pairs[:, 0]] | missing[pairs[:, 1]]          # (n_across, 36)
        actual = np.isnan(np.where(eye, np.nan, a)).all(2)
        assert not (expected & ~actual).any(), f"{group} {r}: a pair matrix has an image its run lacks"
        extra += int((actual & ~expected).any(1).sum())
    print(f"{group}: {n_runs} runs -> {len(sizes)} subjects (runs per subject: "
          f"{dict(zip(*np.unique(sizes, return_counts=True)))}); {len(same)} same-subject pairs; "
          f"fingerprint agreement {agree.sum()}/{len(agree)}; pair matrices with extra missing images: {extra}",
          flush=True)
    return run_subject, pairs


def subject_pair_index(n_subjects):
    """pair_s, pair_t (s < t) and a lookup table index[s, t]."""
    ps, pt = np.triu_indices(n_subjects, k=1)
    index = np.full((n_subjects, n_subjects), -1)
    index[ps, pt] = np.arange(len(ps))
    index[pt, ps] = index[ps, pt]
    return ps, pt, index


def build_rois(group, shipped):
    with open(glob.glob(f"{RDM_DIR}/*{group}_exemplar*.pickle")[0], "rb") as f:  # public dataset, as rsa_lib does
        d = pickle.load(f)
    rois = [r for r in d if r != "rdm_xy_labels"]
    assert list(d["rdm_xy_labels"]) == list(load_brain_labels())
    run_subject, pairs = recover_subjects(d, rois, group)
    n_sub = run_subject.max() + 1
    ps, pt, index = subject_pair_index(n_sub)
    which = index[run_subject[pairs[:, 0]], run_subject[pairs[:, 1]]]
    P = np.zeros((len(rois), len(ps), len(IU[0])))
    N = np.zeros((len(rois), len(ps), len(IU[0])), np.uint8)
    for i, r in enumerate(rois):
        a = d[r]["acrosssub"][:, IU[0], IU[1]]
        np.add.at(P[i], which, np.nan_to_num(a))
        np.add.at(N[i], which, np.isfinite(a).astype(np.uint8))
        group_sim = P[i].sum(0) / N[i].sum(0)
        assert np.allclose(-group_sim, shipped[group][r][IU], atol=1e-12), f"{group} {r}: group matrix not reproduced"
    np.savez(f"{OUT}/{group}_rois.npz", regions=np.array(rois), pair_s=ps, pair_t=pt, P=P, N=N,
             run_subject=run_subject, subject_ids=np.arange(n_sub))
    sizes = np.bincount(run_subject)
    return dict(group=group, source="rois", n_subjects=int(n_sub), n_runs=len(run_subject),
                runs_per_subject=str(dict(zip(*np.unique(sizes, return_counts=True)))))


def build_wholebrain(group):
    """Same loop as build_wholebrain_rdms.main(), but the sums are kept per pair of infants."""
    order, skip = list(load_brain_labels()), excluded_runs()
    runs = []
    for path in sorted(glob.glob(f"{BETAS}/sub-{WB_GROUPS[group]}*/exemplar/*/*_voxelwise_betas.pickle")):
        sub = re.search(r"(sub-\d+)", path)[1]
        ses, run = map(int, re.search(r"ses-(\d+)_run-(\d+)", path).groups())
        if (sub, ses, run) not in skip:
            runs.append((sub, path))
    data = [load_run(path, order) for _, path in runs]
    runs = [r for r, x in zip(runs, data) if x is not None]
    data = [x for x in data if x is not None]
    subjects = sorted({s for s, _ in runs})
    run_subject = np.array([subjects.index(s) for s, _ in runs])
    ps, pt, index = subject_pair_index(len(subjects))
    P = np.zeros((1, len(ps), len(IU[0])))
    N = np.zeros((1, len(ps), len(IU[0])), np.uint8)
    for a in range(len(runs)):
        za, ma, pa = data[a]
        for b in range(a + 1, len(runs)):
            if run_subject[a] == run_subject[b]:
                continue
            zb, mb, pb = data[b]
            s = (za @ zb.T) / np.maximum(ma @ mb.T, 1)
            valid = np.outer(pa, pb).astype(float)
            k = index[run_subject[a], run_subject[b]]
            P[0, k] += (s * valid + (s * valid).T)[IU]
            N[0, k] += (valid + valid.T)[IU].astype(np.uint8)
    old = np.load(f"data/brain_rdms_wholebrain/{group}.npy")
    assert np.allclose(-(P[0].sum(0) / N[0].sum(0)), old[IU], atol=1e-10), f"{group}: whole-brain matrix not reproduced"
    np.savez(f"{OUT}/{group}_wholebrain.npz", regions=np.array(["wholebrain"]), pair_s=ps, pair_t=pt, P=P, N=N,
             run_subject=run_subject, subject_ids=np.array(subjects))
    sizes = np.bincount(run_subject)
    print(f"{group} whole brain: {len(runs)} runs -> {len(subjects)} infants; group matrix reproduced", flush=True)
    return dict(group=group, source="wholebrain", n_subjects=len(subjects), n_runs=len(runs),
                runs_per_subject=str(dict(zip(*np.unique(sizes, return_counts=True)))))


def main():
    warnings.filterwarnings("ignore")
    os.makedirs(OUT, exist_ok=True)
    shipped = load_brain_rdms()
    rows = [build_rois(g, shipped) for g in ["adult", "ninemonth", "twomonth"]]
    rows += [build_wholebrain(g) for g in ["ninemonth", "twomonth"]]
    assert set(AGE_GROUPS) == {r["group"] for r in rows}
    pd.DataFrame(rows).to_csv(f"{OUT}/subjects.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
