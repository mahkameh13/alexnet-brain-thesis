"""The two dimensionality measures of Galella, Wehrheim & Kaschube (NeurIPS 2025, "Dimensionality Mismatch Between
Brains and Artificial Neural Networks"), re-implemented from the equations of their Methods section (their code has no
licence, so none of it is copied).

Both take a data matrix A with N images (rows) and M features (columns).

  Effective dimensionality (ED, participation ratio, Eq. 1)
        ED = (sum_i lambda_i)^2 / sum_i lambda_i^2,   lambda_i = eigenvalues of the covariance matrix of A.
      Linear: how evenly the variance is spread over directions. ED = d for d equal eigenvalues; 1 if one direction
      carries all variance. Computed as trace(C)^2 / ||C||_F^2, so no eigendecomposition is needed.

  Intrinsic dimensionality (ID, Eq. 2; maximum-likelihood estimator of Levina & Bickel with the MacKay-Ghahramani
  combination of the neighbour counts), k = 20 neighbours:
        ID = [ 1/(n (k-1)) * sum_{i=1..n} sum_{j=1..k-1} log( T_k(x_i) / T_j(x_i) ) ]^(-1)
      T_j(x_i) = Euclidean distance from x_i to its j-th nearest neighbour. Nonlinear: the number of degrees of freedom
      of the manifold the points lie on, locally. Exact duplicate rows (e.g. all-zero ReLU outputs) have distance 0
      to each other and would break the logarithm, so they are removed first; the share removed is returned.

Usage:  ./venv/bin/python dim_lib.py --self-test      (synthetic data with known dimension; runs on CPU or GPU)
"""
import argparse
import math

import numpy as np
import torch


def _tensor(x, device=None):
    t = torch.as_tensor(x)
    t = t.to(torch.float64)
    return t.to(device) if device is not None else t


def effective_dim(X):
    """Participation ratio of the covariance of X (..., N, M) -> (...). Columns are mean-centred first."""
    X = _tensor(X)
    N, M = X.shape[-2], X.shape[-1]
    X = X - X.mean(-2, keepdim=True)
    if M <= N:
        C = X.transpose(-1, -2) @ X / (N - 1)              # (..., M, M) covariance
    else:
        C = X @ X.transpose(-1, -2) / (N - 1)              # same non-zero eigenvalues, smaller matrix
    trace = C.diagonal(dim1=-2, dim2=-1).sum(-1)
    return trace ** 2 / (C ** 2).sum((-1, -2))


def intrinsic_dim(X, k=20):
    """MLE intrinsic dimension of the rows of X (N, M) -> (id, n_unique). Exact duplicate rows are removed first;
    id is NaN if k or fewer distinct points remain."""
    X = _tensor(X)
    d = torch.cdist(X, X)
    d.fill_diagonal_(float("inf"))
    if (d.min(1).values < 1e-6).any():                       # possible duplicates: remove the exact ones
        X = torch.unique(X, dim=0)
        if len(X) > k:
            d = torch.cdist(X, X)
            d.fill_diagonal_(float("inf"))
    n_unique = X.shape[0]
    if n_unique <= k:
        return float("nan"), n_unique
    T = torch.topk(d, k, dim=1, largest=False).values.clamp_min(1e-300)   # sorted ascending: T_1 .. T_k
    mean_log = torch.log(T[:, k - 1:k] / T[:, :k - 1]).mean()             # mean over i and j = 1..k-1
    return float(1.0 / mean_log), n_unique


def intrinsic_dim_with_dups(X, k=20):
    """-> (id, share of rows of X that were exact duplicates of another row)."""
    X = _tensor(X)
    value, n_unique = intrinsic_dim(X, k)
    return value, 1.0 - n_unique / X.shape[0]


# ------------------------------------------------------------------------------ self-test
def _brute_force_id(X, k):
    X = np.asarray(X, float)
    n = len(X)
    total = 0.0
    for i in range(n):
        dist = np.sort(np.sqrt(((X - X[i]) ** 2).sum(1)))[1:k + 1]
        total += sum(math.log(dist[k - 1] / dist[j]) for j in range(k - 1))
    return 1.0 / (total / (n * (k - 1)))


def _cloud(rng, n, d, m=50):
    """n points of a d-dimensional Gaussian, embedded isometrically in m dimensions."""
    frame = np.linalg.qr(rng.normal(size=(m, d)))[0]
    return rng.normal(size=(n, d)) @ frame.T


def self_test(device="cpu"):
    rng = np.random.default_rng(0)
    # ED: d equal eigenvalues -> d
    for d in (1, 2, 5, 10, 25):
        ed = float(effective_dim(_cloud(rng, 4000, d)))
        assert abs(ed - d) < 0.06 * d + 0.05, f"ED of a {d}-dim cloud is {ed:.2f}"
    print("ED: d equal eigenvalues give d (d = 1, 2, 5, 10, 25)")
    # ED: eigenvalues (4, 1, 1) -> 36 / 18 = 2 exactly (orthonormal columns scaled to the covariance)
    z = rng.normal(size=(3000, 3))
    q = np.linalg.qr(z - z.mean(0))[0] * math.sqrt(len(z) - 1) * np.array([2.0, 1.0, 1.0])
    assert abs(float(effective_dim(q)) - 2.0) < 1e-9
    print("ED: eigenvalues (4, 1, 1) give exactly 2")
    # ED: invariant to scale, offset, rotation, and to the order of rows
    X = _cloud(rng, 1500, 7)
    rot = np.linalg.qr(rng.normal(size=(50, 50)))[0]
    base = float(effective_dim(X))
    for variant in (5.0 * X, X + 3.0, X @ rot, X[rng.permutation(len(X))]):
        assert abs(float(effective_dim(variant)) - base) < 1e-9
    print("ED: unchanged by scaling, shifting, rotating and shuffling rows")
    # ED: batched call equals single calls; the Gram-matrix branch (M > N) equals the covariance branch
    B = np.stack([_cloud(rng, 300, d) for d in (3, 6)])
    assert np.allclose(effective_dim(B).numpy(), [float(effective_dim(b)) for b in B])
    W = rng.normal(size=(40, 80))
    cov_branch = float(effective_dim(np.hstack([W, np.zeros((40, 0))])))   # M > N: Gram branch
    C = np.cov(W.T)
    assert abs(cov_branch - np.trace(C) ** 2 / (C ** 2).sum()) < 1e-8
    print("ED: batched call and the M > N branch agree with the textbook formula")

    # ID: d-dimensional clouds give about d
    for d in (2, 5, 10):
        est, dup = intrinsic_dim_with_dups(torch.as_tensor(_cloud(rng, 3000, d)).to(device))
        assert abs(est - d) < 0.2 * d, f"ID of a {d}-dim cloud is {est:.2f}"
        print(f"ID: {d}-dimensional cloud -> {est:.2f}")
    # ID: a circle has ID about 1 while ED is 2
    t = rng.uniform(0, 2 * math.pi, 2500)
    circle = np.stack([np.cos(t), np.sin(t)], 1) @ np.linalg.qr(rng.normal(size=(50, 2)))[0].T
    est, _ = intrinsic_dim_with_dups(circle)
    assert abs(est - 1) < 0.2 and abs(float(effective_dim(circle)) - 2) < 0.1
    print(f"circle: ID {est:.2f} (true 1), ED {float(effective_dim(circle)):.2f} (true 2)")
    # ID equals a brute-force implementation of Eq. 2
    small = rng.normal(size=(60, 6))
    assert abs(intrinsic_dim_with_dups(small, k=5)[0] - _brute_force_id(small, 5)) < 1e-9
    print("ID: equals a plain Python implementation of Eq. 2")
    # duplicates do not change the ID, and their share is reported
    X = _cloud(rng, 800, 4)
    base, _ = intrinsic_dim_with_dups(X)
    est_d, dup_d = intrinsic_dim_with_dups(np.vstack([X, X[:100]]))
    assert abs(est_d - base) < 1e-9 and abs(dup_d - 100 / 900) < 1e-9
    once, _ = intrinsic_dim_with_dups(np.vstack([X, np.zeros((1, 50))]))
    many, dup_z = intrinsic_dim_with_dups(np.vstack([X, np.zeros((100, 50))]))
    assert abs(once - many) < 1e-9 and abs(dup_z - 99 / 900) < 1e-9   # 100 all-zero rows count as one point
    print(f"ID: 100 duplicated rows leave the ID unchanged ({est_d:.3f} = {base:.3f}), duplicate share {dup_d:.3f}; "
          f"100 all-zero rows count as one point")
    # too few distinct points -> NaN
    assert math.isnan(intrinsic_dim_with_dups(np.zeros((100, 5)))[0])
    print("ID: NaN when fewer than k + 1 distinct points")
    print("self-test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.self_test:
        self_test(a.device)
