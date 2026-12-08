"""CLIP-PCA coarse labels for the ImageNet 2012 images that the row-3 models were trained on.

Why: the paper's label files (~/visreps/pca_labels/pca_labels_clip/) were made for ImageNet 2010 (1,261,406 images);
this machine has ImageNet 2012 (1,281,167 images), which the row-3 CustomCNN was trained on. Only 592,233 file names
and 640 classes are shared, so the paper's files would silently drop 54% of the training images.

Recipe = the paper's own scripts in ~/visreps, unchanged, only applied to the 2012 images:
  extract  scripts/extract_representations/clip_representations.py: CLIP ViT-L/14 (OpenAI `clip` package,
           clip.load("ViT-L/14")), its own preprocessing, encode_image, L2 normalisation, ALL images (no train/test
           split), via visreps' own loader (train_test_split=False). Split into shards so 4 GPUs share the work.
  pca      scripts/coarsegrain/compute_eigenvectors.py: batched_pca (exact PCA, top 20 components)
  labels   scripts/coarsegrain/make_pca_labels.py: make_labels (median split of each of the first n PCs -> 2^n classes)
The paper's files are not touched. New files:
  ~/visreps/datasets/obj_cls/imagenet2012_clip/features_clip_shard<i>.npz, eigenvectors_clip.npz
  ~/visreps/pca_labels/pca_labels_clip_2012/n_classes_<K>.csv   (K = 2 ... 1024, same columns: image, pca_label)
  results/pca_clip/labels_2012_vs_paper.csv   (agreement with the paper's 2010 files on the shared images)

Usage (from this repo, with the visreps venv):
  for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i ~/visreps/.venv/bin/python make_clip_pca_labels_2012.py extract --shard $i --nshards 4 & done; wait
  ~/visreps/.venv/bin/python make_clip_pca_labels_2012.py labels
  ~/visreps/.venv/bin/python make_clip_pca_labels_2012.py compare
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

VISREPS = os.path.expanduser("~/visreps")
HERE = os.path.dirname(os.path.abspath(__file__))
FEAT_DIR = f"{VISREPS}/datasets/obj_cls/imagenet2012_clip"
LABEL_DIR = f"{VISREPS}/pca_labels/pca_labels_clip_2012"
PAPER_DIR = f"{VISREPS}/pca_labels/pca_labels_clip"
N_PCS_LABELS = 10   # as make_pca_labels.N_PCS
N_PCS_SAVE = 20     # as compute_eigenvectors.N_COMPONENTS

p = argparse.ArgumentParser()
p.add_argument("step", choices=["extract", "labels", "compare"])
p.add_argument("--shard", type=int, default=0)
p.add_argument("--nshards", type=int, default=4)
p.add_argument("--workers", type=int, default=14)
args = p.parse_args()
sys.path[:0] = [VISREPS, f"{VISREPS}/scripts/extract_representations", f"{VISREPS}/scripts/coarsegrain"]
os.chdir(VISREPS)  # visreps reads IMAGENET_DATA_DIR / IMAGENET_LOCAL_DIR from its .env
os.makedirs(FEAT_DIR, exist_ok=True)


def extract():
    import clip
    import torch
    from torch.utils.data import DataLoader, Subset
    from tqdm import tqdm
    from utils import get_loaders  # the paper's helper: visreps loader, all images, no augmentation

    model, preprocess = clip.load("ViT-L/14", device="cuda")
    model.eval()
    dataset = get_loaders("imagenet", batch_size=128)[0].dataset
    dataset.transform = preprocess
    n = len(dataset.samples)
    lo, hi = n * args.shard // args.nshards, n * (args.shard + 1) // args.nshards
    loader = DataLoader(Subset(dataset, range(lo, hi)), batch_size=128, shuffle=False, num_workers=args.workers,
                        pin_memory=True)
    feats = []
    with torch.no_grad():
        for images, _ in tqdm(loader, desc=f"CLIP shard {args.shard}", unit="batch", mininterval=60):
            f = model.encode_image(images.cuda(non_blocking=True))
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu())  # as clip_representations.extract_fn
    feats = torch.cat(feats).numpy()
    names = [dataset.samples[i][2] for i in range(lo, hi)]
    assert len(names) == len(feats)
    out = f"{FEAT_DIR}/features_clip_shard{args.shard}.npz"
    np.savez(out, clip_features=feats, image_names=np.array(names))
    print(f"saved {feats.shape} ({feats.dtype}) images {lo}..{hi} of {n} -> {out}")


def labels():
    from compute_eigenvectors import batched_pca  # the paper's exact PCA
    from make_pca_labels import make_labels       # the paper's median-split labels

    parts = [np.load(f"{FEAT_DIR}/features_clip_shard{i}.npz") for i in range(args.nshards)]
    feats = np.concatenate([q["clip_features"] for q in parts])
    names = np.concatenate([q["image_names"] for q in parts])
    assert len(set(names)) == len(names), "duplicate image names across shards"
    print(f"features {feats.shape} {feats.dtype}, {len(names)} images")
    vecs, vals, mean, total_var = batched_pca(feats, N_PCS_SAVE, 10000)
    np.savez(f"{FEAT_DIR}/eigenvectors_clip.npz", eigenvectors=vecs, eigenvalues=vals, mean=mean,
             total_variance=total_var)
    print(f"variance explained by PCs 1-6: {100 * vals[:6].sum() / total_var:.2f}%")
    scores = (feats - mean) @ vecs[:, :N_PCS_LABELS]
    os.makedirs(LABEL_DIR, exist_ok=True)
    for k, lab in make_labels(scores):
        pd.DataFrame({"image": names, "pca_label": lab}).to_csv(f"{LABEL_DIR}/n_classes_{k}.csv", index=False)
        counts = np.bincount(lab, minlength=k)
        print(f"  K={k:4d}: class sizes min {counts.min():7d} max {counts.max():7d}")


def compare():
    from sklearn.metrics import adjusted_rand_score

    rows = []
    for k in [2, 4, 8, 16, 32, 64]:
        new = pd.read_csv(f"{LABEL_DIR}/n_classes_{k}.csv")
        old = pd.read_csv(f"{PAPER_DIR}/n_classes_{k}.csv")
        m = new.merge(old, on="image", suffixes=("_2012", "_paper"))
        # PCA signs are arbitrary, so the class numbers can differ; ARI ignores the numbering
        ari = adjusted_rand_score(m.pca_label_paper, m.pca_label_2012)
        rows.append(dict(K=k, shared_images=len(m), ari=ari))
        print(f"K={k:3d}: {len(m)} shared images, adjusted Rand index {ari:.3f}")
    os.makedirs(f"{HERE}/results/pca_clip", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{HERE}/results/pca_clip/labels_2012_vs_paper.csv", index=False)


{"extract": extract, "labels": labels, "compare": compare}[args.step]()
