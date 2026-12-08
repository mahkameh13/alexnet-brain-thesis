"""RSA for networks trained with the reference paper's code (visreps repo).

Same pipeline as rsa_checkpoints.py (same 36 images, same brain RDMs, same 7 layers, Spearman), so the
results are directly comparable with the torchvision-AlexNet runs.

BatchNorm: by default the statistics saved in the checkpoint are used (plain eval()). With --bn imagenet they are
first replaced by statistics re-estimated on 512,000 ImageNet training images with the paper's own recipe
(calibrate_bn_imagenet.py). The paper's default, calibrating on the neural dataset's training images, is not
possible here: FOUNDCOG has only the 36 test images.

Two modes:
  * week 2/3 (default): CustomCNN or torchvision AlexNet, 1000 classes, regions VVC/LOC/V1,
    output results/rsa_paper[_bnimagenet]_seed<N>.csv  or  results/rsa_alexnet_paper_recipe_seed<N>.csv
  * K sweep (--run-dir other than the default, --n-classes other than 1000, or --out-dir): CustomCNN trained on K
    coarse classes, all 14 Julich vision ROIs plus the infant whole-brain RDMs (when built by
    build_wholebrain_rdms.py; adults have none), output <out-dir>/rsa_K<K>_<bn>_seed<N>.csv with a K column.

Usage:  ~/visreps/.venv/bin/python rsa_checkpoints_paper.py --seed 1 [--bn imagenet]
        ~/visreps/.venv/bin/python rsa_checkpoints_paper.py --run-dir customcnn_pca_clip --n-classes 8 --seed 1 --bn imagenet
        ~/visreps/.venv/bin/python rsa_checkpoints_paper.py --n-classes 1000 --seed 1 --bn imagenet --out-dir results/pca_clip
Reads   ~/visreps/model_checkpoints/<run-dir>/cfg<K><a|b|c>/checkpoint_epoch_<E>.pth
        cache/bn_imagenet/...  (only with --bn imagenet; names as written by calibrate_bn_imagenet.py)
One row per checkpoint x region x age group x layer. Rows already in the CSV are skipped, so it can be re-run while
training is still going, and re-running after new brain RDMs (e.g. whole brain) appear only adds the new regions.
CPU only.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

VISREPS = os.path.expanduser("~/visreps")
sys.path.insert(0, VISREPS)  # the checkpoints store the whole model object, which needs the visreps package

from rsa_lib import (AGE_GROUPS, ALEXNET_LAYERS, CUSTOMCNN_LAYERS, extract_activations, load_brain_labels, load_brain_rdms,
                     load_stimuli, model_rdm, rsa)

ALL_ROIS = ["V1", "V2dv", "V3v", "hV4", "VO1", "PHC", "FG2", "FG4", "LOCla", "LOClp", "LOC", "LO", "EVC", "VVC"]
WHOLEBRAIN_DIR = "data/brain_rdms_wholebrain"

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True, help="1, 2 or 3 (the paper's seeds)")
p.add_argument("--model", choices=["customcnn", "alexnet"], default="customcnn",
               help="alexnet = torchvision AlexNet trained with the paper's code and recipe")
p.add_argument("--bn", choices=["checkpoint", "imagenet"], default="checkpoint")
p.add_argument("--run-dir", help="folder under ~/visreps/model_checkpoints (default: the week 2/3 run of --model)")
p.add_argument("--n-classes", type=int, default=1000, help="K the run was trained on")
p.add_argument("--out-dir", help="K-sweep output folder (default results/pca_clip in K-sweep mode)")
p.add_argument("--regions", nargs="+", help="default: VVC LOC V1 (week 2/3) or all 14 ROIs + wholebrain (K sweep)")
args = p.parse_args()
torch.set_num_threads(4)  # shared machine: do not take all cores

assert args.model == "customcnn" or args.bn == "checkpoint", "torchvision AlexNet has no BatchNorm"
default_run = "alexnet_paper_recipe" if args.model == "customcnn" else "alexnet_torchvision_paper_recipe"
run_dir = args.run_dir or default_run
sweep = run_dir != default_run or args.n_classes != 1000 or args.out_dir is not None
letter = "abc"[args.seed - 1]
ckpt_dir = f"{VISREPS}/model_checkpoints/{run_dir}/cfg{args.n_classes}{letter}"
LAYERS = CUSTOMCNN_LAYERS if args.model == "customcnn" else ALEXNET_LAYERS

if sweep:
    out_dir = args.out_dir or "results/pca_clip"
    os.makedirs(out_dir, exist_ok=True)
    out_csv = f"{out_dir}/rsa_K{args.n_classes}_{'bnimagenet' if args.bn == 'imagenet' else 'bnckpt'}_seed{args.seed}.csv"
    regions = args.regions or ALL_ROIS + ["wholebrain"]
else:
    name = "rsa_paper" if args.model == "customcnn" else "rsa_alexnet_paper_recipe"
    out_csv = f"results/{name}{'_bnimagenet' if args.bn == 'imagenet' else ''}_seed{args.seed}.csv"
    regions = args.regions or ["VVC", "LOC", "V1"]


def rdm_cache_path(epoch):
    """Model RDMs (7 layers x 36 x 36) of each checkpoint, kept for bootstrap CIs (analyze_pca_clip.py)."""
    return f"cache/model_rdms/{run_dir}_cfg{args.n_classes}_seed{args.seed}_bn{args.bn}_epoch{epoch}.npz"


def bn_cache_path(epoch):
    """Same names as calibrate_bn_imagenet.py writes."""
    if run_dir == "alexnet_paper_recipe" and args.n_classes == 1000:
        return f"cache/bn_imagenet/paper_seed{args.seed}_epoch{epoch}.pt"
    return f"cache/bn_imagenet/{run_dir}_cfg{args.n_classes}_seed{args.seed}_epoch{epoch}.pt"


brain = load_brain_rdms()
for g in AGE_GROUPS:  # whole-brain RDMs exist only for the infants (no adult voxel data is public)
    path = f"{WHOLEBRAIN_DIR}/{g}.npy"
    if os.path.exists(path):
        brain[g]["wholebrain"] = np.load(path)
wanted = {(r, g) for r in regions for g in AGE_GROUPS if r in brain[g]}

done = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame()
have = {}
if len(done):
    for (e, r, g), _ in done.groupby(["epoch", "region", "group"]):
        have.setdefault(e, set()).add((r, g))

images = load_stimuli(load_brain_labels())
rows = []
paths = sorted(glob.glob(f"{ckpt_dir}/checkpoint_epoch_*.pth"), key=lambda s: int(re.search(r"_(\d+)\.pth", s)[1]))
for path in paths:
    epoch = int(re.search(r"_(\d+)\.pth", path)[1])
    todo = wanted - have.get(epoch, set())
    need_rdms = sweep and not os.path.exists(rdm_cache_path(epoch))
    if not todo and not need_rdms:
        continue
    if args.bn == "imagenet" and not os.path.exists(bn_cache_path(epoch)):
        print(f"epoch {epoch}: no re-estimated BatchNorm yet ({bn_cache_path(epoch)}), skipped", flush=True)
        continue
    # our own checkpoint files (whole pickled model), so weights_only=False is safe here
    model = torch.load(path, map_location="cpu", weights_only=False)["model"]
    if args.bn == "imagenet":
        stats = torch.load(bn_cache_path(epoch), weights_only=True)
        for mname, m in model.named_modules():
            if mname in stats:
                for key, value in stats[mname].items():
                    getattr(m, key).copy_(value)
    rdms = {layer: model_rdm(a) for layer, a in extract_activations(model, images, layers=LAYERS).items()}
    if sweep:
        os.makedirs("cache/model_rdms", exist_ok=True)
        np.savez(rdm_cache_path(epoch), **rdms)
    for region, g in sorted(todo):
        for layer in LAYERS:
            row = dict(seed=args.seed, epoch=epoch, region=region, group=g, layer=layer,
                       rho=rsa(rdms[layer], brain[g][region]))
            if sweep:
                row = dict(K=args.n_classes, label_source=run_dir, **row)
            rows.append(row)
    print(f"processed epoch {epoch} ({len(todo)} region x group pairs)", flush=True)

if rows:
    allrows = pd.concat([done, pd.DataFrame(rows)]).sort_values(["epoch", "region", "group", "layer"])
    allrows.to_csv(out_csv, index=False)
print(f"{out_csv}: {len(pd.read_csv(out_csv)) if os.path.exists(out_csv) else 0} rows")
