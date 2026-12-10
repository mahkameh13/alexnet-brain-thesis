"""Dimensionality of the latent space of every checkpoint of the K-sweep models (advisor step 4).

Measures (dim_lib.py): effective dimensionality ED (participation ratio, linear) and intrinsic dimensionality ID
(maximum likelihood, k = 20, nonlinear), as in Galella, Wehrheim & Kaschube (NeurIPS 2025).

Models   CustomCNN (the paper's code and recipe), BatchNorm re-estimated on ImageNet (row 3 setup): K = 2, 4, 8, 16,
         32, 64 (CLIP-PCA labels) and K = 1000, seeds 1-3, all 21 checkpoints (epoch 0 = untrained ... 20)
Images   a fixed list of 5,000 official ImageNet validation images, 5 per class (seed 0), never seen in training by
         any model; the paper's THINGS images are not on this machine. Eval transform: resize 256, centre crop 224,
         ImageNet mean/std.
Layers   the 7 post-ReLU layers used for RSA (rsa_lib.CUSTOMCNN_LAYERS): conv1-conv5, fc1, fc2
Readouts (all as in the paper; every one is repeated for 100 random subsets of 50 features, mean and sd reported)
  gap      main readout: global average pooling of each conv feature map (one value per channel), then 50 of the
           channels; fc1 and fc2 have no spatial maps, so 50 of their 4096 units. All 5,000 images.
  units    control: 50 random single units of the flattened layer, no pooling. Fixed subset of 500 images (every 10th).
  randproj control: Gaussian random projection of the flattened layer to 50 dimensions. The same 500 images.
The feature subsets and projection matrices are fixed (seeded), so every checkpoint and every model is measured on
the same features; changes across epochs or K come from the networks, not from the sampling.

Usage:  CUDA_VISIBLE_DEVICES=<free gpu> ~/visreps/.venv/bin/python dimensionality_checkpoints.py
            [--n-classes 2 4 ...] [--seed 1 2 3] [--epochs 0 ... 20] [--out-dir results/dimensionality]
            [--limit N]    (TEST ONLY: first N images, N a multiple of 10; use a different --out-dir)
Reads   ~/visreps/model_checkpoints/<run>/cfg<K><a|b|c>/checkpoint_epoch_<E>.pth, cache/bn_imagenet/*.pt
Writes  <out-dir>/dim_K<K>_seed<S>.csv: one row per epoch x layer x readout x measure
          K, seed, epoch, layer, readout, measure, mean, sd, n_images, n_subsets, n_valid, frac_dup
        cache/dim_imagenet_val_5k.txt (the image list, made once)
Finished epochs are skipped, so it is safe to re-run. About 3 hours for all 441 checkpoints on one V100.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")  # shared machine

import argparse
import csv
import sys
import time

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

VISREPS = os.path.expanduser("~/visreps")
sys.path.insert(0, VISREPS)  # the checkpoints store the whole model object, which needs the visreps package

from dim_lib import effective_dim, intrinsic_dim_with_dups
from rsa_lib import CUSTOMCNN_LAYERS

VAL_DIR = "/home/data/ImageNet/ILSVRC/Data/CLS-LOC/val"
VAL_CSV = "/home/data/ImageNet/LOC_val_solution.csv"
IMAGE_LIST = "cache/dim_imagenet_val_5k.txt"
KS = [2, 4, 8, 16, 32, 64, 1000]
N_FEATURES, N_SUBSETS, ID_K = 50, 100, 20
SUBSET_EVERY = 10          # the control readouts use every 10th image: 500 images
READOUTS = ["gap", "units", "randproj"]
ROWS_PER_EPOCH = len(CUSTOMCNN_LAYERS) * len(READOUTS) * 2

p = argparse.ArgumentParser()
p.add_argument("--n-classes", type=int, nargs="+", default=KS)
p.add_argument("--seed", type=int, nargs="+", default=[1, 2, 3])
p.add_argument("--epochs", type=int, nargs="+", default=list(range(21)))
p.add_argument("--out-dir", default="results/dimensionality")
p.add_argument("--limit", type=int, help="TEST ONLY: use the first N images")
p.add_argument("--batch-size", type=int, default=250)
p.add_argument("--workers", type=int, default=8)
args = p.parse_args()
torch.set_num_threads(4)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------ images
def image_list():
    """5 official validation images per class, seed 0 (made once and kept in cache/)."""
    if not os.path.exists(IMAGE_LIST):
        by_class = {}
        for r in csv.DictReader(open(VAL_CSV)):
            by_class.setdefault(r["PredictionString"].split()[0], []).append(r["ImageId"])
        rng = np.random.default_rng(0)
        ids = sorted(i for c in sorted(by_class) for i in rng.choice(sorted(by_class[c]), 5, replace=False))
        assert len(ids) == 5000
        os.makedirs("cache", exist_ok=True)
        with open(IMAGE_LIST, "w") as f:
            f.writelines(i + "\n" for i in ids)
    return [line.strip() for line in open(IMAGE_LIST)]


class Images(Dataset):
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(f"{VAL_DIR}/{self.ids[i]}.JPEG") as im:
            return self.tf(im.convert("RGB"))


def load_images():
    ids = image_list()[:args.limit] if args.limit else image_list()
    assert len(ids) % SUBSET_EVERY == 0
    t = time.time()
    out = torch.cat([b for b in DataLoader(Images(ids), batch_size=100, num_workers=args.workers)])
    print(f"{len(ids)} images decoded in {time.time() - t:.0f}s", flush=True)
    return out


# ------------------------------------------------------------------------------ models
def paths(k, seed):
    run = "alexnet_paper_recipe" if k == 1000 else "customcnn_pca_clip2012"
    ckpt = f"{VISREPS}/model_checkpoints/{run}/cfg{k}{'abc'[seed - 1]}"

    def bn(epoch):  # names written by calibrate_bn_imagenet.py
        if k == 1000:
            return f"cache/bn_imagenet/paper_seed{seed}_epoch{epoch}.pt"
        return f"cache/bn_imagenet/{run}_cfg{k}_seed{seed}_epoch{epoch}.pt"

    return ckpt, bn


def load_model(ckpt, bn_path, epoch):
    # our own checkpoint files (whole pickled model), so weights_only=False is safe here
    model = torch.load(f"{ckpt}/checkpoint_epoch_{epoch}.pth", map_location="cpu", weights_only=False)["model"]
    stats = torch.load(bn_path, weights_only=True)
    for name, m in model.named_modules():
        if name in stats:
            for key, value in stats[name].items():
                getattr(m, key).copy_(value)
    return model.to(dev).eval()


# ------------------------------------------------------------------------------ fixed feature subsets
class Readouts:
    """Layer sizes, the fixed feature subsets and projection matrices, and the hooks that fill the buffers."""

    def __init__(self, model, n_images):
        self.n_images, self.n_sub = n_images, n_images // SUBSET_EVERY
        self.names = list(CUSTOMCNN_LAYERS)
        shapes = {}
        hooks = [m.register_forward_hook(lambda mod, i, o, n=n: shapes.__setitem__(n, tuple(o.shape[1:])))
                 for n, m in self.modules(model).items()]
        with torch.no_grad():
            model(torch.zeros(1, 3, 224, 224, device=dev))
        for h in hooks:
            h.remove()
        self.channels = {n: s[0] for n, s in shapes.items()}
        self.flat = {n: int(np.prod(s)) for n, s in shapes.items()}
        gen = torch.Generator(device=dev).manual_seed(3000)
        self.gap_idx, self.unit_idx, self.proj = {}, {}, {}
        for li, n in enumerate(self.names):
            self.gap_idx[n] = torch.as_tensor(np.stack(
                [np.random.default_rng((2000, li, b)).choice(self.channels[n], N_FEATURES, replace=False)
                 for b in range(N_SUBSETS)])).to(dev)
            self.unit_idx[n] = torch.as_tensor(np.stack(
                [np.random.default_rng((1000, li, b)).choice(self.flat[n], N_FEATURES, replace=False)
                 for b in range(N_SUBSETS)]).ravel()).to(dev)
            self.proj[n] = torch.randn(self.flat[n], N_SUBSETS * N_FEATURES, generator=gen, device=dev)
        self.pos = 0
        self.sel = None

    @staticmethod
    def modules(model):
        """The 7 ReLU modules of THIS model (hooks must be attached to the model that is run)."""
        return {name: getattr(model, part)[idx] for name, (part, idx) in CUSTOMCNN_LAYERS.items()}

    def reset(self):
        self.gap = {n: torch.zeros(self.n_images, c, device=dev) for n, c in self.channels.items()}
        self.units = {n: torch.zeros(self.n_sub, N_SUBSETS * N_FEATURES, device=dev) for n in self.names}
        self.projected = {n: torch.zeros(self.n_sub, N_SUBSETS * N_FEATURES, device=dev) for n in self.names}
        self.pos = self.upos = 0

    def hook(self, name):
        def fn(mod, inp, out):
            b = out.shape[0]
            self.gap[name][self.pos:self.pos + b] = out.mean((2, 3)) if out.ndim == 4 else out
            if self.sel.any():
                f = out[self.sel].flatten(1)
                n_sel = f.shape[0]
                self.units[name][self.upos:self.upos + n_sel] = f[:, self.unit_idx[name]]
                self.projected[name][self.upos:self.upos + n_sel] = f @ self.proj[name]
        return fn

    @torch.no_grad()
    def run(self, model, images):
        """Forward all images; fills self.gap / units / projected."""
        self.reset()
        hooks = [m.register_forward_hook(self.hook(n)) for n, m in self.modules(model).items()]
        try:
            for i in range(0, len(images), args.batch_size):
                x = images[i:i + args.batch_size].to(dev)
                idx = torch.arange(i, i + len(x), device=dev)
                self.sel = idx % SUBSET_EVERY == 0
                model(x)
                self.pos += len(x)
                self.upos += int(self.sel.sum())
        finally:
            for h in hooks:
                h.remove()

    def subsets(self, name, readout):
        """(100, N, 50) float64 tensors: the 100 feature subsets of one layer and readout."""
        if readout == "gap":
            x = self.gap[name][:, self.gap_idx[name]]                        # (N, 100, 50)
        else:
            x = (self.units if readout == "units" else self.projected)[name]
            x = x.view(self.n_sub, N_SUBSETS, N_FEATURES)
        return x.permute(1, 0, 2).to(torch.float64)


def measure(readouts, k, seed, epoch):
    rows = []
    for name in readouts.names:
        for readout in READOUTS:
            X = readouts.subsets(name, readout)                              # (100, N, 50)
            ed = effective_dim(X).cpu().numpy()
            ids, dups = zip(*(intrinsic_dim_with_dups(X[b], ID_K) for b in range(N_SUBSETS)))
            ids, dups = np.array(ids), np.array(dups)
            base = dict(K=k, seed=seed, epoch=epoch, layer=name, readout=readout, n_images=X.shape[1],
                        n_subsets=N_SUBSETS)
            rows.append(base | dict(measure="ED", mean=ed.mean(), sd=ed.std(ddof=1), n_valid=len(ed),
                                    frac_dup=np.nan))
            ok = np.isfinite(ids)
            rows.append(base | dict(measure="ID", mean=ids[ok].mean() if ok.any() else np.nan,
                                    sd=ids[ok].std(ddof=1) if ok.sum() > 1 else np.nan, n_valid=int(ok.sum()),
                                    frac_dup=dups.mean()))
    return rows


# ------------------------------------------------------------------------------ main
def main():
    os.makedirs(args.out_dir, exist_ok=True)
    images = load_images()
    readouts = None
    t0 = time.time()
    for k in args.n_classes:
        for seed in args.seed:
            out = f"{args.out_dir}/dim_K{k}_seed{seed}.csv"
            done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
            have = set(done.epoch[done.groupby("epoch").epoch.transform("size") >= ROWS_PER_EPOCH]) if len(done) else set()
            ckpt, bn = paths(k, seed)
            new = []
            for epoch in args.epochs:
                if epoch in have:
                    continue
                if not os.path.exists(bn(epoch)):
                    print(f"K={k} seed={seed} epoch {epoch}: no re-estimated BatchNorm ({bn(epoch)}), skipped", flush=True)
                    continue
                model = load_model(ckpt, bn(epoch), epoch)
                if readouts is None:
                    readouts = Readouts(model, len(images))
                    print("layer sizes (channels / flattened): " + ", ".join(
                        f"{n} {readouts.channels[n]}/{readouts.flat[n]}" for n in readouts.names), flush=True)
                readouts.run(model, images)
                new += measure(readouts, k, seed, epoch)
                allrows = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
                allrows.sort_values(["epoch", "layer", "readout", "measure"]).to_csv(out + ".tmp", index=False)
                os.replace(out + ".tmp", out)
                print(f"K={k} seed={seed} epoch {epoch}: done ({time.time() - t0:.0f}s)", flush=True)
                del model
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
