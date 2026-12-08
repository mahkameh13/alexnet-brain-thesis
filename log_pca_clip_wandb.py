"""Upload the CLIP-PCA K-sweep RSA results to W&B (project alexnet-brain on the CoreWeave W&B server).

The training runs log themselves (visreps, run names pca_clip_K<K>_seed<S>). This adds, in group "pca_clip_rsa":
  pca_clip_K<K>_seed<S>_rsa   rsa/<region>/<age group>/<layer> against epoch, BatchNorm re-estimated (row 3 setup)
and with --summary one run "pca_clip_rsa_summary" with every CSV as a table and every PNG in results/pca_clip/.
Local files in results/pca_clip/ stay the source of truth; this only copies them.

Usage:  ~/visreps/.venv/bin/python log_pca_clip_wandb.py --k 8 --seed 1      (one run; the queue calls this)
        ~/visreps/.venv/bin/python log_pca_clip_wandb.py --all [--summary]
"""
import argparse
import glob
import os
import re
import time

import pandas as pd
import wandb

p = argparse.ArgumentParser()
p.add_argument("--k", type=int)
p.add_argument("--seed", type=int)
p.add_argument("--all", action="store_true")
p.add_argument("--summary", action="store_true")
args = p.parse_args()

os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
os.environ.setdefault("WANDB_PROJECT", "alexnet-brain")
stamp = time.strftime("%Y%m%d-%H%M")
files = sorted(glob.glob("results/pca_clip/rsa_K*_bnimagenet_seed*.csv"))
if not args.all:
    files = [f for f in files if f.endswith(f"rsa_K{args.k}_bnimagenet_seed{args.seed}.csv")]

for path in files:
    k, seed = map(int, re.search(r"rsa_K(\d+)_bnimagenet_seed(\d+)", path).groups())
    df = pd.read_csv(path)
    name = f"pca_clip_K{k}_seed{seed}_rsa" if k != 1000 else f"paper_recipe_K1000_seed{seed}_rsa_allrois"
    run = wandb.init(name=name, id=f"{name}_{stamp}", group="pca_clip_rsa", job_type="rsa",
                     config=dict(K=k, seed=seed, labels="clip_pca_imagenet2012" if k != 1000 else "imagenet_1000",
                                 setup="slide3_row3_customcnn_bn_reestimated", bn="imagenet_512k", source=path))
    run.define_metric("epoch")
    run.define_metric("rsa/*", step_metric="epoch")
    for epoch, d in df.groupby("epoch"):
        run.log({f"rsa/{r.region}/{r.group}/{r.layer}": r.rho for r in d.itertuples()} | {"epoch": int(epoch)})
    run.finish()
    print(f"uploaded {name}: {len(df)} rows", flush=True)

if args.summary:
    run = wandb.init(name="pca_clip_rsa_summary", id=f"pca_clip_rsa_summary_{stamp}", group="pca_clip_rsa",
                     job_type="summary")
    all_csv = sorted(glob.glob("results/pca_clip/*.csv"))
    run.log({f"tables/{os.path.basename(f)[:-4]}": wandb.Table(dataframe=pd.read_csv(f)) for f in all_csv})
    plots = sorted(glob.glob("results/pca_clip/*.png"))
    run.log({f"plots/{os.path.basename(f)[:-4]}": wandb.Image(f) for f in plots})
    run.finish()
    print(f"uploaded summary: {len(all_csv)} tables, {len(plots)} plots")
