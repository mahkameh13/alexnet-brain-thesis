"""Upload the dimensionality results (results/dimensionality/) to W&B as one run "dimensionality_summary" in group
"pca_clip_rsa": every CSV as a table and every PNG as an image. Local files stay the source of truth.

Usage:  ~/visreps/.venv/bin/python log_dimensionality_wandb.py
"""
import glob
import os
import time

import pandas as pd
import wandb

os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
os.environ.setdefault("WANDB_PROJECT", "alexnet-brain")
stamp = time.strftime("%Y%m%d-%H%M")
run = wandb.init(name="dimensionality_summary", id=f"dimensionality_summary_{stamp}", group="pca_clip_rsa",
                 job_type="summary", config=dict(measures="ED (participation ratio), ID (MLE, k=20)",
                                                 images="5000 ImageNet val", source="results/dimensionality"))
csvs = sorted(glob.glob("results/dimensionality/dim_summary.csv") + glob.glob("results/dimensionality/dim_quadratic.csv"))
run.log({f"tables/{os.path.basename(f)[:-4]}": wandb.Table(dataframe=pd.read_csv(f)) for f in csvs})
pngs = sorted(glob.glob("results/dimensionality/*.png"))
run.log({f"plots/{os.path.basename(f)[:-4]}": wandb.Image(f) for f in pngs})
run.finish()
print(f"uploaded {len(csvs)} tables, {len(pngs)} plots")
