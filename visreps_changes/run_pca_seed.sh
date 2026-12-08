#!/bin/bash
# Train the paper's CustomCNN (slide 3, row 3 setup) on CLIP-PCA coarse labels with the paper's recipe.
# Identical to run_paper_seed.sh except for the labels: pca_labels_clip_2012/n_classes_<K>.csv (CLIP ViT-L/14 features,
# median split on each of the first log2(K) PCs), made by make_clip_pca_labels_2012.py with the paper's scripts on the
# ImageNet 2012 images row 3 was trained on (the paper's own pca_labels_clip files are for ImageNet 2010).
# A checkpoint is saved every epoch (0 = untrained init, ..., 20). BatchNorm is re-estimated afterwards with
# calibrate_bn_imagenet.py --run-dir customcnn_pca_clip2012 --n-classes <K>.
# Usage: ./run_pca_seed.sh <K: 2|4|8|16|32|64> <seed 1-3> <gpu>
set -e
K=$1; SEED=$2; GPU=$3
cd /home/mahkameh/visreps
mkdir -p logs_mahkameh
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_PROJECT=alexnet-brain
export WANDB_RUN_NAME=pca_clip_K${K}_seed${SEED}
CUDA_VISIBLE_DEVICES=$GPU exec .venv/bin/python -m visreps.run --mode train \
  --config configs/train/base.json configs/train/architectures/custom_cnn.json \
  --override seed=$SEED checkpoint_interval=1 checkpoint_dir=customcnn_pca_clip2012 num_workers=15 use_wandb=true \
             pca_labels=true pca_n_classes=$K pca_labels_folder=pca_labels_clip_2012 \
  >> logs_mahkameh/pca_clip_K${K}_seed${SEED}.log 2>&1
