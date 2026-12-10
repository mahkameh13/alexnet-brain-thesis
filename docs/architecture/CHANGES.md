# Architecture changes

Newest first. Each entry is written by the architecture-diff skill (`.claude/skills/architecture-diff/`).

## 2026-12-08: Advisor steps 1-4 (noise ceiling, normalisation, subject CIs and tests, dimensionality)
**Request:** Michela's four next steps (01.12.26) on last week's K-sweep models, "make it so that everything runs automatically".

- **Added:** `rsa.subject_pairs`: recovers the run-to-subject grouping of the FOUNDCOG data (asserted) · `rsa.subjects_stats`: noise ceiling, normalised RSA, jackknife CIs, FDR tests, per-epoch exploratory family · `dimensionality` (container) with `dimensionality.lib` (ED, ID), `dimensionality.checkpoints` (441 checkpoints, 3 readouts), `dimensionality.plots` · `orchestration.advisor_steps`: unattended supervisor in tmux · `wandb_upload.dimensionality` · stores `store.brain_subject_pairs`, `store.dimensionality`
- **Modified:** none (existing scripts untouched; the new ones import `rsa_lib` and `analyze_pca_clip`)
- **Removed:** none
- **Edges added:** `ext.foundcog -> rsa.subject_pairs`, `rsa.subject_pairs -> store.brain_subject_pairs -> rsa.subjects_stats -> store.results`; `ext.imagenet / store.checkpoints / store.cache / ext.visreps -> dimensionality.checkpoints -> store.dimensionality -> dimensionality.plots`; `orchestration.advisor_steps` -> every step and `-> ext.plannotator_inbox`; `store.dimensionality -> wandb_upload.dimensionality -> ext.wandb` · **Edges removed:** none
- **Out-of-scope changes:** ⚠️ `log_dimensionality_wandb.py` (a W&B upload for the new folder; the plan only said "a short matching upload") · ⚠️ dimensionality uses 5,000 ImageNet validation images instead of the paper's THINGS images (not on this machine; to confirm with the advisor) · ⚠️ the authors' code has no licence, so the measures are re-implemented from the paper's equations only · no training, no existing result file overwritten, nothing committed or pushed
- **Duplicated logic / removed functionality:** `plot_dimensionality.py` copies `K_COLORS`/`K_MARKERS` from `plot_pca_clip_extra.py` (that file runs its plots at import, so it cannot be imported); `dimensionality_checkpoints.py` repeats the model/BN loading of `rsa_checkpoints_paper.py`; `dim_lib.effective_dim` equals visreps' `participation_ratio(sample_normalize=False)` (checked, diff 7e-15). Nothing removed
- **What to review first:** 1. `analyze_pca_clip_subjects.py`: the statistics every advisor answer rests on (jackknife, ceiling, FDR families) · 2. `build_subject_pairs.py`: the infant subject recovery behind them · 3. `dim_lib.py`: the two measures

## 2026-12-08: `--recipe paper` removed from train.py
**Request:** "--recipe paper delete this i dont need it and i also didnt train anything on it".

- **Added:** none
- **Modified:** `train`, `train.train`: `train.py` is back to the week 3 version (10778a8): week-1 recipe only (SGD, cosine decay per step, batch 256)
- **Removed:** none (no element or edge existed only for the option)
- **Edges added:** none · **Edges removed:** none
- **Out-of-scope changes:** ⚠️ the removal was pushed to GitHub as a revert commit (4fe8eeb), since the option had been pushed earlier the same day (1b14be1); the option stays visible in the git history · `recipe_paper.html` / `recipe_paper.mmd` in this folder still draw the removed option (left in place, now out of date)
- **Duplicated logic / removed functionality:** removed the CLI flag `--recipe`, the paper 80/20 split, AdamW/warmup/label-smoothing/grad-clip paths and the run name `alexnet_ourcode_paper_recipe_seed<N>`. Nothing else in the repo used them (grep), and no checkpoint was ever written under that name. `--batch-size`, `--lr`, `--weight-decay` have their fixed week-1 defaults again
- **What to review first:** 1. `train.py`: identical to 10778a8 (`git diff 10778a8 HEAD -- train.py` is empty)

## 2026-12-01: Extra evidence figures for the K sweep
**Request:** "in the slides there is just one page of evidence, isn't there more evidence to show" (advisor deck).

- **Added:** `plots.pca_clip_extra`: RSA over training (VVC, EVC, infant whole brain), coarse-minus-fine heatmap over all 14 ROIs + whole brain, RSA by layer; works on partial results
- **Modified:** none (analyze_pca_clip.py earlier today: shared legend and lighter bands only, marked reviewed)
- **Edges added:** `store.results -> plots.pca_clip_extra` (RSA CSVs) · `plots.pca_clip_extra -> store.results` (3 PNGs)
- **Edges removed:** none
- **Out-of-scope changes:** none in code (the slide deck is an artifact outside the repo)
- **Duplicated logic / removed functionality:** loading/averaging of the RSA CSVs repeats a few lines of analyze_pca_clip.py; nothing removed
- **What to review first:** 1. `plot_pca_clip_extra.py`: the end-label de-overlap and the sharex/axis("off") note

## 2026-12-01: Overnight supervisor for the K sweep; whole-brain RDMs handle missing images
**Request:** "make the whole task run automatically so I can go to sleep".

- **Added:** `orchestration.after_pca_queue`: waits for labels + queue, label-coverage guard on the first run, whole-brain RDMs, RSA catch-up, analysis, W&B summary, Inbox reports · `ext.plannotator_inbox`: where the reports go
- **Modified:** `rsa.wholebrain_rdms`: 6 infant runs lack some of the 36 images and one 9-month file is empty; each image pair is now averaged over the run pairs that have both images (missing images were previously a crash)
- **Edges added:** `user.researcher -> orchestration.after_pca_queue` · `orchestration.after_pca_queue -> rsa.wholebrain_rdms / rsa.checkpoints_paper / rsa.analyze_pca_clip / wandb_upload.pca_clip / ext.plannotator_inbox` · `store.results -> orchestration.after_pca_queue`
- **Edges removed:** none
- **Out-of-scope changes:** ⚠️ the label-coverage guard can stop the training queue on its own (<98% of images labelled) · ⚠️ the supervisor posts to the Inbox without being asked each time
- **Duplicated logic / removed functionality:** after_pca_queue.py follows the pattern of after_paper_training.sh / auto_pipeline.py (tmux polling); nothing removed
- **What to review first:** 1. `after_pca_queue.py`: order of waits and the coverage guard · 2. `build_wholebrain_rdms.py`: per-entry counts for missing images

## 2026-12-01: CLIP-PCA labels remade on ImageNet 2012
**Request:** Option 1 from the Inbox: remake the CLIP labels on ImageNet 2012 with the paper's own scripts (the paper's files are for ImageNet 2010; only 46% of the 2012 training images matched).

- **Added:** `imagenet_eval.clip_pca_labels_2012`: CLIP ViT-L/14 features on all 2012 images (4 GPU shards) -> the paper's batched_pca -> the paper's make_labels -> pca_labels_clip_2012; ARI against the paper's 2010 files on shared images
- **Modified:** `visreps_changes.run_pca_seed`: uses pca_labels_clip_2012 and checkpoint_dir customcnn_pca_clip2012 · `orchestration.pca_queue`: RUN_DIR customcnn_pca_clip2012 · `wandb_upload.pca_clip`: config labels = clip_pca_imagenet2012 · `imagenet_eval`: description/files
- **Edges added:** `ext.imagenet -> imagenet_eval.clip_pca_labels_2012` · `ext.visreps -> imagenet_eval.clip_pca_labels_2012` (paper's functions) · `imagenet_eval.clip_pca_labels_2012 -> ext.visreps` (new label CSVs) · `imagenet_eval.clip_pca_labels_2012 -> store.results` (ARI table)
- **Edges removed:** none
- **Out-of-scope changes:** ⚠️ installed the `clip` package (openai/CLIP @ d05afc4) into ~/visreps/.venv · ⚠️ one-off chain logs/pca_clip/after_clip_extract.sh (gitignored) that runs labels -> compare -> starts the queue · ⚠️ the two aborted 2010-label runs and their logs renamed with an ABORTED_ prefix
- **Duplicated logic / removed functionality:** the extraction loop re-implements utils.extract_features (needed to shard over GPUs: its name lookup needs the unsharded dataset); PCA and labelling import the paper's functions unchanged; nothing removed
- **What to review first:** 1. `make_clip_pca_labels_2012.py`: shard boundaries and name order must line up with the features · 2. `visreps_changes/run_pca_seed.sh`: label folder and checkpoint folder

## 2026-12-01: CLIP-PCA K sweep (row 3 setup): queue, BN re-estimation per run, 14-ROI + whole-brain RSA, analysis, W&B
**Request:** Train the slide-3 row-3 setup (CustomCNN, BatchNorm re-estimated) on CLIP-PCA labels with K = 2-64 (3 seeds, checkpoints throughout), compute RSA per model and age group across whole brain and vision ROIs, answer the infant/adult coarse-vs-fine questions; log the runs to W&B.

- **Added:** `visreps_changes.run_pca_seed`: launcher for one K/seed run · `orchestration.pca_queue`: 18 runs on 4 GPUs, then BN -> RSA -> W&B per run · `rsa.wholebrain_rdms`: infant whole-brain RDMs from public betas (no adult voxel data exists publicly) · `rsa.analyze_pca_clip`: Q1/Q2 tables, bootstrap CIs, figures · `wandb_upload.pca_clip`: RSA curves per run to W&B
- **Modified:** `rsa.checkpoints_paper`: K-sweep mode (all 14 ROIs + whole brain, K column, incremental per region, model-RDM cache); week 2/3 behaviour unchanged (verified: 1323/1323 rows identical) · `imagenet_eval.calibrate_bn`: `--run-dir`, `--n-classes` (defaults keep old file names) · `store.cache`: model_rdms/*.npz · `train`, `train.train`: flagged only because of the pre-existing uncommitted train.py diff (not touched here) · containers' file lists/descriptions
- **Edges added:** `user.researcher -> orchestration.pca_queue` (starts in tmux) · `orchestration.pca_queue -> visreps_changes.run_pca_seed / imagenet_eval.calibrate_bn / rsa.checkpoints_paper / wandb_upload.pca_clip` · `visreps_changes.run_pca_seed -> ext.visreps` (train on CLIP-PCA labels) · `ext.foundcog -> rsa.wholebrain_rdms` (betas) · `rsa.wholebrain_rdms -> rsa.checkpoints_paper` · `rsa.checkpoints_paper -> store.cache` (model RDMs) · `store.cache / store.results -> rsa.analyze_pca_clip` · `rsa.analyze_pca_clip -> store.results`
- **Edges removed:** none
- **Out-of-scope changes:** ⚠️ model-RDM cache added to rsa_checkpoints_paper.py (needed for bootstrap CIs, not asked for) · ⚠️ data/foundcog_betas/download.sh helper (gitignored) · ⚠️ training is paused: the paper's CLIP label files are for ImageNet 2010, this machine has 2012 (only 46% overlap); decision pending in the Plannotator Inbox
- **Duplicated logic / removed functionality:** the bootstrap in analyze_pca_clip.py re-implements rsa_lib.rsa_bootstrap_ci's resampling (same rule, vectorised over models and with one resample shared by all K for paired differences); nothing removed
- **What to review first:** 1. `rsa_checkpoints_paper.py`: mode switch and incremental-skip logic decide which rows exist · 2. `build_wholebrain_rdms.py`: image reordering to rdm_xy_labels and the masked-correlation shortcut · 3. `run_pca_queue.py`: crash/restart handling moves partial runs aside

## 2026-11-24: History, week 1 → week 3 (no code change)
**Request:** Show the architecture diff over weeks 1 to 3 of alexnet_brain.

Week ends taken from git: week 1 = `7c113b6` (11-03), week 2 = `2dd6041` (11-14), week 3 = `10778a8` (11-24). Snapshots in `history/week{1,2,3}.json`, diagrams in `history/week{1,2,3}.mmd` and `history/weeks_1_to_3.mmd` (combined).

**Week 1 → 2: the paper's code arrives (22 → 32 elements)**
- **Added:** `ext.visreps` (the reference paper's repo becomes a dependency) · `visreps_changes` + `.run_paper_seed`, `.logging_patch` (train the paper's CustomCNN inside visreps) · `rsa.checkpoints_paper` (RSA on visreps checkpoints) · `orchestration.after_paper_training` (week-2 watcher) · `plots.rsa_paper_vs_old`, `plots.relabel_overlap` · `wandb_upload` + `.paper_rsa` (first post-hoc W&B upload)
- **Modified:** `rsa.lib` (gains `CUSTOMCNN_LAYERS` and a `layers=` argument so one extractor serves both networks) · `rsa`, `orchestration` (new members)
- **Edges added:** 12, the main new path being `run_paper_seed -> ext.visreps -> rsa.checkpoints_paper -> results/ -> wandb_upload -> W&B`. **Edges removed:** none

**Week 2 → 3: ImageNet evaluation, BatchNorm, third setup (32 → 45 elements)**
- **Added:** `imagenet_eval` + `.eval_checkpoints`, `.calibrate_bn` (first ImageNet accuracy/loss of checkpoints; BN re-estimation) · `store.cache` (becomes a real data store: BN stats, fixed sample lists) · `visreps_changes.run_alexnet_paper_seed`, `.alexnet_paper_recipe` (torchvision AlexNet with the paper recipe) · `orchestration.live_eval` · `plots.imagenet_curves`, `.rsa_bn_compare`, `.rsa_bn_difference`, `.rsa_three_setups`, `.wandb_training_logs` · `wandb_upload.todo_1711`
- **Modified:** `rsa.checkpoints_paper` (adds `--model alexnet` and `--bn imagenet`; now reads `cache/` and a second visreps checkpoint folder) · `plots`, `orchestration`, `visreps_changes`, `wandb_upload` (new members)
- **Edges added:** 16. **Edges removed:** `rsa.checkpoints_paper -> results/` (rsa_paper_seed*.csv), replaced by the wider output set (rsa_paper*, rsa_alexnet_paper_recipe*.csv)

**After week 3 (uncommitted):** `train`, `train.train` modified: `train.py --recipe paper` (the paper's recipe in our own code). No new elements or edges.

**Out-of-scope changes:** ⚠️ Added `docs/architecture/history/` (3 snapshots, 4 diagrams), not explicitly asked for; built by a throwaway script in the session scratchpad, not kept in the repo.
**Duplicated logic / removed functionality:** nothing removed in any week. Week 3 adds a third and fourth copy of the visreps checkpoint path logic (`eval_imagenet_checkpoints.py`, `calibrate_bn_imagenet.py`, `live_eval_alexnet_paper.py`, next to `rsa_checkpoints_paper.py`), and `log_todo_1711_wandb.py` repeats the CSV→W&B upload pattern of `log_paper_rsa_wandb.py`.
**What to review first:**
1. `rsa_checkpoints_paper.py`: the one module whose role changed twice (week 2 new, week 3 two new modes and two new inputs).
2. `eval_imagenet_checkpoints.py`: the week-3 hub, reads four sources (ImageNet, checkpoints/, visreps, cache/) for three setups.
3. `rsa_lib.py`: the week-2 `layers=` change is shared by every RSA script.

## 2026-11-24: Baseline snapshot
**Request:** Create the architecture-diff skill and generate the first architecture snapshot of this repo.

**Added:** all 45 elements (first snapshot, built at 10778a8 plus the uncommitted `--recipe paper` change in `train.py`).
**Modified / Removed:** none (no previous snapshot).
**Edges added:** all 53 (first snapshot) · **Edges removed:** none

**Out-of-scope changes:**
- ⚠️ Added `.claude/skills/architecture-diff/render.py` (not requested). It generates `architecture.mmd` from the JSON and colours the diff, so the diagram can't drift from the snapshot.
- ⚠️ Added `docs/architecture/architecture.prev.json` to the workflow as the diff baseline (not requested). It is written at the start of each change.

**Duplicated logic / removed functionality:** nothing removed. Some duplication already exists in the code: the checkpoint-directory logic (`model_checkpoints/<run_dir>/cfg1000<a|b|c>`) is repeated in `rsa_checkpoints_paper.py`, `eval_imagenet_checkpoints.py`, `calibrate_bn_imagenet.py` and `live_eval_alexnet_paper.py`; `plot_rsa_*` scripts each re-implement the same mean ± std per-seed aggregation.

**What to review first:**
1. `docs/architecture/architecture.json`: check that the containers group the scripts the way you think of them.
2. `.claude/skills/architecture-diff/SKILL.md`: the workflow the agent will follow after every change.
