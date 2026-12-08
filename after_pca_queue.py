"""Unattended end of the CLIP-PCA K sweep (slide 3, row 3 setup). Start once in tmux and leave it:

    tmux new -s pca_finish './venv/bin/python after_pca_queue.py'

What it waits for, in order (all started separately, see logs/pca_clip/):
  1. logs/pca_clip/after_clip_extract.sh: CLIP features -> 2012 labels -> agreement with the paper's labels ->
     starts the training queue (run_pca_queue.py in tmux 'pca_queue')
  2. run_pca_queue.py: 18 runs, each trained -> BatchNorm re-estimated -> RSA -> W&B
Then it:
  3. builds the infant whole-brain RDMs if they are not there yet (build_wholebrain_rdms.py)
  4. re-runs RSA for every run and for K = 1000 (incremental: only adds missing rows, e.g. whole brain)
  5. runs analyze_pca_clip.py (Q1/Q2 tables, figures, 1000 bootstrap resamples)
  6. uploads the K = 1000 RSA runs and a summary run (all tables + figures) to W&B
  7. posts the results to the Plannotator Inbox thread "CLIP-PCA K sweep (row 3)"
It also posts to the Inbox when the labels are ready, and if any step fails (then it stops).
Log: logs/pca_clip/finish.log
"""
import glob
import json
import re
import os
import subprocess
import time

import pandas as pd

os.chdir("/home/mahkameh/alexnet_brain")
VPY = os.path.expanduser("~/visreps/.venv/bin/python")
LOG = "logs/pca_clip/finish.log"
THREAD_REPLY_TO = "msg_01M8QHTB98PW8R6R8M3FCCDKV0"  # the Inbox thread of this work
KS, SEEDS, RUN_DIR = [2, 4, 8, 16, 32, 64], [1, 2, 3], "customcnn_pca_clip2012"


def say(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sh(cmd, log=None):
    if log:
        with open(log, "a") as f:
            return subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT).returncode
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).returncode


def tmux_alive(name):
    return sh(f"tmux has-session -t {name}") == 0


def inbox(body, key):
    msg = json.dumps({"reply_to": THREAD_REPLY_TO, "body": body, "idempotency_key": key})
    r = subprocess.run(["plannotator", "inbox", "call", "send_message", "-"], input=msg, text=True,
                       capture_output=True)
    say(f"inbox message '{key}': {'sent' if r.returncode == 0 else 'FAILED ' + r.stderr.strip()[:200]}")


def fail(what, logfile):
    say(f"FAILED: {what}")
    tail = subprocess.run(f"tail -n 15 {logfile}", shell=True, capture_output=True, text=True).stdout
    inbox(f"**Overnight run stopped: {what}.**\n\nLast lines of `{logfile}`:\n\n```\n{tail}\n```\n\n"
          "Nothing after this step ran. Everything finished before it is kept.", f"pca-fail-{what[:20]}")
    raise SystemExit(1)


def table(path, cols=None, n=40):
    df = pd.read_csv(path)
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    df = df.head(n).round(3)
    rows = [" | ".join(str(c) for c in df.columns), " | ".join("---" for _ in df.columns)]
    rows += [" | ".join(str(v) for v in r) for r in df.itertuples(index=False)]
    return "\n".join(f"| {r} |" for r in rows)


say("supervisor started")

# ---------------------------------------------------------------- 1. labels, then the queue starts
while tmux_alive("after_clip"):
    time.sleep(300)
chain_log = "logs/pca_clip/after_clip_extract.log"
if "queue started" not in open(chain_log).read():
    fail("making the CLIP labels on ImageNet 2012", chain_log)
ari = "results/pca_clip/labels_2012_vs_paper.csv"
inbox("CLIP labels for ImageNet 2012 are ready, and the 18 training runs have started (about 30 h).\n\n"
      "Agreement of the new labels with the paper's 2010 label files, on the images both ImageNet versions share "
      "(adjusted Rand index: 1 = identical partition, 0 = chance):\n\n" + table(ari), "pca-labels-ready")

# ---------------------------------------------------------------- 2. the training queue
# guard: the first run must keep (almost) all images, i.e. the new labels cover the ImageNet 2012 files
first_log = os.path.expanduser("~/visreps/logs_mahkameh/pca_clip_K2_seed1.log")
for _ in range(60):
    if os.path.exists(first_log) and "Coarse labels: kept" in open(first_log).read():
        break
    time.sleep(30)
kept = re.findall(r"Coarse labels: kept (\d+)/(\d+)", open(first_log).read()) if os.path.exists(first_log) else []
if not kept or min(int(a) / int(b) for a, b in kept) < 0.98:
    sh("tmux kill-session -t pca_queue")
    sh("pkill -f 'checkpoint_dir=customcnn_pca_clip2012'")
    fail(f"label coverage check (kept {kept or 'no log line'}; queue stopped)", first_log)
say(f"label coverage OK: {kept}")
time.sleep(120)
while tmux_alive("pca_queue"):
    time.sleep(600)
qlog = open("logs/pca_clip/queue.log").read()
gave_up = [l for l in qlog.splitlines() if "GAVE UP" in l or "FAILED" in l]
say(f"queue finished; problems: {len(gave_up)}")

# ---------------------------------------------------------------- 3. whole brain (infants)
wb_log = "logs/pca_clip/wholebrain.log"
if not os.path.exists("data/brain_rdms_wholebrain/ninemonth.npy"):
    if sh("./venv/bin/python build_wholebrain_rdms.py", wb_log):
        say("whole-brain RDMs failed; continuing with the ROIs only")

# ---------------------------------------------------------------- 4. RSA catch-up (adds whole brain everywhere)
rsa_log = "logs/pca_clip/rsa_final.log"
for k in KS:
    for s in SEEDS:
        sh(f"CUDA_VISIBLE_DEVICES= {VPY} rsa_checkpoints_paper.py --run-dir {RUN_DIR} --n-classes {k} --seed {s} "
           f"--bn imagenet", rsa_log)
for s in SEEDS:
    sh(f"CUDA_VISIBLE_DEVICES= {VPY} rsa_checkpoints_paper.py --n-classes 1000 --seed {s} --bn imagenet "
       f"--out-dir results/pca_clip", rsa_log)
say("RSA catch-up done")

# ---------------------------------------------------------------- 5. analysis
an_log = "logs/pca_clip/analysis.log"
if sh("./venv/bin/python analyze_pca_clip.py --n-boot 1000", an_log):
    fail("the analysis (analyze_pca_clip.py)", an_log)
say("analysis done")

# ---------------------------------------------------------------- 6. W&B
wb_up = "logs/pca_clip/wandb_final.log"
rc = 0
for s in SEEDS:
    rc |= sh(f"{VPY} log_pca_clip_wandb.py --k 1000 --seed {s}", wb_up)
rc |= sh(f"{VPY} log_pca_clip_wandb.py --summary --k 0 --seed 0", wb_up)
say(f"W&B upload {'done' if rc == 0 else 'had errors, see ' + wb_up}")

# ---------------------------------------------------------------- 7. report
done_runs = len(glob.glob(f"results/pca_clip/rsa_K*_bnimagenet_seed*.csv"))
here = os.getcwd()
body = f"""**The CLIP-PCA sweep (row 3 setup) has finished.** {done_runs} RSA files: 6 class counts × 3 seeds, plus K = 1000 (row 3).
{'⚠️ Problems in the queue:\n' + chr(10).join('- ' + l for l in gave_up) if gave_up else 'All runs finished without problems.'}

How to read it: raw RSA (Spearman ρ) at epoch 20, layer fc2. Compare **within an age group only**: infant data is noisier, so infant ρ is lower for every model.

![RSA against number of classes, fc2]({here}/results/pca_clip/rsa_vs_K_fc2.png)

**Q1: do infants align best with coarser objectives?** best_K = K with the highest ρ. slope = change in ρ per doubling of K; negative means coarser aligns better. Its 95% CI comes from resampling the 36 images.

{table('results/pca_clip/q1_infants.csv', ['group', 'region', 'best_K', 'slope_per_doubling', 'slope_lo', 'slope_hi'])}

**Q2: do adults align equally with coarse and fine?** diff = ρ(K) − ρ(1000). "equal" = the 95% CI stays within ±0.05.

{table('results/pca_clip/q2_adults.csv', ['region', 'K', 'diff', 'diff_lo', 'diff_hi', 'equal', 'K_better', 'K_worse'])}

Full tables, best-layer figure and peak-epoch numbers: `results/pca_clip/`. W&B: project alexnet-brain, group `pca_clip_rsa` (+ the training runs `pca_clip_K<K>_seed<S>`).
I haven't interpreted these yet. Ask me in the chat and I'll go through them with you."""
inbox(body, "pca-final-report")
say("ALL DONE")
