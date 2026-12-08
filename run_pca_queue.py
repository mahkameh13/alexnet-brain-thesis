"""Queue for the CLIP-PCA sweep (slide 3, row 3 setup): 6 class counts x 3 seeds = 18 CustomCNN runs on 4 GPUs.

One worker per GPU. Each worker takes the next job and runs, on its own GPU:
  1. training      visreps_changes/run_pca_seed.sh K seed gpu   (~5 h; skipped if checkpoint_epoch_20.pth exists)
  2. BatchNorm     calibrate_bn_imagenet.py --run-dir customcnn_pca_clip2012 --n-classes K --seed S   (~35 min)
  3. RSA (CPU)     rsa_checkpoints_paper.py --run-dir customcnn_pca_clip2012 --n-classes K --seed S --bn imagenet
  4. W&B           log_pca_clip_wandb.py --k K --seed S   (training itself logs to W&B as pca_clip_K<K>_seed<S>)
Jobs are ordered coarsest first (K = 2, 4, 8, ...), so the first results are the coarse models.

Safety rules (shared machine, as in auto_pipeline.py):
  * a job only starts on a GPU with < 1 GB in use by anyone else; otherwise the worker waits
  * a crashed training is restarted from scratch (visreps cannot resume) at most twice; the partial
    checkpoint folder is moved aside to <folder>.crash<N> first so no epochs are mixed between attempts
  * nothing new starts if /home has less than 100 GB free

Run inside tmux:  tmux new -s pca_queue './venv/bin/python run_pca_queue.py'
Safe to restart: finished steps are skipped (training: epoch 20 exists; BN: cache files exist; RSA: incremental).
Log: logs/pca_clip/queue.log
"""
import os
import shutil
import subprocess
import threading
import time

os.chdir("/home/mahkameh/alexnet_brain")
GPUS = [0, 1, 2, 3]
KS = [2, 4, 8, 16, 32, 64]
SEEDS = [1, 2, 3]
RUN_DIR = "customcnn_pca_clip2012"
CKPT_ROOT = os.path.expanduser(f"~/visreps/model_checkpoints/{RUN_DIR}")
VPY = os.path.expanduser("~/visreps/.venv/bin/python")
MAX_RESTARTS, MIN_FREE_GB = 2, 100
LOG_DIR = "logs/pca_clip"
os.makedirs(LOG_DIR, exist_ok=True)

jobs = [(k, s) for k in KS for s in SEEDS]
lock = threading.Lock()


def say(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    with lock:
        print(line, flush=True)
        with open(f"{LOG_DIR}/queue.log", "a") as f:
            f.write(line + "\n")


def run(cmd, log):
    with open(log, "a") as f:
        return subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT).returncode


def gpu_mem_mb(gpu):
    r = subprocess.run(f"nvidia-smi --id={gpu} --query-gpu=memory.used --format=csv,noheader,nounits",
                       shell=True, capture_output=True, text=True)
    return int(r.stdout.strip() or 99999)


def wait_until_free(gpu):
    while True:
        free_gb = shutil.disk_usage("/home").free / 1e9
        if free_gb < MIN_FREE_GB:
            say(f"GPU {gpu}: only {free_gb:.0f} GB free on /home, waiting")
        elif gpu_mem_mb(gpu) > 1000:
            say(f"GPU {gpu}: busy ({gpu_mem_mb(gpu)} MiB in use), waiting")
        else:
            return
        time.sleep(300)


def train(k, s, gpu):
    folder = f"{CKPT_ROOT}/cfg{k}{'abc'[s - 1]}"
    for attempt in range(MAX_RESTARTS + 1):
        if os.path.exists(f"{folder}/checkpoint_epoch_20.pth"):
            return True
        if os.path.isdir(folder):  # partial run from a crash or an interrupted queue
            shutil.move(folder, f"{folder}.crash{attempt}")
            say(f"K={k} seed {s}: moved partial run aside to {folder}.crash{attempt}")
        wait_until_free(gpu)
        say(f"K={k} seed {s}: training on GPU {gpu} (attempt {attempt + 1})")
        rc = run(f"visreps_changes/run_pca_seed.sh {k} {s} {gpu}", f"{LOG_DIR}/train_K{k}_seed{s}.out")
        if os.path.exists(f"{folder}/checkpoint_epoch_20.pth"):
            say(f"K={k} seed {s}: training finished")
            return True
        say(f"K={k} seed {s}: training stopped early (exit {rc}); see ~/visreps/logs_mahkameh/pca_clip_K{k}_seed{s}.log")
    return False


def worker(gpu):
    while True:
        with lock:
            if not jobs:
                return
            k, s = jobs.pop(0)
        if not train(k, s, gpu):
            say(f"K={k} seed {s}: GAVE UP after {MAX_RESTARTS + 1} attempts")
            continue
        say(f"K={k} seed {s}: BatchNorm re-estimation on GPU {gpu}")
        rc = run(f"CUDA_VISIBLE_DEVICES={gpu} {VPY} calibrate_bn_imagenet.py --run-dir {RUN_DIR} --n-classes {k} --seed {s}",
                 f"{LOG_DIR}/bn_K{k}_seed{s}.log")
        if rc:
            say(f"K={k} seed {s}: BatchNorm re-estimation FAILED (exit {rc}), skipping RSA")
            continue
        rc = run(f"CUDA_VISIBLE_DEVICES= {VPY} rsa_checkpoints_paper.py --run-dir {RUN_DIR} --n-classes {k} --seed {s} --bn imagenet",
                 f"{LOG_DIR}/rsa_K{k}_seed{s}.log")
        say(f"K={k} seed {s}: RSA {'done' if rc == 0 else f'FAILED (exit {rc})'}")
        if rc == 0:
            rc = run(f"{VPY} log_pca_clip_wandb.py --k {k} --seed {s}", f"{LOG_DIR}/wandb_K{k}_seed{s}.log")
            say(f"K={k} seed {s}: W&B upload {'done' if rc == 0 else f'FAILED (exit {rc}), rerun log_pca_clip_wandb.py'}")


say(f"queue started: {len(jobs)} jobs on GPUs {GPUS}")
threads = [threading.Thread(target=worker, args=(g,)) for g in GPUS]
for i, t in enumerate(threads):
    t.start()
    time.sleep(60 if i < len(threads) - 1 else 0)  # stagger starts so data loaders don't all hit disk at once
for t in threads:
    t.join()
say("queue finished")
