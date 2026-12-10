"""Unattended run of the advisor's four steps (01.12.26) for the CLIP-PCA K-sweep models. Start once in tmux and leave it:

    tmux new -s advisor_steps './venv/bin/python run_advisor_steps.py'

Steps, one after the other (a finished step is skipped, so it is safe to start again after a crash or reboot):
  1. build_subject_pairs.py            run -> subject grouping of the brain data      (data/brain_subject_pairs/)
  2. analyze_pca_clip_subjects.py      noise ceiling, normalised RSA, subject CIs, tests  (results/pca_clip/subjects_*.csv ...)
  3. dim_lib.py --self-test            the two dimensionality measures on synthetic data with known answers
  4. dimensionality_checkpoints.py     21 (K, seed) runs x 21 epochs on one FREE GPU (< 1 GB in use; waits if none)
  5. plot_dimensionality.py            tables and figures                              (results/dimensionality/)
  6. W&B uploads (non-fatal)           log_pca_clip_wandb.py --summary, log_dimensionality_wandb.py
  7. one report to the Plannotator Inbox thread "CLIP-PCA K sweep (row 3)"
If a step fails the supervisor stops, posts the last log lines to the Inbox and runs nothing after it.
Stop it any time:  tmux kill-session -t advisor_steps
Logs: logs/advisor_steps/supervisor.log and one log per step. Nothing is committed or pushed.
"""
import json
import os
import subprocess
import sys
import time
import traceback

import pandas as pd

os.chdir("/home/mahkameh/alexnet_brain")
PY = "./venv/bin/python"                       # CPU steps (no torch needed)
VPY = os.path.expanduser("~/visreps/.venv/bin/python")  # torch + visreps (checkpoints, W&B)
LOGDIR = "logs/advisor_steps"
THREAD_REPLY_TO = "msg_01M8QHTB98PW8R6R8M3FCCDKV0"  # the Inbox thread "CLIP-PCA K sweep (row 3)"
KS, SEEDS, N_EPOCHS = [2, 4, 8, 16, 32, 64, 1000], [1, 2, 3], 21
ROWS_FULL = N_EPOCHS * 42                      # rows of one finished dim_K<K>_seed<S>.csv
MAX_TRIES = 3
DRY = "--dry-report" in sys.argv                # TEST ONLY: build the report from the files there are, print it, send nothing
DM = os.environ.get("DIM_OUT", "results/dimensionality")
os.makedirs(LOGDIR, exist_ok=True)


def say(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(f"{LOGDIR}/supervisor.log", "a") as f:
        f.write(line + "\n")


def sh(cmd, log):
    with open(log, "a") as f:
        f.write(f"\n$ {cmd}   ({time.strftime('%Y-%m-%d %H:%M:%S')})\n")
        f.flush()
        return subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT).returncode


def inbox(body, key, attachments=None):
    if DRY:
        print(body)
        return
    msg = {"reply_to": THREAD_REPLY_TO, "body": body, "idempotency_key": key}
    if attachments:
        msg["attachments"] = [os.path.abspath(a) for a in attachments if os.path.exists(a)]
    r = subprocess.run(["plannotator", "inbox", "call", "send_message", "-"], input=json.dumps(msg), text=True,
                       capture_output=True)
    say(f"inbox message '{key}': {'sent' if r.returncode == 0 else 'FAILED ' + (r.stderr or r.stdout).strip()[:300]}")


def fail(what, logfile):
    say(f"FAILED: {what}")
    tail = subprocess.run(f"tail -n 20 {logfile}", shell=True, capture_output=True, text=True).stdout
    inbox(f"**The advisor-steps run stopped: {what}.**\n\nLast lines of `{logfile}`:\n\n```\n{tail}\n```\n\n"
          "Nothing after this step ran; everything finished before it is kept. After fixing, start it again "
          "(`tmux new -s advisor_steps './venv/bin/python run_advisor_steps.py'`): finished steps are skipped.",
          f"advisor-fail-{what[:24]}-{int(time.time())}")
    raise SystemExit(1)


def run_step(name, cmd, done, tries=1):
    if done():
        say(f"{name}: already finished, skipped")
        return
    log = f"{LOGDIR}/{name}.log"
    for attempt in range(1, tries + 1):
        say(f"{name}: running (attempt {attempt}/{tries})")
        t0 = time.time()
        rc = sh(cmd, log)
        if rc == 0 and done():
            say(f"{name}: finished in {(time.time() - t0) / 60:.1f} min")
            return
        say(f"{name}: attempt {attempt} ended with exit {rc}" + ("" if rc else " but the output is incomplete"))
        time.sleep(60)
    fail(name, log)


def gpu_mem_mb(gpu):
    r = subprocess.run(f"nvidia-smi --id={gpu} --query-gpu=memory.used --format=csv,noheader,nounits", shell=True,
                       capture_output=True, text=True)
    return int(r.stdout.strip() or 99999)


def free_gpu():
    """Wait until some GPU has < 1 GB in use (as last week's queue did); return its index."""
    waited = 0
    while True:
        for g in range(4):
            if gpu_mem_mb(g) < 1000:
                return g
        if waited % 3600 == 0:
            say("no free GPU, waiting")
        time.sleep(300)
        waited += 300


def dim_done():
    for k in KS:
        for s in SEEDS:
            f = f"results/dimensionality/dim_K{k}_seed{s}.csv"
            if not os.path.exists(f) or len(pd.read_csv(f)) < ROWS_FULL:
                return False
    return True


def md_table(df, n=40):
    df = df.head(n)
    rows = [" | ".join(map(str, df.columns)), " | ".join("---" for _ in df.columns)]
    rows += [" | ".join(map(str, r)) for r in df.itertuples(index=False)]
    return "\n".join(f"| {r} |" for r in rows)


def report():
    main = ["wholebrain", "EVC", "V1", "LOC", "VVC"]
    nc = pd.read_csv("results/pca_clip/noise_ceiling.csv")
    t = nc[nc.region.isin(main)].copy()
    t["ceiling"] = t.apply(lambda r: f"{r.nc:.2f}" if r.nc_ok else "not estimable", axis=1)
    t = t.pivot(index="region", columns="group", values="ceiling").reindex(main)[["twomonth", "ninemonth", "adult"]]
    t = t.fillna("-").reset_index()
    sl = pd.read_csv("results/pca_clip/subjects_slopes.csv")
    sl = sl[(sl.family == "main") & (sl.layer_choice == "fc2")].copy()
    sl["slope per doubling of K [95% CI]"] = sl.apply(
        lambda r: f"{r.slope_per_doubling:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]", axis=1)
    sl["p (FDR)"] = sl.p_fdr.map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
    sl = sl[["group", "region", "n_subjects", "slope per doubling of K [95% CI]", "p (FDR)"]]
    q = pd.read_csv(f"{DM}/dim_quadratic.csv")
    q = q[(q.epoch == 20) & (q.readout == "gap")].groupby(["K", "measure"]).quad_coef.mean().unstack().round(1)
    q0 = pd.read_csv(f"{DM}/dim_quadratic.csv")
    q0 = q0[(q0.epoch == 0) & (q0.readout == "gap")].groupby("measure").quad_coef.mean().round(1)
    q = q.reset_index().rename(columns={"ED": "quad. coef. ED", "ID": "quad. coef. ID"})
    pc, dm = os.path.abspath("results/pca_clip"), os.path.abspath(DM)
    body = f"""**The four advisor steps (01.12.26) are done for the K-sweep models** (CustomCNN, K = 2 to 64 and 1000, 3 seeds, BatchNorm re-estimated; all 21 epochs). Nothing was trained, nothing committed, no earlier result file was overwritten.

### 1. Noise ceiling (split-half over subjects, Spearman-Brown, square root)

{md_table(t)}

"not estimable" = the ceiling cannot be told apart from 0, so the normalised value is left empty there. Full table (all 15 regions, CIs): `results/pca_clip/noise_ceiling.csv`.

### 2. Normalised alignment

`rho / ceiling`, with the ceiling recomputed in every leave-one-subject-out round: `subjects_rsa.csv` (epoch 20, fc2 and best layer) and `subjects_rsa_epochs.csv` (fc2, every epoch).

![rho against K, normalised]({pc}/rsa_vs_K_fc2_normalised.png)

### 3. Subject CIs and tests (Q1: slope of rho per doubling of K, fc2, epoch 20, main regions, BH-FDR per age group)

{md_table(sl)}

Positive slope = a finer K aligns better. Where it is significantly positive (e.g. 2-month EVC, V1, whole brain; 9-month whole brain; adult EVC, V1) this is the opposite of "coarser labels align better"; adult VVC is significantly negative. Tests use the raw rho; Q2 (K against K = 1000, "equal" within ±0.05) is in `subjects_K_vs_1000.csv`.

![rho against K with subject CIs]({pc}/rsa_vs_K_fc2_subjects.png)

![rho over training]({pc}/rsa_over_training_subjects.png)

### 4. Dimensionality (Galella et al. 2025: effective ED and intrinsic ID, 5,000 ImageNet validation images)

Quadratic coefficient against relative depth, epoch 20, main readout (negative = dimensionality collapses in the late layers); untrained network: ED {q0.get('ED')}, ID {q0.get('ID')}.

{md_table(q)}

![dimensionality against depth]({dm}/dim_vs_depth.png)

![dimensionality over training]({dm}/dim_over_training.png)

![quadratic coefficient against K]({dm}/dim_quadratic_vs_K.png)

Robustness figure (two control readouts): `results/dimensionality/dim_controls.png`.

### Five points to settle with the advisor
1. Uncertainty comes from leaving out one subject at a time (jackknife on the group number), not from a separate score per subject: the dataset layout does not support per-subject scores.
2. Subject CIs treat the 36 images as fixed, so they are much narrower than last week's image CIs. Which kind should carry the conclusions?
3. Regions without a usable ceiling (LOC in all groups, FG2, 2-month LO/LOCla/LOClp, 9-month LOCla/LOClp): is "ceiling not estimable" acceptable?
4. Test settings: ±0.05 margin for "equal", one-sided test against 0, FDR families (per age group; per-epoch tests are a separate exploratory family).
5. Dimensionality uses 5,000 ImageNet validation images instead of the paper's THINGS images (not on this machine).

Logs: `logs/advisor_steps/`. W&B: runs `pca_clip_rsa_summary` and `dimensionality_summary` (group pca_clip_rsa)."""
    inbox(body, "advisor-steps-report-v1", [f"results/pca_clip/noise_ceiling.csv", f"{pc}/subjects_rsa.csv",
                                            f"{pc}/subjects_slopes.csv", f"{pc}/subjects_K_vs_1000.csv",
                                            f"{dm}/dim_summary.csv", f"{dm}/dim_controls.png"])


if DRY:
    report()
    raise SystemExit(0)
say("supervisor started")

run_step("1_subject_pairs", f"{PY} build_subject_pairs.py",
         lambda: all(os.path.exists(f"data/brain_subject_pairs/{f}") for f in
                     ["adult_rois.npz", "ninemonth_rois.npz", "twomonth_rois.npz", "ninemonth_wholebrain.npz",
                      "twomonth_wholebrain.npz", "subjects.csv"]))
run_step("2_subject_stats", f"{PY} analyze_pca_clip_subjects.py",
         lambda: all(os.path.exists(f"results/pca_clip/{f}") for f in
                     ["noise_ceiling.csv", "subjects_rsa.csv", "subjects_slopes.csv", "subjects_K_vs_1000.csv",
                      "subjects_rsa_epochs.csv", "rsa_over_training_subjects.png"]))
say("3_dim_selftest: running")
if sh(f"CUDA_VISIBLE_DEVICES= {VPY} dim_lib.py --self-test", f"{LOGDIR}/3_dim_selftest.log"):
    fail("3_dim_selftest", f"{LOGDIR}/3_dim_selftest.log")
say("3_dim_selftest: passed")

# step 4: pick a free GPU before every attempt (the script is incremental: it skips finished epochs)
if dim_done():
    say("4_dimensionality: already finished, skipped")
else:
    for attempt in range(1, MAX_TRIES + 1):
        gpu = free_gpu()
        say(f"4_dimensionality: running on GPU {gpu} (attempt {attempt}/{MAX_TRIES})")
        t0 = time.time()
        rc = sh(f"CUDA_VISIBLE_DEVICES={gpu} {VPY} dimensionality_checkpoints.py", f"{LOGDIR}/4_dimensionality.log")
        if rc == 0 and dim_done():
            say(f"4_dimensionality: finished in {(time.time() - t0) / 60:.1f} min")
            break
        say(f"4_dimensionality: attempt {attempt} ended with exit {rc}")
        time.sleep(120)
    else:
        fail("4_dimensionality", f"{LOGDIR}/4_dimensionality.log")

run_step("5_plots", f"{PY} plot_dimensionality.py",
         lambda: all(os.path.exists(f"results/dimensionality/{f}") for f in
                     ["dim_quadratic.csv", "dim_summary.csv", "dim_vs_depth.png", "dim_over_training.png",
                      "dim_quadratic_vs_K.png", "dim_controls.png"])
         and os.path.getmtime("results/dimensionality/dim_quadratic.csv") >
         max(os.path.getmtime(f"results/dimensionality/dim_K{k}_seed{s}.csv") for k in KS for s in SEEDS))

# step 6: W&B is a copy for convenience: a failure is noted, not fatal
for name, cmd in [("6a_wandb_pca_clip", f"{VPY} log_pca_clip_wandb.py --summary"),
                  ("6b_wandb_dimensionality", f"{VPY} log_dimensionality_wandb.py")]:
    if os.path.exists(f"{LOGDIR}/{name}.ok"):
        say(f"{name}: already uploaded, skipped")
        continue
    rc = sh(cmd, f"{LOGDIR}/{name}.log")
    say(f"{name}: {'uploaded' if rc == 0 else f'FAILED (exit {rc}); rerun by hand, results are local'}")
    if rc == 0:
        open(f"{LOGDIR}/{name}.ok", "w").close()

if not os.path.exists(f"{LOGDIR}/report.sent"):
    try:
        report()
    except Exception:
        with open(f"{LOGDIR}/report.log", "a") as f:
            f.write(traceback.format_exc())
        fail("report", f"{LOGDIR}/report.log")
    open(f"{LOGDIR}/report.sent", "w").close()
say("all done")
