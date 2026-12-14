#!/bin/bash
# ── HYPERFIND SLURM batch script for Model A (Random Forest) ──────────────────
#
# The forest runs on CPUs only, so this requests no GPU and does not pass --nv to Singularity.
# (Models B and C use scripts/slurm_train.sh and the L40S GPU partition.)
#
#   Submit:   sbatch scripts/slurm_rf.sh
#   Resize:   sbatch --cpus-per-task=16 --mem=48G scripts/slurm_rf.sh
#   Extra config overrides are passed through to the trainer:
#             sbatch scripts/slurm_rf.sh --set model.mode=concat --set output.run_dir=runs/rf_concat
#
# PARTITION / ACCOUNT: the defaults below are a guess.  slurm_train.sh documents only the l40s
# partition (account l40sfree) as authorised for this project, and lists `ada` as CPU-only nodes.
# Check with `sinfo` / `sacctmgr show assoc user=$USER` which CPU partition and account you may use and
# override at submit time, e.g.  sbatch --partition=<cpu-partition> --account=<account> scripts/slurm_rf.sh
#
# The number of forest workers is taken from --cpus-per-task (n_jobs), so the job never starts more
# workers than it was allocated.
#
# Outputs (in output.run_dir, default runs/rf_baseline): rf_model.joblib, results.json,
# predictions_val.csv, predictions_test.csv, tb/ and the IQM cache.  Evaluate with
#   python -m hyperfind.evaluation.evaluate runs/rf_baseline/predictions_test.csv --names rf --out eval.json

#SBATCH --account=l40sfree
#SBATCH --job-name=hyperfind-rf
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=ada

CONFIG="configs/rf.yaml"
SIF="hyperfind.sif"
# Slurm runs a copy of this script from its spool directory, so locate the repo from the directory
# sbatch was run in (the repo root), not from this file's path.
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG_DIR="${REPO_DIR}/logs"
DATA_DIR="${REPO_DIR}/data"
N_JOBS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "${LOG_DIR}"

echo "======================================================"
echo " HYPERFIND training — model: rf (CPU)"
echo " Partition: ${SLURM_JOB_PARTITION}"
echo " Config:    ${CONFIG}   n_jobs=${N_JOBS}"
echo " Node:      $(hostname)"
echo " Date:      $(date)"
echo "======================================================"

BIND_ARGS="--bind ${REPO_DIR}:/workspace"
if [ -d "${DATA_DIR}" ]; then
    BIND_ARGS="${BIND_ARGS} --bind ${DATA_DIR}:/data"
fi

singularity exec \
    ${BIND_ARGS} \
    --env PYTHONPATH=/workspace \
    "${SIF}" \
    python -m hyperfind.training.train_rf \
        --config "/workspace/${CONFIG}" \
        --set "n_jobs=${N_JOBS}" \
        "$@"

echo "======================================================"
echo " Done: $(date)"
echo "======================================================"
