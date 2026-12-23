#!/bin/bash
# ── HYPERFIND SLURM batch script ──────────────────────────────────────────────
#
# UCT RochHPC cluster — partition/resource guide:
#
#   Authorised partition: l40s  (l40sfree group; srvrocgpu012-016, L40S 48 GB)
#   GPU type granted: l40s  (NB: lower-case L, not number 1)
#   Max wall time:    48:00:00
#
#   Submit:
#     Model C (3D ResNet):  sbatch scripts/slurm_train.sh resnet3d
#     Model B (CNN/MIL):    sbatch scripts/slurm_train.sh cnn
#     Model A (RF):         sbatch scripts/slurm_rf.sh   (CPU only; no GPU requested)
#
#   Avoid:
#     --partition=gpumk  (Pascal nodes, insufficient for 3D ResNet)
#     --partition=ada    (CPU-only nodes)
#
# Override partition at submit time without editing this file:
#   sbatch --partition=l40s scripts/slurm_train.sh resnet3d
#
# The first positional argument selects the model (default: resnet3d); any further arguments are passed to the
# trainer, e.g.  sbatch scripts/slurm_train.sh cnn --set training.n_epochs=30
#
# Email notifications (begin / end / fail):
#   Set your address once, e.g. in ~/.bashrc, and sbatch picks it up from the
#   environment (no address is stored in this repository):
#       export SBATCH_MAIL_USER=you@example.com
#   or pass it for a single submission:
#       sbatch --mail-user=you@example.com scripts/slurm_train.sh cnn
#   Environment variables override #SBATCH lines in this file, and command-line
#   options override both.  Without an address Slurm falls back to your cluster
#   username, which usually does not reach an inbox; check a submitted job with
#       scontrol show job <jobid> | grep MailUser

# ── Resource requests ─────────────────────────────────────────────────────────
#SBATCH --account=l40sfree
#SBATCH --job-name=hyperfind
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --time=48:00:00          # l40s partition maximum
#SBATCH --nodes=1
#SBATCH --ntasks=2               # match cluster example (2 tasks per GPU node)
#SBATCH --cpus-per-task=4        # 2 tasks × 4 CPUs = 8 total; covers DataLoader workers
#SBATCH --mem=64G                # 64 GB comfortable for 3D volumes
#SBATCH --gres=gpu:l40s:1        # request specifically an L40S card (lower-case L)
#SBATCH --partition=l40s         # srvrocgpu012-016; L40S 48 GB VRAM

# ── Environment ───────────────────────────────────────────────────────────────
MODEL=${1:-resnet3d}
if [ "${MODEL}" = "rf" ]; then
    echo "Model A (Random Forest) is CPU-only: use  sbatch scripts/slurm_rf.sh  instead." >&2
    exit 1
fi
CONFIG="configs/${MODEL}.yaml"
SIF="hyperfind.sif"
# Slurm runs a copy of this script from its spool directory, so locate the repo from the directory
# sbatch was run in (the repo root), not from this file's path.
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG_DIR="${REPO_DIR}/logs"
DATA_DIR="${REPO_DIR}/data"           # bind-mount alongside repo for NIfTI/cache access
# Optional: keep the data and the run outputs on /scratch (the /home quota is small).  Before sbatch:
#     export HYPERFIND_WORKDIR=/scratch/<user>/hyperfind
# <workdir>/data (W1_LF/, W2_LF/, labels/) is then used instead of <repo>/data, and <workdir> is bound into
# the container at the same path, so output paths under it work, e.g.
#     --set output.run_dir=${HYPERFIND_WORKDIR}/runs/...
# Singularity binds only $HOME, /tmp and the current directory by default, so anything on /scratch has to be
# bound explicitly.
if [ -n "${HYPERFIND_WORKDIR:-}" ]; then
    if [ ! -d "${HYPERFIND_WORKDIR}" ]; then
        echo "HYPERFIND_WORKDIR=${HYPERFIND_WORKDIR} is not a directory." >&2
        exit 1
    fi
    DATA_DIR="${HYPERFIND_WORKDIR}/data"
fi

mkdir -p "${LOG_DIR}"

echo "======================================================"
echo " HYPERFIND training — model: ${MODEL}"
echo " Partition: ${SLURM_JOB_PARTITION}"
echo " Config:    ${CONFIG}"
echo " SIF:       ${SIF}"
echo " Repo:      ${REPO_DIR}"
echo " Node:      $(hostname)"
echo " Date:      $(date)"
echo "======================================================"

# ── GPU sanity check ──────────────────────────────────────────────────────────
singularity exec --nv "${SIF}" python -c \
    "import torch; print('CUDA available:', torch.cuda.is_available()); \
     [print('  GPU', i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"

# ── Run training ──────────────────────────────────────────────────────────────
# --bind mounts the repo and (if it exists) a separate data directory so that
# NIfTI files and volume caches stored outside the repo are also reachable.
# Machine-specific settings (data and label paths) go in configs/local.yaml, which is gitignored and layered on top
# of the model config when it exists; see configs/hpc.example.yaml.
CONFIGS="/workspace/${CONFIG}"
if [ -f "${REPO_DIR}/configs/local.yaml" ]; then
    CONFIGS="${CONFIGS} /workspace/configs/local.yaml"
fi
echo " Configs:   ${CONFIGS}"

BIND_ARGS="--bind ${REPO_DIR}:/workspace"
if [ -n "${HYPERFIND_WORKDIR:-}" ]; then
    BIND_ARGS="${BIND_ARGS} --bind ${HYPERFIND_WORKDIR}:${HYPERFIND_WORKDIR}"
fi
if [ -d "${DATA_DIR}" ]; then
    BIND_ARGS="${BIND_ARGS} --bind ${DATA_DIR}:/data"
fi

singularity exec --nv \
    ${BIND_ARGS} \
    --env PYTHONPATH=/workspace \
    "${SIF}" \
    python -m "hyperfind.training.train_${MODEL}" \
        --config ${CONFIGS} \
        "${@:2}"

STATUS=$?   # keep the training exit code: the echo below must not turn a crash into COMPLETED

echo "======================================================"
echo " Done: $(date)"
echo "======================================================"
exit "${STATUS}"
