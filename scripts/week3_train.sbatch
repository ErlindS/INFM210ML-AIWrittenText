#!/bin/bash
# Week 3: Fine-Tuning DistilRoBERTa auf DACHS – SLURM-Array, ein Task pro Split.
#
# Einmalig vorher auf dem Login-Node (hat Internet):
#   HF_HOME=$PWD/hf_cache .venv/bin/python src/transformer.py --download
#
# Starten (aus dem Repo-Root, damit logs/ und .venv gefunden werden):
#   sbatch scripts/week3_train.sbatch                                   # alle 7 Splits
#   sbatch --array=0,4 scripts/week3_train.sbatch                       # nur random + logo_llama2
#   sbatch --export=ALL,SUBSAMPLE=10000 scripts/week3_train.sbatch      # Train subsamplen
#   sbatch --export=ALL,OUTPUT_DIR=/pfad/zum/workspace scripts/week3_train.sbatch
#   sbatch -p <partition> scripts/week3_train.sbatch                    # Partition überschreiben
#
# Danach (wenn alle Tasks fertig sind):
#   .venv/bin/python src/transformer.py --merge
#
# Task-ID -> Split: 0 random | 1 logo_claude | 2 logo_falcon | 3 logo_gpt
#                   4 logo_llama2 | 5 logo_mistral | 6 logo_palm
#
# TODO (DACHS): Partition-Namen per `sinfo` prüfen und unten eintragen; ggf. GPU-Typ
#               ergänzen, z. B. --gres=gpu:<typ>:1.
#SBATCH --job-name=distilroberta
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail

SPLITS=(random logo_claude logo_falcon logo_gpt logo_llama2 logo_mistral logo_palm)
SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}

REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"

# Modell kommt aus dem vorab gefüllten Cache – Compute-Nodes brauchen kein Internet.
export HF_HOME="$REPO/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# print()-Ausgaben sofort ins SLURM-Log schreiben (sonst gepuffert)
export PYTHONUNBUFFERED=1

# Falls DACHS Module nutzt (z. B. CUDA/Python), hier laden:
# module load devel/cuda

source .venv/bin/activate

ARGS=(--split "$SPLIT" --num-workers 4)
if [[ -n "${SUBSAMPLE:-}" ]]; then
    ARGS+=(--subsample "$SUBSAMPLE")
fi
if [[ -n "${OUTPUT_DIR:-}" ]]; then
    ARGS+=(--output-dir "$OUTPUT_DIR")
fi

echo "Job ${SLURM_ARRAY_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID} -> $SPLIT  (Host: $(hostname))"
nvidia-smi || true
python src/utils/check_gpu.py
python src/transformer.py "${ARGS[@]}"
