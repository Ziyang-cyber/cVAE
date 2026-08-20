#!/bin/bash
#SBATCH --job-name=cvae_island_b100
#SBATCH --output=cvae_island_b100_s%a_%j.out
#SBATCH --error=cvae_island_b100_s%a_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --array=1-14
#SBATCH --time=64:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=16

set -euo pipefail

# ============================================================
# Configuration
# ============================================================

SCAFFOLD=${SLURM_ARRAY_TASK_ID}

BETA=100
WARMUP=50
MAX_EPOCHS=200
LATENT_DIM=16
SEED=1024
FINAL_TEST_SIZE=0.5

BASE_DIR="/mnt/shared/scratch/zzhang/hawaii_300"
SCAFFOLD_DIR="${BASE_DIR}/scaffold_${SCAFFOLD}"

PYTHON_SCRIPT="${BASE_DIR}/training_cVAE_MLP_island_b100.py"

INPUT_DIR="${SCAFFOLD_DIR}/out_scaffold${SCAFFOLD}_morph_geography"

LD_BLOCK_PKL="${SCAFFOLD_DIR}/scaffold_${SCAFFOLD}_merged_ld_blocks.pkl"

SAVE_DIR="${SCAFFOLD_DIR}/outputs_mlpcvae_scaffold${SCAFFOLD}_conditionisland_beta${BETA}_warmup${WARMUP}_allblocks_test"

# ============================================================
# Environment
# ============================================================

cd "${BASE_DIR}"

source /mnt/apps/users/zzhang/conda/etc/profile.d/conda.sh
conda activate vae

echo "============================================================"
echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Scaffold: ${SCAFFOLD}"
echo "Input: ${INPUT_DIR}"
echo "Output: ${SAVE_DIR}"
echo "============================================================"

nvidia-smi


mkdir -p "${SAVE_DIR}"

# ============================================================
# Number of LD blocks
# ============================================================

N_BLOCKS=$(python -c '
import pickle
import sys

with open(sys.argv[1], "rb") as handle:
    ld_object = pickle.load(handle)

print(len(ld_object["merged_blocks"]))
' "${LD_BLOCK_PKL}")

echo "Number of LD blocks: ${N_BLOCKS}"

# ============================================================
# Train all blocks sequentially
# ============================================================

for (( BLOCK_ID=0; BLOCK_ID<N_BLOCKS; BLOCK_ID++ )); do

    BLOCK_LABEL=$(printf "%03d" "${BLOCK_ID}")
    BLOCK_DIR="${SAVE_DIR}/block_${BLOCK_LABEL}"

    echo "============================================================"
    echo "Scaffold: ${SCAFFOLD}"
    echo "Block: ${BLOCK_ID}/$((N_BLOCKS - 1))"
    echo "Start time: $(date)"
    echo "============================================================"

    # Skip only when the essential outputs already exist.
    if [[ -s "${BLOCK_DIR}/best_model.pt" ]] &&
       [[ -s "${BLOCK_DIR}/train_mu.npy" ]] &&
       [[ -s "${BLOCK_DIR}/val_mu.npy" ]] &&
       [[ -s "${BLOCK_DIR}/test_mu.npy" ]] &&
       [[ -s "${BLOCK_DIR}/island_train.npy" ]]; then

        echo "[Skip] Block ${BLOCK_ID} is already complete."
        continue
    fi

    python "${PYTHON_SCRIPT}" \
        --scaffold "${SCAFFOLD}" \
        --base_dir "${BASE_DIR}" \
        --out_dir "${INPUT_DIR}" \
        --ld_block_pkl "${LD_BLOCK_PKL}" \
        --save_dir "${SAVE_DIR}" \
        --block_id "${BLOCK_ID}" \
        --max_epochs "${MAX_EPOCHS}" \
        --latent_dim "${LATENT_DIM}" \
        --beta "${BETA}" \
        --beta_warmup_epochs "${WARMUP}" \
        --seed "${SEED}" \
        --final_test_size "${FINAL_TEST_SIZE}" \
        --use_ext_window


    echo "Finished block ${BLOCK_ID}: $(date)"

done

echo "============================================================"
echo "All blocks completed"
echo "Scaffold: ${SCAFFOLD}"
echo "Number of blocks: ${N_BLOCKS}"
echo "Output: ${SAVE_DIR}"
echo "Job finished: $(date)"
echo "============================================================"