#!/bin/bash
#SBATCH --job-name=geo_cvae_b100_5cv
#SBATCH --output=geo_cvae_b100_5cv_s%a_%j.out
#SBATCH --error=geo_cvae_b100_5cv_s%a_%j.err
#SBATCH --array=1-14
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

set -euo pipefail

SCAFFOLD=${SLURM_ARRAY_TASK_ID}

BETA_LABEL=100
WARMUP=50
C_VALUE=1.0
SEED=1024
CV_SPLITS=5

BASE_DIR="/mnt/shared/scratch/zzhang/hawaii_300"

PYTHON_SCRIPT="${BASE_DIR}/testing_cVAE_MLP_Population_Region_LR_5_cv.py"

ROOT_DIR="${BASE_DIR}/scaffold_${SCAFFOLD}/outputs_mlpcvae_scaffold${SCAFFOLD}_conditionisland_beta${BETA_LABEL}_warmup${WARMUP}_allblocks_test"

OUT_DIR="${ROOT_DIR}/geography_cvae_logistic_5fold_cv_results"

OUT_CSV="${OUT_DIR}/window_level_population_region_island_cvae_logistic_metrics.csv"

mkdir -p "${OUT_DIR}"

echo "============================================================"
echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Scaffold: ${SCAFFOLD}"
echo "Model: island-conditioned cVAE"
echo "Tasks: Population, Region and Island classification"
echo "Root directory: ${ROOT_DIR}"
echo "Output CSV: ${OUT_CSV}"
echo "C: ${C_VALUE}"
echo "Seed: ${SEED}"
echo "CV folds: ${CV_SPLITS}"
echo "============================================================"

cd "${BASE_DIR}"

source /mnt/apps/users/zzhang/conda/etc/profile.d/conda.sh
conda activate vae


python "${PYTHON_SCRIPT}" \
    --root_dir "${ROOT_DIR}" \
    --scaffold "${SCAFFOLD}" \
    --base_dir "${BASE_DIR}" \
    --n_blocks auto \
    --out_csv "${OUT_CSV}" \
    --C "${C_VALUE}" \
    --seed "${SEED}" \
    --cv_splits "${CV_SPLITS}"


echo "============================================================"
echo "cVAE geographic LR classification completed"
echo "Scaffold: ${SCAFFOLD}"
echo "Tasks: Population, Region and Island"
echo "Output: ${OUT_CSV}"
echo "Finished: $(date)"
echo "============================================================"