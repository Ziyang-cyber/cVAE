#!/bin/bash
#SBATCH --job-name=top_shape_ven_cvae_b100
#SBATCH --output=top_shape_ven_cvae_b100_%j.out
#SBATCH --error=top_shape_ven_cvae_b100_%j.err
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4

set -euo pipefail

# ============================================================
# Configuration
# ============================================================

BASE_DIR="/mnt/shared/scratch/zzhang/hawaii_300"

SCRIPT="${BASE_DIR}/cvae_top_window_genomic_position_shape_venation.py"

SUMMARY_CSV="${BASE_DIR}/summary_scaffold1_14_shape_venation_cvae_beta100_allblocks_5fold_cv/merged_scaffold1_14_shape_venation_cvae_5fold_cv_summary.csv"

OUT_DIR="${BASE_DIR}/top_window_locations_shape_venation_cvae_beta100_5fold_cv"

TOP_N=10

SHAPE_METRIC="shape_cv_auc_mean"
VENATION_METRIC="venation_cv_auc_mean"

# ============================================================
# Job information
# ============================================================

echo "============================================================"
echo "Job started at: $(date)"
echo "Running on: $(hostname)"
echo "Task: Map top cVAE shape and venation windows"
echo "Python script: ${SCRIPT}"
echo "Summary CSV: ${SUMMARY_CSV}"
echo "Output directory: ${OUT_DIR}"
echo "============================================================"

# ============================================================
# Environment
# ============================================================

cd "${BASE_DIR}"

source /mnt/apps/users/zzhang/conda/etc/profile.d/conda.sh
conda activate vae

export MPLCONFIGDIR="${BASE_DIR}/.matplotlib_cache"

mkdir -p "${MPLCONFIGDIR}"
mkdir -p "${OUT_DIR}"

# ============================================================
# Run genomic-position mapping
# ============================================================

python "${SCRIPT}" \
    --base_dir "${BASE_DIR}" \
    --summary_csv "${SUMMARY_CSV}" \
    --out_dir "${OUT_DIR}" \
    --top_n "${TOP_N}" \
    --shape_metric "${SHAPE_METRIC}" \
    --venation_metric "${VENATION_METRIC}"

echo "============================================================"
echo "cVAE Shape/Venation top-window mapping completed"
echo "Output directory: ${OUT_DIR}"
echo "Finished at: $(date)"
echo "============================================================"