#!/bin/bash
#SBATCH --job-name=top_geo_cvae_b100
#SBATCH --output=top_geo_cvae_b100_%j.out
#SBATCH --error=top_geo_cvae_b100_%j.err
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4

set -euo pipefail

# ============================================================
# Configuration
# ============================================================

BASE_DIR="/mnt/shared/scratch/zzhang/hawaii_300"


SCRIPT="${BASE_DIR}/cvae_top_window_genomic_position_population_region.py"

# cVAE geography summary
SUMMARY_CSV="${BASE_DIR}/summary_scaffold1_14_geography_cvae_beta100_allblocks_5fold_cv/merged_scaffold1_14_population_region_island_cvae_5fold_cv_summary.csv"

OUT_DIR="${BASE_DIR}/top_window_locations_population_region_island_cvae_beta100_5fold_cv"

TOP_N=10

POPULATION_METRIC="population_cv_auc_mean"
REGION_METRIC="region_cv_auc_mean"
ISLAND_METRIC="island_cv_auc_mean"

WINDOW_TYPE="extended"

Y_MIN=0.0
Y_MAX=1.0

# ============================================================
# Job information
# ============================================================

echo "============================================================"
echo "Job started at: $(date)"
echo "Running on: $(hostname)"
echo "Task: Map top cVAE population, region and island windows"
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
    --population_metric "${POPULATION_METRIC}" \
    --region_metric "${REGION_METRIC}" \
    --island_metric "${ISLAND_METRIC}" \
    --window_type "${WINDOW_TYPE}" \
    --y_min "${Y_MIN}" \
    --y_max "${Y_MAX}"

echo "============================================================"
echo "cVAE top-window location mapping completed"
echo "============================================================"
echo "Finished at: $(date)"
echo "============================================================"