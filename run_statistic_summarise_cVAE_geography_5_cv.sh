#!/bin/bash
#SBATCH --job-name=sum_geo_cvae_b100
#SBATCH --output=sum_geo_cvae_b100_%j.out
#SBATCH --error=sum_geo_cvae_b100_%j.err
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4

set -euo pipefail

BASE_DIR="/mnt/shared/scratch/zzhang/hawaii_300"

PYTHON_SCRIPT="${BASE_DIR}/statistic_summarise_cVAE_geography_5_cv.py"

OUTPUT_DIR="${BASE_DIR}/summary_scaffold1_14_geography_cvae_beta100_allblocks_5fold_cv"

echo "============================================================"
echo "Job started at: $(date)"
echo "Running on: $(hostname)"
echo "Task: Summarise cVAE population, region and island results"
echo "Python script: ${PYTHON_SCRIPT}"
echo "Output directory: ${OUTPUT_DIR}"
echo "============================================================"

cd "${BASE_DIR}"

source /mnt/apps/users/zzhang/conda/etc/profile.d/conda.sh
conda activate vae

python "${PYTHON_SCRIPT}" \
    --base_dir "${BASE_DIR}" \
    --scaffolds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 \
    --beta_label 100 \
    --warmup 50 \
    --input_subdir "geography_cvae_logistic_5fold_cv_results" \
    --input_csv_name "window_level_population_region_island_cvae_logistic_metrics.csv" \
    --output_dir "${OUTPUT_DIR}" \
    --top_n 10

echo "============================================================"
echo "cVAE geography summary finished"
echo "Output directory: ${OUTPUT_DIR}"
echo "Finished at: $(date)"
echo "============================================================"