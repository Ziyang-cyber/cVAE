# conditioned cVAE for Cricket Genotypes

This repository trains an island-conditioned MLP-cVAE and evaluates its latent representations for phenotype and geographic classification.

## Environment setup

```bash
conda env create -f environment.yml
conda activate vae
```

## Required execution order

### 1. Train the cVAE

Train all LD windows across scaffolds 1–14:

```bash
sbatch run_training_cVAE_MLP_island_b100.sh
```

Wait until all scaffold array jobs have completed before continuing.

### 2. Run downstream 5-fold CV classification

The following two analyses are independent and can run simultaneously:

```bash
sbatch run_testing_cVAE_MLP_Shape_Venation_5_cv.sh
```

```bash
sbatch run_testing_cVAE_MLP_Population_Region_LR_5_cv.sh
```

These scripts train Logistic Regression classifiers using the saved cVAE posterior means (`mu`). The cVAE is not retrained during cross-validation.

### 3. Summarise results across scaffolds

After the corresponding classification jobs finish:

```bash
sbatch run_statistic_summarise_cVAE_Shape_Venation_5_cv.sh
```

```bash
sbatch run_statistic_summarise_cVAE_geography_5_cv.sh
```

These scripts merge window-level results from scaffolds 1–14 and rank windows by mean 5-fold CV AUC.

### 4. Map top windows to genomic positions

Run these only after the statistic summary files have been generated:

```bash
sbatch run_cvae_top_window_genomic_position_shape_venation.sh
```

```bash
sbatch run_cvae_top_window_genomic_position_population_region_island.sh
```

The final outputs include task-specific Top 10 window CSV files and genomic-position plots.

