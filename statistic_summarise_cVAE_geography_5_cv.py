#!/usr/bin/env python3

import os
import math
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from adjustText import adjust_text
except ImportError:
    adjust_text = None


TASKS = ["population", "region", "island"]

CV_METRICS = {
    "cv_auc_mean": "5-fold CV macro one-vs-rest AUC mean",
    "cv_balanced_acc_mean": "5-fold CV balanced accuracy mean",
    "cv_macro_f1_mean": "5-fold CV Macro F1 mean",
}


# ============================================================
# Argument parsing
# ============================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Merge and summarise population, region and island Logistic "
            "Regression results across scaffolds."
        )
    )

    parser.add_argument(
        "--base_dir",
        type=str,
        default="/home/zzhang/scratch/hawaii_300",
        help="Base directory containing scaffold folders.",
    )
    parser.add_argument(
        "--scaffolds",
        type=int,
        nargs="+",
        default=list(range(1, 15)),
        help="Scaffold numbers to include. Default: 1-14.",
    )
    parser.add_argument(
        "--beta_label",
        type=str,
        default="100",
        help="Beta label used in the old VAE output directory.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
        help="Warmup value used in the old VAE output directory.",
    )
    parser.add_argument(
        "--input_csv_name",
        type=str,
        default=(
            "window_level_population_region_island_cvae_logistic_metrics.csv"
        ),
        help="Geography Logistic Regression metric CSV filename.",
    )
    parser.add_argument(
        "--input_subdir",
        type=str,
        default="geography_logistic_5fold_cv_results",
        help="Subdirectory under each old VAE root containing the input CSV.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for the merged summary, text and plots.",
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=20,
        help="Number of top and bottom windows reported per task/metric.",
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
        help="Continue if a requested scaffold input CSV is missing.",
    )

    return parser.parse_args()


def resolve_root_dir(base_dir, scaffold, beta_label, warmup):
    return os.path.join(
        base_dir,
        f"scaffold_{scaffold}",
        (
            f"outputs_mlpvae_scaffold{scaffold}_beta{beta_label}_"
            f"warmup{warmup}_allblocks_test"
        ),
    )


# ============================================================
# Validation and loading
# ============================================================


def required_columns():
    columns = [
        "block_id",
        "block_name",
        "n_snps",
        "input_dim",
        "window_type",
        "best_epoch",
        "best_val_loss",
        "vae_test_loss",
        "vae_test_recon",
        "vae_test_kl",
    ]

    metric_suffixes = [
        "train_acc",
        "train_balanced_acc",
        "train_macro_f1",
        "train_auc",
        "val_acc",
        "val_balanced_acc",
        "val_macro_f1",
        "val_auc",
        "test_acc",
        "test_balanced_acc",
        "test_macro_f1",
        "test_auc",
        "cv_acc_mean",
        "cv_acc_std",
        "cv_balanced_acc_mean",
        "cv_balanced_acc_std",
        "cv_macro_f1_mean",
        "cv_macro_f1_std",
        "cv_auc_mean",
        "cv_auc_std",
    ]

    for task_name in TASKS:
        columns.extend(
            f"{task_name}_{suffix}" for suffix in metric_suffixes
        )

    return columns


def load_scaffold_results(args):
    merged_frames = []
    missing_inputs = []

    print("=" * 80)
    print("Loading population, region and island classification metrics")
    print("=" * 80)

    for scaffold in args.scaffolds:
        root_dir = resolve_root_dir(
            args.base_dir,
            scaffold,
            args.beta_label,
            args.warmup,
        )
        input_csv = os.path.join(
            root_dir,
            args.input_subdir,
            args.input_csv_name,
        )

        print(f"Scaffold {scaffold}")
        print(f"  Old VAE root: {root_dir}")
        print(f"  Input CSV:    {input_csv}")

        if not os.path.isfile(input_csv):
            missing_inputs.append(input_csv)
            print("  [Missing]")
            print("-" * 80)
            continue

        frame = pd.read_csv(input_csv)
        missing_columns = [
            column for column in required_columns() if column not in frame.columns
        ]
        if missing_columns:
            raise ValueError(
                f"Scaffold {scaffold} input is missing columns: "
                f"{missing_columns}"
            )

        if "scaffold" in frame.columns:
            existing = pd.to_numeric(frame["scaffold"], errors="coerce")
            if existing.isna().any() or not (existing.astype(int) == scaffold).all():
                raise ValueError(
                    f"Existing scaffold column does not match scaffold {scaffold}: "
                    f"{input_csv}"
                )

        frame["scaffold"] = scaffold
        frame["source_csv"] = input_csv

        duplicate_blocks = frame[
            frame["block_id"].duplicated(keep=False)
        ]
        if not duplicate_blocks.empty:
            raise ValueError(
                f"Duplicated block_id values in scaffold {scaffold}:\n"
                f"{duplicate_blocks[['block_id', 'block_name']].head(20)}"
            )

        merged_frames.append(frame)
        print(f"  Loaded shape: {frame.shape}")
        print("-" * 80)

    if missing_inputs and not args.allow_missing:
        formatted = "\n".join(missing_inputs)
        raise FileNotFoundError(
            "Some requested scaffold inputs are missing. Use --allow_missing "
            f"only if omission is intentional:\n{formatted}"
        )

    if not merged_frames:
        raise RuntimeError("No scaffold geography-classification CSV was loaded.")

    summary = pd.concat(merged_frames, ignore_index=True)
    summary["scaffold"] = summary["scaffold"].astype(int)
    summary["block_id"] = summary["block_id"].astype(int)
    summary = summary.sort_values(["scaffold", "block_id"]).reset_index(drop=True)

    duplicate_keys = summary[
        summary.duplicated(["scaffold", "block_id"], keep=False)
    ]
    if not duplicate_keys.empty:
        raise ValueError(
            "Duplicated scaffold/block_id combinations after merging:\n"
            f"{duplicate_keys[['scaffold', 'block_id']].head(20)}"
        )

    return summary, missing_inputs


def coerce_numeric_metrics(summary):
    numeric_columns = [
        "block_id",
        "n_snps",
        "input_dim",
        "best_epoch",
        "best_val_loss",
        "vae_test_loss",
        "vae_test_recon",
        "vae_test_kl",
    ]

    for task_name in TASKS:
        numeric_columns.extend(
            [
                f"{task_name}_train_acc",
                f"{task_name}_train_balanced_acc",
                f"{task_name}_train_macro_f1",
                f"{task_name}_train_auc",
                f"{task_name}_val_acc",
                f"{task_name}_val_balanced_acc",
                f"{task_name}_val_macro_f1",
                f"{task_name}_val_auc",
                f"{task_name}_test_acc",
                f"{task_name}_test_balanced_acc",
                f"{task_name}_test_macro_f1",
                f"{task_name}_test_auc",
                f"{task_name}_cv_acc_mean",
                f"{task_name}_cv_acc_std",
                f"{task_name}_cv_balanced_acc_mean",
                f"{task_name}_cv_balanced_acc_std",
                f"{task_name}_cv_macro_f1_mean",
                f"{task_name}_cv_macro_f1_std",
                f"{task_name}_cv_auc_mean",
                f"{task_name}_cv_auc_std",
            ]
        )

    for column in numeric_columns:
        summary[column] = pd.to_numeric(summary[column], errors="coerce")

    if (summary["input_dim"] <= 0).any():
        raise ValueError("input_dim must be positive for every window.")

    summary["vae_test_recon_per_feature"] = (
        summary["vae_test_recon"] / summary["input_dim"]
    )

    return summary


# ============================================================
# Text-summary helpers
# ============================================================


def task_metric_column(task_name, suffix):
    return f"{task_name}_{suffix}"


def format_mean_std(series):
    return f"{series.mean():.4f} +/- {series.std():.4f}"


def ranking_columns(task_name):
    return [
        "scaffold",
        "block_id",
        "n_snps",
        task_metric_column(task_name, "cv_balanced_acc_mean"),
        task_metric_column(task_name, "cv_auc_mean"),
        task_metric_column(task_name, "cv_macro_f1_mean"),
        "vae_test_recon_per_feature",
        "vae_test_kl",
    ]


def write_task_statistics(handle, data, task_name, indent=""):
    handle.write(f"{indent}{task_name.capitalize()}\n")
    for suffix, label in [
        ("cv_balanced_acc_mean", "CV balanced accuracy"),
        ("cv_auc_mean", "CV macro OvR AUC"),
        ("cv_macro_f1_mean", "CV Macro F1"),
    ]:
        column = task_metric_column(task_name, suffix)
        handle.write(
            f"{indent}  {label:<26} "
            f"{format_mean_std(data[column])}\n"
        )


def write_text_summary(summary, args, output_dir, missing_inputs):
    output_path = os.path.join(output_dir, "summary_statistics.txt")

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(
            "Population, region and island Logistic Regression summary\n"
        )
        handle.write("=" * 80 + "\n")
        handle.write(f"Requested scaffolds: {args.scaffolds}\n")
        handle.write(
            f"Loaded scaffolds: {sorted(summary['scaffold'].unique().tolist())}\n"
        )
        handle.write(f"Beta label: {args.beta_label}\n")
        handle.write(f"Warmup: {args.warmup}\n")
        handle.write(f"Total windows: {len(summary)}\n")
        handle.write(
            "Unique scaffold/window pairs: "
            f"{summary[['scaffold', 'block_id']].drop_duplicates().shape[0]}\n"
        )
        if missing_inputs:
            handle.write("Missing inputs intentionally allowed:\n")
            for path in missing_inputs:
                handle.write(f"  {path}\n")
        handle.write("\n")

        handle.write("Per-scaffold classification summary\n")
        handle.write("=" * 80 + "\n")
        for scaffold in sorted(summary["scaffold"].unique()):
            scaffold_data = summary[summary["scaffold"] == scaffold]
            handle.write(f"Scaffold {scaffold}\n")
            handle.write("-" * 80 + "\n")
            handle.write(f"Number of windows: {len(scaffold_data)}\n")
            for task_name in TASKS:
                write_task_statistics(handle, scaffold_data, task_name)
            handle.write("VAE/window statistics\n")
            handle.write(
                "  Reconstruction per feature  "
                f"{format_mean_std(scaffold_data['vae_test_recon_per_feature'])}\n"
            )
            handle.write(
                "  KL                         "
                f"{format_mean_std(scaffold_data['vae_test_kl'])}\n"
            )
            handle.write(
                "  Number of SNPs             "
                f"{scaffold_data['n_snps'].mean():.1f} +/- "
                f"{scaffold_data['n_snps'].std():.1f}\n\n"
            )

        handle.write("Overall classification summary\n")
        handle.write("=" * 80 + "\n")
        for task_name in TASKS:
            write_task_statistics(handle, summary, task_name)
        handle.write("\n")

        for task_name in TASKS:
            handle.write(f"{task_name.upper()} WINDOW RANKINGS\n")
            handle.write("=" * 80 + "\n")

            for suffix, label in [
                ("cv_auc_mean", "CV macro OvR AUC mean"),
                ("cv_balanced_acc_mean", "CV balanced accuracy mean"),
                ("cv_macro_f1_mean", "CV Macro F1 mean"),
            ]:
                metric_column = task_metric_column(task_name, suffix)
                columns = ranking_columns(task_name)

                handle.write(f"Top {args.top_n} windows by {label}\n")
                handle.write("-" * 80 + "\n")
                handle.write(
                    summary.sort_values(metric_column, ascending=False)[columns]
                    .head(args.top_n)
                    .to_string(index=False)
                )
                handle.write("\n\n")

                handle.write(f"Bottom {args.top_n} windows by {label}\n")
                handle.write("-" * 80 + "\n")
                handle.write(
                    summary.sort_values(metric_column, ascending=True)[columns]
                    .head(args.top_n)
                    .to_string(index=False)
                )
                handle.write("\n\n")

    print(f"Saved text summary: {output_path}")
    return output_path


# ============================================================
# Plotting helpers
# ============================================================


def make_scaffold_axes(scaffolds, share_y):
    number_columns = 4
    number_rows = math.ceil(len(scaffolds) / number_columns)
    figure, axes = plt.subplots(
        number_rows,
        number_columns,
        figsize=(4.5 * number_columns, 3.2 * number_rows),
        sharey=share_y,
        squeeze=False,
    )
    return figure, axes.ravel()


def plot_line_metric(summary, task_name, metric_suffix, output_dir):
    metric_column = task_metric_column(task_name, metric_suffix)
    ylabel = CV_METRICS[metric_suffix]
    scaffolds = sorted(summary["scaffold"].unique())
    figure, axes = make_scaffold_axes(scaffolds, share_y=True)

    for axis, scaffold in zip(axes, scaffolds):
        subset = (
            summary[summary["scaffold"] == scaffold]
            .sort_values("block_id")
            .copy()
        )
        axis.plot(
            subset["block_id"],
            subset[metric_column],
            marker="o",
            markersize=2.5,
            linewidth=1.0,
            alpha=0.85,
        )

        mean_value = subset[metric_column].mean()
        axis.axhline(
            mean_value,
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            label=f"Mean = {mean_value:.3f}",
        )
        axis.set_title(f"Scaffold {scaffold}")
        axis.set_xlabel("LD window / block ID")
        axis.set_ylabel(ylabel)
        axis.set_ylim(0.0, 1.02)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)

    for axis in axes[len(scaffolds):]:
        axis.axis("off")

    figure.suptitle(
        f"{task_name.capitalize()} classification: {ylabel}",
        fontsize=16,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path = os.path.join(
        output_dir,
        f"plot_{task_name}_{metric_suffix}.png",
    )
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {output_path}")


def label_extreme_points(axis, label_rows, x_column, y_column):
    text_objects = []
    for _, row in label_rows.iterrows():
        text_objects.append(
            axis.text(
                row[x_column],
                row[y_column],
                f"s{int(row['scaffold'])}_b{int(row['block_id'])}",
                fontsize=7,
                ha="center",
                va="center",
            )
        )

    if adjust_text is not None:
        adjust_text(
            text_objects,
            ax=axis,
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.5,
                "shrinkA": 5,
                "shrinkB": 5,
            },
        )


def plot_reconstruction_vs_metric(
    summary,
    task_name,
    metric_suffix,
    output_dir,
    top_n=10,
    bottom_n=10,
):
    metric_column = task_metric_column(task_name, metric_suffix)
    ylabel = CV_METRICS[metric_suffix]
    figure, axis = plt.subplots(figsize=(10, 6.5))

    for scaffold in sorted(summary["scaffold"].unique()):
        subset = summary[summary["scaffold"] == scaffold]
        axis.scatter(
            subset["vae_test_recon_per_feature"],
            subset[metric_column],
            alpha=0.75,
            s=35,
            label=f"Scaffold {scaffold}",
        )

    label_rows = pd.concat(
        [
            summary.sort_values(metric_column, ascending=False).head(top_n),
            summary.sort_values(metric_column, ascending=True).head(bottom_n),
        ]
    ).drop_duplicates(["scaffold", "block_id"])

    label_extreme_points(
        axis,
        label_rows,
        "vae_test_recon_per_feature",
        metric_column,
    )

    axis.set_xlabel("VAE test reconstruction loss per feature")
    axis.set_ylabel(ylabel)
    axis.set_title(
        f"Reconstruction loss per feature vs {task_name.capitalize()} {ylabel}"
    )
    axis.set_ylim(0.0, 1.02)
    axis.grid(True, alpha=0.3)
    axis.legend(ncol=2, fontsize=8)
    plt.tight_layout()

    output_path = os.path.join(
        output_dir,
        f"plot_recon_per_feature_vs_{task_name}_{metric_suffix}.png",
    )
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {output_path}")


def plot_number_of_snps(summary, output_dir):
    scaffolds = sorted(summary["scaffold"].unique())
    figure, axes = make_scaffold_axes(scaffolds, share_y=False)

    for axis, scaffold in zip(axes, scaffolds):
        subset = (
            summary[summary["scaffold"] == scaffold]
            .sort_values("block_id")
            .copy()
        )
        axis.plot(
            subset["block_id"],
            subset["n_snps"],
            marker="o",
            markersize=2.5,
            linewidth=1.0,
            alpha=0.85,
        )
        mean_value = subset["n_snps"].mean()
        axis.axhline(
            mean_value,
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            label=f"Mean = {mean_value:.1f}",
        )
        axis.set_title(f"Scaffold {scaffold}")
        axis.set_xlabel("LD window / block ID")
        axis.set_ylabel("Number of SNPs")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)

    for axis in axes[len(scaffolds):]:
        axis.axis("off")

    figure.suptitle(
        "Number of SNPs per LD-informed window across scaffolds",
        fontsize=16,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path = os.path.join(
        output_dir,
        "plot_number_of_snps_per_ld_window.png",
    )
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {output_path}")


# ============================================================
# Main
# ============================================================


def main():
    args = parse_args()

    if args.top_n < 1:
        raise ValueError("--top_n must be at least 1.")
    if len(set(args.scaffolds)) != len(args.scaffolds):
        raise ValueError("--scaffolds contains duplicate scaffold numbers.")

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else os.path.join(
            args.base_dir,
            (
                "summary_scaffold1_14_geography_"
                f"beta{args.beta_label}_allblocks_5fold_cv"
            ),
        )
    )
    os.makedirs(output_dir, exist_ok=True)

    summary, missing_inputs = load_scaffold_results(args)
    summary = coerce_numeric_metrics(summary)

    merged_csv = os.path.join(
        output_dir,
        "merged_scaffold1_14_population_region_island_5fold_cv_summary.csv",
    )
    summary.to_csv(merged_csv, index=False)

    print("=" * 80)
    print(f"Merged dataframe shape: {summary.shape}")
    print(
        f"Loaded scaffolds: {sorted(summary['scaffold'].unique().tolist())}"
    )
    print(f"Saved merged summary: {merged_csv}")
    print("=" * 80)

    write_text_summary(
        summary,
        args,
        output_dir,
        missing_inputs,
    )

    for task_name in TASKS:
        for metric_suffix in CV_METRICS:
            plot_line_metric(
                summary,
                task_name,
                metric_suffix,
                output_dir,
            )
            plot_reconstruction_vs_metric(
                summary,
                task_name,
                metric_suffix,
                output_dir,
            )

    plot_number_of_snps(summary, output_dir)

    print("=" * 80)
    print("Done. Run map_top_geography_windows.py next with:")
    print(f"  --summary_csv {merged_csv}")
    print(f"All outputs saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()