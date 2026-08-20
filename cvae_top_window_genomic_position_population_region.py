#!/usr/bin/env python3

import os
import pickle
import argparse

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Argument parsing
# ============================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Map top-performing population, region and island VAE windows "
            "back to genomic positions."
        )
    )

    parser.add_argument(
        "--base_dir",
        type=str,
        default="/home/zzhang/scratch/hawaii_300",
        help="Base directory containing scaffold folders.",
    )
    parser.add_argument(
        "--summary_csv",
        type=str,
        required=True,
        help=(
            "Merged geography-classification CSV containing scaffold, "
            "block_id and task metric columns."
        ),
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help=(
            "Output directory. Default: "
            "base_dir/top_geography_window_locations"
        ),
    )
    parser.add_argument(
        "--top_n",
        type=int,
        default=10,
        help="Number of top windows selected independently for each task.",
    )
    parser.add_argument(
        "--population_metric",
        type=str,
        default="population_cv_auc_mean",
        help="Metric used to rank population windows.",
    )
    parser.add_argument(
        "--region_metric",
        type=str,
        default="region_cv_auc_mean",
        help="Metric used to rank region windows.",
    )
    parser.add_argument(
        "--island_metric",
        type=str,
        default="island_cv_auc_mean",
        help="Metric used to rank island windows.",
    )
    parser.add_argument(
        "--window_type",
        choices=["extended", "core"],
        default="extended",
        help=(
            "Window coordinates used for plotting. The VAE used extended "
            "windows by default, so the default is extended."
        ),
    )
    parser.add_argument(
        "--y_min",
        type=float,
        default=0.0,
        help="Lower y-axis limit for task plots.",
    )
    parser.add_argument(
        "--y_max",
        type=float,
        default=1.0,
        help="Upper y-axis limit for task plots.",
    )

    return parser.parse_args()


# ============================================================
# Path helpers and LD-block loading
# ============================================================


def get_scaffold_dir(base_dir, scaffold):
    return os.path.join(base_dir, f"scaffold_{scaffold}")


def get_ld_pkl_path(base_dir, scaffold):
    return os.path.join(
        get_scaffold_dir(base_dir, scaffold),
        f"scaffold_{scaffold}_merged_ld_blocks.pkl",
    )


def load_ld_blocks(pkl_path):
    if not os.path.isfile(pkl_path):
        raise FileNotFoundError(f"LD-block file not found: {pkl_path}")

    with open(pkl_path, "rb") as handle:
        obj = pickle.load(handle)

    if isinstance(obj, dict) and "merged_blocks" in obj:
        blocks = obj["merged_blocks"]
    elif isinstance(obj, pd.DataFrame):
        blocks = obj
    elif isinstance(obj, list):
        blocks = obj
    else:
        keys = list(obj.keys()) if isinstance(obj, dict) else "N/A"
        raise ValueError(
            f"Cannot find merged blocks in {pkl_path}. "
            f"Object type: {type(obj)}; keys: {keys}"
        )

    if isinstance(blocks, pd.DataFrame):
        blocks = blocks.to_dict("records")

    if not isinstance(blocks, list):
        raise TypeError(
            f"Merged blocks in {pkl_path} could not be converted to a list."
        )

    return blocks


# ============================================================
# Window information extraction
# ============================================================


def infer_window(block, prefix):
    if prefix not in {"core", "ext"}:
        raise ValueError(f"Unsupported window prefix: {prefix}")

    required = [
        f"{prefix}_start_idx_full",
        f"{prefix}_end_idx_full",
        f"{prefix}_start_pos",
        f"{prefix}_end_pos",
        f"{prefix}_n_snps",
    ]

    missing = [name for name in required if name not in block]
    if missing:
        raise KeyError(
            f"Missing {prefix} window columns: {missing}. "
            f"Available keys: {list(block.keys())}"
        )

    start_index = int(block[f"{prefix}_start_idx_full"])
    end_index = int(block[f"{prefix}_end_idx_full"])
    start_bp = int(block[f"{prefix}_start_pos"])
    end_bp = int(block[f"{prefix}_end_pos"])
    n_snps = int(block[f"{prefix}_n_snps"])

    if end_bp < start_bp:
        start_bp, end_bp = end_bp, start_bp

    expected_n_snps = end_index - start_index + 1
    if expected_n_snps != n_snps:
        print(
            f"[Warning] {prefix} n_snps mismatch: "
            f"index-based={expected_n_snps}, recorded={n_snps}, "
            f"start_index={start_index}, end_index={end_index}"
        )

    midpoint_bp = 0.5 * (start_bp + end_bp)

    return {
        f"{prefix}_start_idx": start_index,
        f"{prefix}_end_idx": end_index,
        f"{prefix}_n_snps": n_snps,
        f"{prefix}_start_bp": start_bp,
        f"{prefix}_end_bp": end_bp,
        f"{prefix}_mid_bp": midpoint_bp,
        f"{prefix}_start_mb": start_bp / 1e6,
        f"{prefix}_end_mb": end_bp / 1e6,
        f"{prefix}_mid_mb": midpoint_bp / 1e6,
        f"{prefix}_length_bp": end_bp - start_bp + 1,
    }


def map_windows_to_positions(summary_df, base_dir):
    mapped_rows = []
    scaffold_cache = {}

    for row_index, row in summary_df.iterrows():
        scaffold = int(row["scaffold"])
        block_id = int(row["block_id"])

        if scaffold not in scaffold_cache:
            pkl_path = get_ld_pkl_path(base_dir, scaffold)
            blocks = load_ld_blocks(pkl_path)
            scaffold_cache[scaffold] = {
                "blocks": blocks,
                "pkl_path": pkl_path,
            }

            print(f"Loading scaffold {scaffold}")
            print(f"  LD pkl: {pkl_path}")
            print(f"  Number of merged LD windows: {len(blocks)}")
            print("-" * 80)

        blocks = scaffold_cache[scaffold]["blocks"]

        if block_id < 0 or block_id >= len(blocks):
            raise IndexError(
                f"Summary row {row_index}: scaffold {scaffold}, "
                f"block_id {block_id} is outside 0-{len(blocks) - 1}."
            )

        block = blocks[block_id]
        mapped = row.to_dict()
        mapped.update(infer_window(block, "core"))
        mapped.update(infer_window(block, "ext"))
        mapped["ld_pkl_path"] = scaffold_cache[scaffold]["pkl_path"]
        mapped_rows.append(mapped)

    return pd.DataFrame(mapped_rows)


# ============================================================
# Task helpers
# ============================================================


def metric_axis_label(metric_column):
    lowered = metric_column.lower()
    if "auc" in lowered:
        return "Macro one-vs-rest AUC"
    if "balanced_acc" in lowered:
        return "Balanced accuracy"
    if "macro_f1" in lowered:
        return "Macro F1"
    if "acc" in lowered:
        return "Accuracy"
    return metric_column


def select_top_windows(all_locations, task_name, metric_column, top_n):
    usable = all_locations[
        np.isfinite(pd.to_numeric(all_locations[metric_column], errors="coerce"))
    ].copy()
    usable[metric_column] = pd.to_numeric(usable[metric_column])

    if usable.empty:
        raise ValueError(f"No finite values found in metric: {metric_column}")

    selected = (
        usable.sort_values(metric_column, ascending=False)
        .head(top_n)
        .copy()
        .reset_index(drop=True)
    )
    selected.insert(0, "task_rank", np.arange(1, len(selected) + 1))
    selected.insert(0, "task", task_name)
    selected["ranking_metric"] = metric_column
    selected["ranking_value"] = selected[metric_column]
    return selected


# ============================================================
# Plot label placement
# ============================================================


def add_spaced_labels(
    axis,
    labelled_df,
    x_column,
    y_column,
    label_column,
    base_dy=0.015,
    step_dy=0.025,
    min_dx=3.0,
    fontsize=8,
    max_label_level=6,
):
    if labelled_df.empty:
        return

    ordered = labelled_df.sort_values(x_column).copy()
    previous_x = -np.inf
    level = 0
    y_bottom, y_top = axis.get_ylim()
    y_range = y_top - y_bottom

    for _, row in ordered.iterrows():
        x_value = float(row[x_column])
        y_value = float(row[y_column])
        label = str(row[label_column])

        if x_value - previous_x < min_dx:
            level += 1
        else:
            level = 0

        level = min(level, max_label_level)
        direction = -1 if level % 2 == 0 else 1
        x_text = x_value + direction * min_dx * 0.25
        y_text = y_value + base_dy + level * step_dy
        y_text = min(y_text, y_top - 0.02 * y_range)
        horizontal_alignment = "right" if direction == -1 else "left"

        axis.annotate(
            label,
            xy=(x_value, y_value),
            xytext=(x_text, y_text),
            textcoords="data",
            fontsize=fontsize,
            ha=horizontal_alignment,
            va="bottom",
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.6,
                "color": "black",
                "alpha": 0.65,
            },
        )

        previous_x = x_value


# ============================================================
# Plotting
# ============================================================


def plot_top_scaffolds(
    all_locations,
    top_locations,
    task_name,
    metric_column,
    output_path,
    window_type,
    y_min,
    y_max,
):
    prefix = "ext" if window_type == "extended" else "core"
    x_column = f"{prefix}_mid_mb"
    top_scaffolds = sorted(top_locations["scaffold"].astype(int).unique())

    if not top_scaffolds:
        print(f"[Skip] No top windows available for {task_name}")
        return

    figure, axes = plt.subplots(
        len(top_scaffolds),
        1,
        figsize=(10, 3.0 * len(top_scaffolds)),
        sharex=False,
        sharey=True,
        squeeze=False,
    )
    axes = axes.ravel()

    for axis, scaffold in zip(axes, top_scaffolds):
        scaffold_all = all_locations[
            all_locations["scaffold"].astype(int) == scaffold
        ].copy()
        scaffold_top = top_locations[
            top_locations["scaffold"].astype(int) == scaffold
        ].copy()

        axis.scatter(
            scaffold_all[x_column],
            scaffold_all[metric_column],
            s=18,
            color="lightgrey",
            alpha=0.65,
            edgecolors="none",
            label="All windows",
        )
        axis.scatter(
            scaffold_top[x_column],
            scaffold_top[metric_column],
            s=55,
            color="red",
            alpha=0.95,
            edgecolors="black",
            linewidths=0.3,
            label="Top windows",
        )

        scaffold_top["label_text"] = scaffold_top.apply(
            lambda row: (
                f"s{int(row['scaffold'])}_b{int(row['block_id'])}"
            ),
            axis=1,
        )
        add_spaced_labels(
            axis=axis,
            labelled_df=scaffold_top,
            x_column=x_column,
            y_column=metric_column,
            label_column="label_text",
            base_dy=0.012,
            step_dy=0.035,
            min_dx=5.0,
            fontsize=8,
            max_label_level=8,
        )

        axis.set_ylim(y_min, y_max)

        axis.set_title(f"Scaffold {scaffold}", loc="left", fontsize=12)
        axis.set_xlabel("Position (Mb)")
        axis.set_ylabel("AUC")
        axis.grid(True, alpha=0.25)

        x_min = scaffold_all[x_column].min()
        x_max = scaffold_all[x_column].max()
        x_padding = max((x_max - x_min) * 0.03, 0.5)
        axis.set_xlim(x_min - x_padding, x_max + x_padding)

    figure.suptitle(
        f"{task_name.capitalize()}: top-window AUC plot",
        fontsize=16,
        y=0.995,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0, 0.95, 0.97])
    figure.savefig(output_path, dpi=300)
    plt.close(figure)

    print(f"Saved top-scaffold plot: {output_path}")


def plot_manhattan_style(
    all_locations,
    top_locations,
    task_name,
    metric_column,
    output_path,
    window_type,
    y_min,
    y_max,
):
    prefix = "ext" if window_type == "extended" else "core"
    midpoint_column = f"{prefix}_mid_mb"
    end_column = f"{prefix}_end_mb"

    all_plot = all_locations.copy()
    top_plot = top_locations.copy()
    all_plot["scaffold"] = all_plot["scaffold"].astype(int)
    top_plot["scaffold"] = top_plot["scaffold"].astype(int)

    scaffold_lengths = (
        all_plot.groupby("scaffold")[end_column].max().sort_index().to_dict()
    )

    offsets = {}
    current_offset = 0.0
    for scaffold in sorted(scaffold_lengths):
        offsets[scaffold] = current_offset
        current_offset += scaffold_lengths[scaffold]

    all_plot["cum_pos_mb"] = all_plot.apply(
        lambda row: row[midpoint_column] + offsets[int(row["scaffold"])],
        axis=1,
    )
    top_plot["cum_pos_mb"] = top_plot.apply(
        lambda row: row[midpoint_column] + offsets[int(row["scaffold"])],
        axis=1,
    )

    figure, axis = plt.subplots(figsize=(16, 5))

    ordered_scaffolds = sorted(scaffold_lengths)
    tab10 = plt.get_cmap("tab10")
    scaffold_colours = {
        scaffold: tab10(colour_index % 10)
        for colour_index, scaffold in enumerate(ordered_scaffolds)
    }

    for scaffold in ordered_scaffolds:
        subset = all_plot[all_plot["scaffold"] == scaffold]
        axis.scatter(
            subset["cum_pos_mb"],
            subset[metric_column],
            s=16,
            color=scaffold_colours[scaffold],
            alpha=0.55,
            edgecolors="none",
        )

    axis.scatter(
        top_plot["cum_pos_mb"],
        top_plot[metric_column],
        s=55,
        color="red",
        alpha=0.95,
        label="Top windows",
    )

    top_plot["label_text"] = top_plot.apply(
        lambda row: f"s{int(row['scaffold'])}_b{int(row['block_id'])}",
        axis=1,
    )
    add_spaced_labels(
        axis=axis,
        labelled_df=top_plot,
        x_column="cum_pos_mb",
        y_column=metric_column,
        label_column="label_text",
        base_dy=0.012,
        step_dy=0.025,
        min_dx=12.0,
        fontsize=8,
        max_label_level=8,
    )

    tick_positions = []
    tick_labels = []
    for scaffold in sorted(scaffold_lengths):
        start = offsets[scaffold]
        end = offsets[scaffold] + scaffold_lengths[scaffold]
        tick_positions.append(0.5 * (start + end))
        tick_labels.append(str(scaffold))

    axis.set_xticks(tick_positions)
    axis.set_xticklabels(tick_labels)
    axis.set_xlabel("Scaffold")
    axis.set_ylabel("AUC")
    axis.set_title(f"{task_name.capitalize()}: Window localization")
    axis.grid(True, alpha=0.25)

    plt.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)

    print(f"Saved Manhattan-style plot: {output_path}")


# ============================================================
# Main
# ============================================================


def main():
    args = parse_args()

    if args.top_n < 1:
        raise ValueError("--top_n must be at least 1.")
    if args.y_max <= args.y_min:
        raise ValueError("--y_max must be greater than --y_min.")

    output_directory = (
        args.out_dir
        if args.out_dir is not None
        else os.path.join(args.base_dir, "top_geography_window_locations")
    )
    os.makedirs(output_directory, exist_ok=True)

    task_metrics = {
        "population": args.population_metric,
        "region": args.region_metric,
        "island": args.island_metric,
    }

    print("=" * 80)
    print("Loading merged geography-classification summary")
    print(f"Summary CSV: {args.summary_csv}")
    print(f"Base directory: {args.base_dir}")
    print(f"Output directory: {output_directory}")
    print(f"Top windows per task: {args.top_n}")
    print(f"Plotting window type: {args.window_type}")
    for task_name, metric_column in task_metrics.items():
        print(f"{task_name} metric: {metric_column}")
    print("=" * 80)

    summary = pd.read_csv(args.summary_csv)
    required_columns = ["scaffold", "block_id", *task_metrics.values()]
    missing_columns = [
        column for column in required_columns if column not in summary.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Summary CSV is missing required columns: {missing_columns}"
        )

    if summary[["scaffold", "block_id"]].isna().any().any():
        raise ValueError("Summary CSV contains missing scaffold or block_id values.")

    duplicate_keys = summary[
        summary.duplicated(["scaffold", "block_id"], keep=False)
    ]
    if not duplicate_keys.empty:
        raise ValueError(
            "Summary CSV contains duplicated scaffold/block_id rows:\n"
            f"{duplicate_keys[['scaffold', 'block_id']].head(20)}"
        )

    summary["scaffold"] = summary["scaffold"].astype(int)
    summary["block_id"] = summary["block_id"].astype(int)

    print(f"Summary shape: {summary.shape}")
    print(f"Scaffolds: {sorted(summary['scaffold'].unique().tolist())}")
    print("=" * 80)

    all_locations = map_windows_to_positions(summary, args.base_dir)
    all_locations_path = os.path.join(
        output_directory,
        "all_geography_window_locations.csv",
    )
    all_locations.to_csv(all_locations_path, index=False)
    print(f"Saved all mapped windows: {all_locations_path}")

    combined_top_tables = []

    for task_name, metric_column in task_metrics.items():
        print("\n" + "=" * 80)
        print(
            f"Selecting top {args.top_n} {task_name} windows by {metric_column}"
        )
        print("=" * 80)

        top_locations = select_top_windows(
            all_locations,
            task_name,
            metric_column,
            args.top_n,
        )
        combined_top_tables.append(top_locations)

        top_csv = os.path.join(
            output_directory,
            f"top{args.top_n}_{task_name}_window_locations.csv",
        )
        top_locations.to_csv(top_csv, index=False)
        print(f"Saved top-window table: {top_csv}")

        display_columns = [
            "task_rank",
            "scaffold",
            "block_id",
            metric_column,
            "ext_n_snps",
            "core_start_mb",
            "core_end_mb",
            "ext_start_mb",
            "ext_end_mb",
        ]
        print(top_locations[display_columns].to_string(index=False))

        plot_top_scaffolds(
            all_locations=all_locations,
            top_locations=top_locations,
            task_name=task_name,
            metric_column=metric_column,
            output_path=os.path.join(
                output_directory,
                f"top{args.top_n}_{task_name}_window_top_scaffolds.png",
            ),
            window_type=args.window_type,
            y_min=args.y_min,
            y_max=args.y_max,
        )

        plot_manhattan_style(
            all_locations=all_locations,
            top_locations=top_locations,
            task_name=task_name,
            metric_column=metric_column,
            output_path=os.path.join(
                output_directory,
                f"top{args.top_n}_{task_name}_manhattan_style.png",
            ),
            window_type=args.window_type,
            y_min=args.y_min,
            y_max=args.y_max,
        )

    combined_top = pd.concat(combined_top_tables, ignore_index=True)
    combined_top_path = os.path.join(
        output_directory,
        (
            f"top{args.top_n}_population_region_island_"
            "window_locations.csv"
        ),
    )
    combined_top.to_csv(combined_top_path, index=False)

    print("\n" + "=" * 80)
    print(f"Saved combined top-window table: {combined_top_path}")
    print("Done. All outputs saved to:")
    print(output_directory)
    print("=" * 80)


if __name__ == "__main__":
    main()