import os
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Argument parsing
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Map top-performing cVAE windows back to genomic positions."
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
        help="Merged summary CSV containing scaffold, block_id, metrics.",
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory. Default: base_dir/top_window_locations",
    )

    parser.add_argument(
        "--top_n",
        type=int,
        default=10,
        help="Number of top windows to select for each task.",
    )

    parser.add_argument(
        "--shape_metric",
        type=str,
        default="shape_cv_auc_mean",
        help="Metric column used to rank shape windows.",
    )

    parser.add_argument(
        "--venation_metric",
        type=str,
        default="venation_cv_auc_mean",
        help="Metric column used to rank venation windows.",
    )

    return parser.parse_args()


# ============================================================
# Path helpers
# ============================================================

def get_scaffold_dir(base_dir, scaffold):
    return os.path.join(base_dir, f"scaffold_{scaffold}")


def get_ld_pkl_path(base_dir, scaffold):
    return os.path.join(
        get_scaffold_dir(base_dir, scaffold),
        f"scaffold_{scaffold}_merged_ld_blocks.pkl",
    )


# ============================================================
# Loaders
# ============================================================

def load_ld_blocks(pkl_path):
    """
    Load merged LD blocks.

    Expected structure for your current pkl:
        obj is dict
        obj["merged_blocks"] is pandas DataFrame

    The function returns:
        list of dicts, where each dict is one merged LD window.
    """

    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, dict) and "merged_blocks" in obj:
        blocks = obj["merged_blocks"]

    elif isinstance(obj, pd.DataFrame):
        blocks = obj

    elif isinstance(obj, list):
        blocks = obj

    else:
        raise ValueError(
            f"Cannot find merged blocks in {pkl_path}. "
            f"Object type: {type(obj)}. "
            f"Keys: {list(obj.keys()) if isinstance(obj, dict) else 'N/A'}"
        )

    if isinstance(blocks, pd.DataFrame):
        blocks = blocks.to_dict("records")

    return blocks


# ============================================================
# Window information extraction
# ============================================================

def infer_core_window(block):
    """
    Extract core window SNP indices and genomic bp positions.

    *_idx_full:
        SNP index in the full .bim / genotype order.

    *_pos:
        Genomic physical position in bp.
    """

    required = [
        "core_start_idx_full",
        "core_end_idx_full",
        "core_start_pos",
        "core_end_pos",
        "core_n_snps",
    ]

    missing = [k for k in required if k not in block]
    if missing:
        raise KeyError(
            f"Missing core window columns: {missing}. "
            f"Available keys: {list(block.keys())}"
        )

    start_idx = int(block["core_start_idx_full"])
    end_idx = int(block["core_end_idx_full"])

    start_bp = int(block["core_start_pos"])
    end_bp = int(block["core_end_pos"])

    n_snps = int(block["core_n_snps"])

    if end_bp < start_bp:
        start_bp, end_bp = end_bp, start_bp

    mid_bp = 0.5 * (start_bp + end_bp)
    length_bp = end_bp - start_bp + 1

    # Optional consistency check
    expected_n_snps = end_idx - start_idx + 1
    if expected_n_snps != n_snps:
        print(
            "[Warning] Core n_snps mismatch: "
            f"idx-based={expected_n_snps}, recorded={n_snps}, "
            f"start_idx={start_idx}, end_idx={end_idx}"
        )

    return {
        "core_start_idx": start_idx,
        "core_end_idx": end_idx,
        "core_n_snps": n_snps,
        "core_start_bp": start_bp,
        "core_end_bp": end_bp,
        "core_mid_bp": mid_bp,
        "core_start_mb": start_bp / 1e6,
        "core_end_mb": end_bp / 1e6,
        "core_mid_mb": mid_bp / 1e6,
        "core_length_bp": length_bp,
    }


def infer_extended_window(block):
    """
    Extract extended window SNP indices and genomic bp positions.

    This is the actual window used for cVAE input if your training used
    extended LD windows.
    """

    required = [
        "ext_start_idx_full",
        "ext_end_idx_full",
        "ext_start_pos",
        "ext_end_pos",
        "ext_n_snps",
    ]

    missing = [k for k in required if k not in block]
    if missing:
        raise KeyError(
            f"Missing extended window columns: {missing}. "
            f"Available keys: {list(block.keys())}"
        )

    start_idx = int(block["ext_start_idx_full"])
    end_idx = int(block["ext_end_idx_full"])

    start_bp = int(block["ext_start_pos"])
    end_bp = int(block["ext_end_pos"])

    n_snps = int(block["ext_n_snps"])

    if end_bp < start_bp:
        start_bp, end_bp = end_bp, start_bp

    mid_bp = 0.5 * (start_bp + end_bp)
    length_bp = end_bp - start_bp + 1

    # Optional consistency check
    expected_n_snps = end_idx - start_idx + 1
    if expected_n_snps != n_snps:
        print(
            "[Warning] Extended n_snps mismatch: "
            f"idx-based={expected_n_snps}, recorded={n_snps}, "
            f"start_idx={start_idx}, end_idx={end_idx}"
        )

    return {
        "ext_start_idx": start_idx,
        "ext_end_idx": end_idx,
        "ext_n_snps": n_snps,
        "ext_start_bp": start_bp,
        "ext_end_bp": end_bp,
        "ext_mid_bp": mid_bp,
        "ext_start_mb": start_bp / 1e6,
        "ext_end_mb": end_bp / 1e6,
        "ext_mid_mb": mid_bp / 1e6,
        "ext_length_bp": length_bp,
    }


# ============================================================
# Main mapping function
# ============================================================

def map_windows_to_positions(summary_df, base_dir):
    """
    Map each row in the summary CSV to genomic position.

    The summary CSV should contain at least:
        scaffold
        block_id

    block_id is assumed to correspond to row order in merged_blocks.
    """

    rows = []
    cache = {}

    for _, r in summary_df.iterrows():
        scaffold = int(r["scaffold"])
        block_id = int(r["block_id"])

        if scaffold not in cache:
            pkl_path = get_ld_pkl_path(base_dir, scaffold)

            print(f"Loading scaffold {scaffold}")
            print(f"  LD pkl: {pkl_path}")

            blocks = load_ld_blocks(pkl_path)

            cache[scaffold] = {
                "blocks": blocks,
                "pkl_path": pkl_path,
            }

            print(f"  Number of merged LD windows: {len(blocks)}")
            print("-" * 80)

        blocks = cache[scaffold]["blocks"]

        if block_id < 0 or block_id >= len(blocks):
            print(
                f"[Skip] scaffold {scaffold}, block {block_id}: "
                f"block_id out of range, n_blocks={len(blocks)}"
            )
            continue

        block = blocks[block_id]

        core_info = infer_core_window(block)
        ext_info = infer_extended_window(block)

        out = r.to_dict()
        out.update(core_info)
        out.update(ext_info)

        out.update({
            "ld_pkl_path": cache[scaffold]["pkl_path"],
        })

        rows.append(out)

    return pd.DataFrame(rows)


# ============================================================
# Plotting
# ============================================================

def add_spaced_labels(
    ax,
    df,
    x_col,
    y_col,
    label_col,
    base_dy=0.015,
    step_dy=0.025,
    min_dx=3.0,
    fontsize=8,
    max_label_level=6,
):
    """
    Add labels with simple staggering to reduce overlap.

    Labels are sorted by x position. If nearby labels are close in x,
    the label position is shifted left/right and upward in layers.

    Parameters
    ----------
    ax : matplotlib axis
        Axis to draw labels on.

    df : pandas.DataFrame
        DataFrame containing labelled points.

    x_col : str
        Column name for x-coordinate.

    y_col : str
        Column name for y-coordinate.

    label_col : str
        Column name for label text.

    base_dy : float
        Basic vertical offset above the point.

    step_dy : float
        Extra vertical offset per crowding level.

    min_dx : float
        If neighbouring labels are closer than this x-distance,
        labels are staggered.

    fontsize : int
        Label font size.

    max_label_level : int
        Maximum vertical staggering level.
    """

    if df.empty:
        return

    sub = df.sort_values(x_col).copy()

    prev_x = -1e18
    level = 0

    y_bottom, y_top = ax.get_ylim()
    y_range = y_top - y_bottom

    for i, (_, r) in enumerate(sub.iterrows()):
        x = float(r[x_col])
        y = float(r[y_col])
        label = str(r[label_col])

        if x - prev_x < min_dx:
            level += 1
        else:
            level = 0

        level = min(level, max_label_level)

        # Alternate left and right
        direction = -1 if level % 2 == 0 else 1

        x_shift = direction * min_dx * 0.25
        y_shift = base_dy + level * step_dy

        x_text = x + x_shift
        y_text = y + y_shift

        # Avoid going outside the top of the plot
        y_text = min(y_text, y_top - 0.03 * y_range)

        ha = "right" if direction == -1 else "left"

        ax.annotate(
            label,
            xy=(x, y),
            xytext=(x_text, y_text),
            textcoords="data",
            fontsize=fontsize,
            ha=ha,
            va="bottom",
            arrowprops=dict(
                arrowstyle="-",
                lw=0.6,
                color="black",
                alpha=0.65,
            ),
        )

        prev_x = x
        
        
def plot_top_scaffolds(
    all_loc_df,
    top_loc_df,
    task_name,
    metric_col,
    out_path,
    use_extended=True,
    label_top=True,
    y_min=None,
    y_max=None,
):
    """

    Each panel shows one scaffold that contains at least one top window.

    Grey points:
        all windows on that scaffold.

    Red points:
        top windows.

    x-axis:
        genomic position within scaffold, using extended or core midpoint.

    y-axis:
        window-level metric, e.g. AUC.
    """

    x_col = "ext_mid_mb" if use_extended else "core_mid_mb"

    # Only show scaffolds that contain top windows
    top_scaffolds = sorted(top_loc_df["scaffold"].unique())

    if len(top_scaffolds) == 0:
        print(f"[Skip] No top windows available for {task_name}")
        return

    n_panels = len(top_scaffolds)

    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=(10, 3.0 * n_panels),
        sharex=False,
        sharey=True,
    )

    if n_panels == 1:
        axes = [axes]

    for ax, scaffold in zip(axes, top_scaffolds):
        sub_all = all_loc_df[all_loc_df["scaffold"] == scaffold].copy()
        sub_top = top_loc_df[top_loc_df["scaffold"] == scaffold].copy()

        # Background: all windows
        ax.scatter(
            sub_all[x_col],
            sub_all[metric_col],
            s=18,
            color="lightgrey",
            alpha=0.65,
            edgecolors="none",
            label="All windows",
        )

        # Highlight: top windows
        ax.scatter(
            sub_top[x_col],
            sub_top[metric_col],
            s=55,
            color="red",
            alpha=0.95,
            edgecolors="black",
            linewidths=0.3,
            label="Top windows",
        )

        if label_top:
            sub_top = sub_top.copy()
            sub_top["label_text"] = sub_top.apply(
                lambda r: f"s{int(r['scaffold'])}_b{int(r['block_id'])}",
                axis=1,
            )

            add_spaced_labels(
                ax=ax,
                df=sub_top,
                x_col=x_col,
                y_col=metric_col,
                label_col="label_text",
                base_dy=0.012,
                step_dy=0.035,
                min_dx=5.0,
                fontsize=8,
                max_label_level=8,
            )

        ax.set_title(f"Scaffold {int(scaffold)}", loc="left", fontsize=12)
        ax.set_xlabel("Position (Mb)")
        ax.set_ylabel("AUC")

        ax.grid(True, alpha=0.25)

        if y_min is not None or y_max is not None:
            ax.set_ylim(y_min, y_max)

        # make x-axis slightly wider than data range
        x_min = sub_all[x_col].min()
        x_max = sub_all[x_col].max()
        x_pad = max((x_max - x_min) * 0.03, 0.5)
        ax.set_xlim(x_min - x_pad, x_max + x_pad)

    fig.suptitle(
        f"{task_name}: top-window AUC plot",
        fontsize=16,
        y=0.995,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        fontsize=9,
    )

    plt.tight_layout(rect=[0, 0, 0.95, 0.97])
    plt.savefig(out_path, dpi=300)
    plt.close()

    print("Saved top-scaffolds plot:")
    print(out_path)

def plot_manhattan_style(
    all_loc_df,
    top_loc_df,
    task_name,
    metric_col,
    out_path,
    use_extended=True,
):
    """
    Manhattan-style plot across scaffolds.

    Each scaffold is placed after the previous scaffold on a cumulative Mb x-axis.
    """

    mid_col = "ext_mid_mb" if use_extended else "core_mid_mb"
    end_col = "ext_end_mb" if use_extended else "core_end_mb"

    all_df = all_loc_df.copy()
    top_df = top_loc_df.copy()

    # Each scaffold length in Mb
    scaffold_lengths = (
        all_df
        .groupby("scaffold")[end_col]
        .max()
        .sort_index()
        .to_dict()
    )

    offsets = {}
    current_offset = 0.0

    for scaffold in sorted(scaffold_lengths.keys()):
        offsets[scaffold] = current_offset
        current_offset += scaffold_lengths[scaffold]

    # Cumulative position in Mb
    all_df["cum_pos_mb"] = all_df.apply(
        lambda r: r[mid_col] + offsets[int(r["scaffold"])],
        axis=1,
    )

    top_df["cum_pos_mb"] = top_df.apply(
        lambda r: r[mid_col] + offsets[int(r["scaffold"])],
        axis=1,
    )

    plt.figure(figsize=(16, 5))
    ax = plt.gca()

    for scaffold in sorted(all_df["scaffold"].unique()):
        sub = all_df[all_df["scaffold"] == scaffold]

        ax.scatter(
            sub["cum_pos_mb"],
            sub[metric_col],
            s=16,
            alpha=0.55,
            label=f"Scaffold {scaffold}" if scaffold <= 14 else None,
        )

    ax.scatter(
        top_df["cum_pos_mb"],
        top_df[metric_col],
        s=55,
        color="red",
        alpha=0.95,
        label="Top windows",
    )

    top_df["label_text"] = top_df.apply(
        lambda r: f"s{int(r['scaffold'])}_b{int(r['block_id'])}",
        axis=1,
    )

    add_spaced_labels(
        ax=ax,
        df=top_df,
        x_col="cum_pos_mb",
        y_col=metric_col,
        label_col="label_text",
        base_dy=0.012,
        step_dy=0.025,
        min_dx=12.0,
        fontsize=8,
        max_label_level=8,
    )

    tick_positions = []
    tick_labels = []

    for scaffold in sorted(scaffold_lengths.keys()):
        start = offsets[scaffold]
        end = offsets[scaffold] + scaffold_lengths[scaffold]
        tick_positions.append((start + end) / 2)
        tick_labels.append(str(scaffold))

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("Scaffold")
    ax.set_ylabel("AUC")
    ax.set_title(f"{task_name}: Window localization")
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print("Saved plot:")
    print(out_path)

# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    if args.out_dir is None:
        out_dir = os.path.join(args.base_dir, "top_window_locations_shape_venation_cvae_beta100_5fold_cv")
    else:
        out_dir = args.out_dir

    os.makedirs(out_dir, exist_ok=True)

    print("=" * 80)
    print("Loading summary CSV")
    print(args.summary_csv)
    print("=" * 80)

    summary = pd.read_csv(args.summary_csv)

    required_cols = [
        "scaffold",
        "block_id",
        args.shape_metric,
        args.venation_metric,
    ]

    missing = [c for c in required_cols if c not in summary.columns]
    if missing:
        raise ValueError(f"Missing required columns from summary CSV: {missing}")

    print("Summary shape:", summary.shape)
    print("Columns:")
    print(summary.columns.tolist())
    print("=" * 80)

    # ========================================================
    # Map all windows to positions
    # ========================================================

    all_loc_df = map_windows_to_positions(
        summary_df=summary,
        base_dir=args.base_dir,
    )

    all_loc_csv = os.path.join(out_dir, "all_window_locations.csv")
    all_loc_df.to_csv(all_loc_csv, index=False)

    print("Saved all window locations:")
    print(all_loc_csv)
    print("=" * 80)

    # ========================================================
    # Shape top windows
    # ========================================================

    shape_top = (
        all_loc_df
        .sort_values(args.shape_metric, ascending=False)
        .head(args.top_n)
        .copy()
    )

    shape_top["task"] = "shape"

    shape_top_csv = os.path.join(
        out_dir,
        f"top{args.top_n}_shape_window_locations.csv",
    )

    shape_top.to_csv(shape_top_csv, index=False)

    print(f"Saved top {args.top_n} shape window locations:")
    print(shape_top_csv)
    print(
        shape_top[
            [
                "scaffold",
                "block_id",
                args.shape_metric,
                "ext_n_snps",
                "core_start_mb",
                "core_end_mb",
                "ext_start_mb",
                "ext_end_mb",
            ]
        ]
    )
    print("=" * 80)

    # ========================================================
    # Venation top windows
    # ========================================================

    ven_top = (
        all_loc_df
        .sort_values(args.venation_metric, ascending=False)
        .head(args.top_n)
        .copy()
    )

    ven_top["task"] = "venation"

    ven_top_csv = os.path.join(
        out_dir,
        f"top{args.top_n}_venation_window_locations.csv",
    )

    ven_top.to_csv(ven_top_csv, index=False)

    print(f"Saved top {args.top_n} venation window locations:")
    print(ven_top_csv)
    print(
        ven_top[
            [
                "scaffold",
                "block_id",
                args.venation_metric,
                "ext_n_snps",
                "core_start_mb",
                "core_end_mb",
                "ext_start_mb",
                "ext_end_mb",
            ]
        ]
    )
    print("=" * 80)

    # ========================================================
    # Combined top windows
    # ========================================================

    combined_top = pd.concat([shape_top, ven_top], axis=0, ignore_index=True)

    combined_top_csv = os.path.join(
        out_dir,
        f"top{args.top_n}_shape_venation_window_locations.csv",
    )

    combined_top.to_csv(combined_top_csv, index=False)

    print("Saved combined top window locations:")
    print(combined_top_csv)
    print("=" * 80)


    # ========================================================
    # Plots for top-window scaffolds
    # ========================================================

    plot_top_scaffolds(
        all_loc_df=all_loc_df,
        top_loc_df=shape_top,
        task_name="Shape",
        metric_col=args.shape_metric,
        out_path=os.path.join(
            out_dir,
            f"top{args.top_n}_shape_window_top_scaffolds.png"
        ),
        use_extended=True,
        label_top=True,
        y_min=0.0,
        y_max=1.0,
    )

    plot_top_scaffolds(
        all_loc_df=all_loc_df,
        top_loc_df=ven_top,
        task_name="Venation",
        metric_col=args.venation_metric,
        out_path=os.path.join(
            out_dir,
            f"top{args.top_n}_venation_window_top_scaffolds.png"
        ),
        use_extended=True,
        label_top=True,
        y_min=0.0,
        y_max=1.0,
    )
    
    plot_manhattan_style(
        all_loc_df=all_loc_df,
        top_loc_df=shape_top,
        task_name="Shape",
        metric_col=args.shape_metric,
        out_path=os.path.join(out_dir, f"top{args.top_n}_shape_manhattan_style.png"),
        use_extended=True,
    )

    plot_manhattan_style(
        all_loc_df=all_loc_df,
        top_loc_df=ven_top,
        task_name="Venation",
        metric_col=args.venation_metric,
        out_path=os.path.join(out_dir, f"top{args.top_n}_venation_manhattan_style.png"),
        use_extended=True,
    )

    print("=" * 80)
    print("Done.")
    print("All outputs saved to:")
    print(out_dir)
    print("=" * 80)


if __name__ == "__main__":
    main()