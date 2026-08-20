import os
import math
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text

# ============================================================
# Argument parsing
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarise window-level MLP-VAE shape and venation classification results across scaffolds."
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
        help="Scaffolds to include.",
    )

    parser.add_argument(
        "--beta_label",
        type=str,
        default="100",
        help="Beta label used in output folder name.",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
        help="Warmup value used in output folder name.",
    )

    parser.add_argument(
        "--input_csv_name",
        type=str,
        default="window_level_shape_venation_cvae_logistic_metrics.csv",
        help="Metrics CSV filename.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional output directory.",
    )
    parser.add_argument(
        "--input_subdir",
        type=str,
        default="shape_venation_cvae_5fold_cv_results",
        help="Subdirectory under each root_dir containing the metrics CSV.",
    )
    return parser.parse_args()


def resolve_root_dir(base_dir, scaffold, beta_label, warmup):
    return os.path.join(
        base_dir,
        f"scaffold_{scaffold}",
        f"outputs_mlpcvae_scaffold{scaffold}_conditionisland_beta{beta_label}_warmup{warmup}_allblocks_test",
    )


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    if args.output_dir is None:
        output_dir = os.path.join(
            args.base_dir,
            f"summary_scaffold1_14_shape_venation_cvae_beta{args.beta_label}_allblocks_5fold_cv",
        )
    else:
        output_dir = args.output_dir

    os.makedirs(output_dir, exist_ok=True)

    merged_rows = []

    print("=" * 80)
    print("Loading window-level shape and venation classification metrics")
    print("=" * 80)

    for scaffold in args.scaffolds:
        root_dir = resolve_root_dir(
            base_dir=args.base_dir,
            scaffold=scaffold,
            beta_label=args.beta_label,
            warmup=args.warmup,
        )

        input_csv = os.path.join(
            root_dir,
            args.input_subdir,
            args.input_csv_name,
        )

        print(f"Scaffold {scaffold}")
        print(f"ROOT_DIR:  {root_dir}")
        print(f"INPUT_CSV: {input_csv}")

        if not os.path.exists(input_csv):
            print(f"[Skip] Missing input CSV: {input_csv}")
            print("-" * 80)
            continue

        df = pd.read_csv(input_csv)
        df["scaffold"] = scaffold
        merged_rows.append(df)

        print(f"Loaded: {df.shape}")
        print("-" * 80)

    if len(merged_rows) == 0:
        raise RuntimeError("No input CSV files were loaded. Please check paths.")

    summary = pd.concat(merged_rows, axis=0, ignore_index=True)
    summary = summary.sort_values(["scaffold", "block_id"]).reset_index(drop=True)

    print("=" * 80)
    print("Merged dataframe:")
    print(summary.head())
    print("=" * 80)
    print("Columns:")
    print(summary.columns.tolist())
    print("=" * 80)

    required_cols = [
        "scaffold",
        "block_id",
        "block_name",
        "n_snps",
        "input_dim",
        "window_type",
        "best_epoch",
        "best_val_loss",
        "cvae_test_loss",
        "cvae_test_recon",
        "cvae_test_kl",
        "shape_test_balanced_acc",
        "shape_test_auc",
        "shape_test_macro_f1",
        "venation_test_balanced_acc",
        "venation_test_auc",
        "venation_test_macro_f1",
        
        "shape_cv_acc_mean",
        "shape_cv_acc_std",
        "shape_cv_balanced_acc_mean",
        "shape_cv_balanced_acc_std",
        "shape_cv_macro_f1_mean",
        "shape_cv_macro_f1_std",
        "shape_cv_auc_mean",
        "shape_cv_auc_std",

        "venation_cv_acc_mean",
        "venation_cv_acc_std",
        "venation_cv_balanced_acc_mean",
        "venation_cv_balanced_acc_std",
        "venation_cv_macro_f1_mean",
        "venation_cv_macro_f1_std",
        "venation_cv_auc_mean",
        "venation_cv_auc_std",
    ]

    missing_cols = [c for c in required_cols if c not in summary.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Current cVAE script saves cvae_test_recon as BCE / batch_size.
    # Divide by input_dim to compare reconstruction loss across windows of different sizes.
    summary["cvae_test_recon_per_feature"] = (
        summary["cvae_test_recon"] / summary["input_dim"]
    )

    summary_csv = os.path.join(
        output_dir,
        "merged_scaffold1_14_shape_venation_cvae_5fold_cv_summary.csv",
    )
    summary.to_csv(summary_csv, index=False)

    print("Saved merged summary CSV:")
    print(summary_csv)
    print("=" * 80)

    # ============================================================
    # Save text summary
    # ============================================================

    summary_txt = os.path.join(output_dir, "summary_statistics.txt")

    with open(summary_txt, "w") as f:
        f.write("Merged scaffold 1-14 MLP-cVAE shape and venation classification summary\n")
        f.write("=" * 80 + "\n")
        f.write(f"Scaffolds: {args.scaffolds}\n")
        f.write(f"Beta label: {args.beta_label}\n")
        f.write(f"Warmup in output folder name: {args.warmup}\n")
        f.write(f"Total windows: {len(summary)}\n\n")

        for scaffold in sorted(summary["scaffold"].unique()):
            sub = summary[summary["scaffold"] == scaffold]

            f.write(f"Scaffold {scaffold}\n")
            f.write("-" * 80 + "\n")
            f.write(f"Number of windows:                 {len(sub)}\n")

            f.write("\nShape classification\n")
            f.write(f"Mean balanced accuracy:            {sub['shape_test_balanced_acc'].mean():.4f}\n")
            f.write(f"Std balanced accuracy:             {sub['shape_test_balanced_acc'].std():.4f}\n")
            f.write(f"Mean AUC:                          {sub['shape_test_auc'].mean():.4f}\n")
            f.write(f"Std AUC:                           {sub['shape_test_auc'].std():.4f}\n")
            f.write(f"Mean Macro F1:                     {sub['shape_test_macro_f1'].mean():.4f}\n")
            f.write(f"Std Macro F1:                      {sub['shape_test_macro_f1'].std():.4f}\n")

            f.write("\nVenation classification\n")
            f.write(f"Mean balanced accuracy:            {sub['venation_test_balanced_acc'].mean():.4f}\n")
            f.write(f"Std balanced accuracy:             {sub['venation_test_balanced_acc'].std():.4f}\n")
            f.write(f"Mean AUC:                          {sub['venation_test_auc'].mean():.4f}\n")
            f.write(f"Std AUC:                           {sub['venation_test_auc'].std():.4f}\n")
            f.write(f"Mean Macro F1:                     {sub['venation_test_macro_f1'].mean():.4f}\n")
            f.write(f"Std Macro F1:                      {sub['venation_test_macro_f1'].std():.4f}\n")

            f.write("\ncVAE/window statistics\n")
            f.write(f"Mean recon per feature:            {sub['cvae_test_recon_per_feature'].mean():.6f}\n")
            f.write(f"Std recon per feature:             {sub['cvae_test_recon_per_feature'].std():.6f}\n")
            f.write(f"Mean KL:                           {sub['cvae_test_kl'].mean():.6f}\n")
            f.write(f"Std KL:                            {sub['cvae_test_kl'].std():.6f}\n")
            f.write(f"Mean n SNPs:                       {sub['n_snps'].mean():.1f}\n")
            f.write(f"Std n SNPs:                        {sub['n_snps'].std():.1f}\n")
            f.write("\n")

        f.write("Overall summary\n")
        f.write("-" * 80 + "\n")

        f.write("\nShape classification\n")
        f.write(f"Mean balanced accuracy:            {summary['shape_test_balanced_acc'].mean():.4f}\n")
        f.write(f"Std balanced accuracy:             {summary['shape_test_balanced_acc'].std():.4f}\n")
        f.write(f"Mean AUC:                          {summary['shape_test_auc'].mean():.4f}\n")
        f.write(f"Std AUC:                           {summary['shape_test_auc'].std():.4f}\n")
        f.write(f"Mean Macro F1:                     {summary['shape_test_macro_f1'].mean():.4f}\n")
        f.write(f"Std Macro F1:                      {summary['shape_test_macro_f1'].std():.4f}\n")

        f.write("\nVenation classification\n")
        f.write(f"Mean balanced accuracy:            {summary['venation_test_balanced_acc'].mean():.4f}\n")
        f.write(f"Std balanced accuracy:             {summary['venation_test_balanced_acc'].std():.4f}\n")
        f.write(f"Mean AUC:                          {summary['venation_test_auc'].mean():.4f}\n")
        f.write(f"Std AUC:                           {summary['venation_test_auc'].std():.4f}\n")
        f.write(f"Mean Macro F1:                     {summary['venation_test_macro_f1'].mean():.4f}\n")
        f.write(f"Std Macro F1:                      {summary['venation_test_macro_f1'].std():.4f}\n")

        f.write("\ncVAE/window statistics\n")
        f.write(f"Mean recon per feature:            {summary['cvae_test_recon_per_feature'].mean():.6f}\n")
        f.write(f"Std recon per feature:             {summary['cvae_test_recon_per_feature'].std():.6f}\n")
        f.write(f"Mean KL:                           {summary['cvae_test_kl'].mean():.6f}\n")
        f.write(f"Std KL:                            {summary['cvae_test_kl'].std():.6f}\n")
        f.write(f"Mean n SNPs:                       {summary['n_snps'].mean():.1f}\n")
        f.write(f"Std n SNPs:                        {summary['n_snps'].std():.1f}\n\n")

        for task_name, metric_info in [
            (
                "Shape",
                [
                    ("CV AUC mean", "shape_cv_auc_mean"),
                    ("cv Balanced Accuracy mean", "shape_cv_balanced_acc_mean"),
                    ("CV Macro F1 mean", "shape_cv_macro_f1_mean"),
                ],
            ),
            (
                "Venation",
                [
                    ("CV AUC mean", "venation_cv_auc_mean"),
                    ("cv Balanced Accuracy mean", "venation_cv_balanced_acc_mean"),
                    ("CV Macro F1 mean", "venation_cv_macro_f1_mean"),
                ],
            ),
        ]:
            for metric_name, metric_col in metric_info:
                if task_name == "Shape":
                    bal_col = "shape_test_balanced_acc"
                    auc_col = "shape_test_auc"
                    f1_col = "shape_test_macro_f1"
                else:
                    bal_col = "venation_test_balanced_acc"
                    auc_col = "venation_test_auc"
                    f1_col = "venation_test_macro_f1"

                f.write(f"Top 10 windows by {task_name} {metric_name}\n")
                f.write("-" * 80 + "\n")
                f.write(
                    summary.sort_values(metric_col, ascending=False)[
                        [
                            "scaffold",
                            "block_id",
                            "n_snps",
                            bal_col,
                            auc_col,
                            f1_col,
                            "cvae_test_recon_per_feature",
                            "cvae_test_kl",
                        ]
                    ].head(10).to_string(index=False)
                )
                f.write("\n\n")

                f.write(f"Bottom 10 windows by {task_name} {metric_name}\n")
                f.write("-" * 80 + "\n")
                f.write(
                    summary.sort_values(metric_col, ascending=True)[
                        [
                            "scaffold",
                            "block_id",
                            "n_snps",
                            bal_col,
                            auc_col,
                            f1_col,
                            "cvae_test_recon_per_feature",
                            "cvae_test_kl",
                        ]
                    ].head(10).to_string(index=False)
                )
                f.write("\n\n")

    print("Saved summary statistics:")
    print(summary_txt)
    print("=" * 80)

    # ============================================================
    # Plot helper: line plots by scaffold
    # ============================================================

    def plot_line_metric(metric_col, ylabel, title, filename, ylim=(0.0, 1.02)):
        scaffolds = sorted(summary["scaffold"].unique())
        n_scaffolds = len(scaffolds)

        ncols = 4
        nrows = math.ceil(n_scaffolds / ncols)

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(4.5 * ncols, 3.2 * nrows),
            sharey=True,
        )

        axes = axes.flatten()

        for ax, scaffold in zip(axes, scaffolds):
            sub = summary[summary["scaffold"] == scaffold].sort_values("block_id").copy()

            ax.plot(
                sub["block_id"],
                sub[metric_col],
                marker="o",
                markersize=2.5,
                linewidth=1.0,
                alpha=0.85,
            )

            mean_value = sub[metric_col].mean()
            ax.axhline(
                mean_value,
                linestyle="--",
                linewidth=1,
                alpha=0.8,
                label=f"Mean = {mean_value:.3f}",
            )

            ax.set_title(f"Scaffold {scaffold}")
            ax.set_xlabel("LD window / block ID")
            ax.set_ylabel(ylabel)

            if ylim is not None:
                ax.set_ylim(*ylim)

            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)

        for j in range(len(scaffolds), len(axes)):
            axes[j].axis("off")

        fig.suptitle(title, fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        save_path = os.path.join(output_dir, filename)
        plt.savefig(save_path, dpi=300)
        plt.close()

        print("Saved:")
        print(save_path)

    # ============================================================
    # Plot helper: reconstruction loss per feature vs any metric
    # ============================================================

    def plot_recon_vs_metric(metric_col, ylabel, title, filename, top_n=10, bottom_n=10):
        plt.figure(figsize=(9, 6))

        for scaffold in sorted(summary["scaffold"].unique()):
            sub = summary[summary["scaffold"] == scaffold]

            plt.scatter(
                sub["cvae_test_recon_per_feature"],
                sub[metric_col],
                alpha=0.75,
                s=35,
                label=f"Scaffold {scaffold}",
            )

        # Label top and bottom windows according to this metric
        label_rows = pd.concat([
            summary.sort_values(metric_col, ascending=False).head(top_n),
            summary.sort_values(metric_col, ascending=True).head(bottom_n),
        ]).drop_duplicates(subset=["scaffold", "block_id"])

        texts = []

        for _, row in label_rows.iterrows():
            texts.append(
                plt.text(
                    row["cvae_test_recon_per_feature"],
                    row[metric_col],
                    f"s{int(row['scaffold'])}_b{int(row['block_id'])}",
                    fontsize=7,
                    ha="center",
                    va="center",
                )
            )

        adjust_text(
            texts,
            arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=5, shrinkB=5),
            expand_text=(1.2, 1.4),
            expand_points=(1.2, 1.4),
            force_text=(0.5, 0.8),
            force_points=(0.3, 0.5),
        )

        plt.xlabel("VAE test reconstruction loss per feature")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.ylim(0.0, 1.02)
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()

        save_path = os.path.join(output_dir, filename)
        plt.savefig(save_path, dpi=300)
        plt.close()

        print("Saved:")
        print(save_path)

    # ============================================================
    # Shape classification plots
    # ============================================================

    # plot_line_metric(
    #     metric_col="shape_test_balanced_acc",
    #     ylabel="Test Balanced Accuracy",
    #     title="Shape Classification: Test Balanced Accuracy across Scaffolds 1-14",
    #     filename="plot1_shape_test_balanced_accuracy.png",
    # )

    # plot_line_metric(
    #     metric_col="shape_test_auc",
    #     ylabel="Test AUC",
    #     title="Shape Classification: Test AUC across Scaffolds 1-14",
    #     filename="plot2_shape_test_auc.png",
    # )

    # plot_line_metric(
    #     metric_col="shape_test_macro_f1",
    #     ylabel="Test Macro F1",
    #     title="Shape Classification: Test Macro F1 across Scaffolds 1-14",
    #     filename="plot3_shape_test_macro_f1.png",
    # )

    # ============================================================
    # Venation classification plots
    # ============================================================

    # plot_line_metric(
    #     metric_col="venation_test_balanced_acc",
    #     ylabel="Test Balanced Accuracy",
    #     title="Venation Classification: Test Balanced Accuracy across Scaffolds 1-14",
    #     filename="plot4_venation_test_balanced_accuracy.png",
    # )

    # plot_line_metric(
    #     metric_col="venation_test_auc",
    #     ylabel="Test AUC",
    #     title="Venation Classification: Test AUC across Scaffolds 1-14",
    #     filename="plot5_venation_test_auc.png",
    # )

    # plot_line_metric(
    #     metric_col="venation_test_macro_f1",
    #     ylabel="Test Macro F1",
    #     title="Venation Classification: Test Macro F1 across Scaffolds 1-14",
    #     filename="plot6_venation_test_macro_f1.png",
    # )
    
    
    # ============================================================
    # 5-fold CV classification plots
    # ============================================================

    plot_line_metric(
        metric_col="shape_cv_auc_mean",
        ylabel="Shape 5-fold CV AUC mean",
        title="Shape Classification: 5-fold CV AUC across Scaffolds 1-14",
        filename="plot_cv1_shape_5fold_cv_auc_mean.png",
    )

    plot_line_metric(
        metric_col="shape_cv_balanced_acc_mean",
        ylabel="Shape 5-fold CV Balanced Accuracy mean",
        title="Shape Classification: 5-fold CV Balanced Accuracy across Scaffolds 1-14",
        filename="plot_cv2_shape_5fold_cv_balanced_accuracy_mean.png",
    )

    plot_line_metric(
        metric_col="shape_cv_macro_f1_mean",
        ylabel="Shape 5-fold CV Macro F1 mean",
        title="Shape Classification: 5-fold CV Macro F1 across Scaffolds 1-14",
        filename="plot_cv3_shape_5fold_cv_macro_f1_mean.png",
    )

    plot_line_metric(
        metric_col="venation_cv_auc_mean",
        ylabel="Venation 5-fold CV AUC mean",
        title="Venation Classification: 5-fold CV AUC across Scaffolds 1-14",
        filename="plot_cv4_venation_5fold_cv_auc_mean.png",
    )

    plot_line_metric(
        metric_col="venation_cv_balanced_acc_mean",
        ylabel="Venation 5-fold CV Balanced Accuracy mean",
        title="Venation Classification: 5-fold CV Balanced Accuracy across Scaffolds 1-14",
        filename="plot_cv5_venation_5fold_cv_balanced_accuracy_mean.png",
    )

    plot_line_metric(
        metric_col="venation_cv_macro_f1_mean",
        ylabel="Venation 5-fold CV Macro F1 mean",
        title="Venation Classification: 5-fold CV Macro F1 across Scaffolds 1-14",
        filename="plot_cv6_venation_5fold_cv_macro_f1_mean.png",
    )

    # ============================================================
    # Reconstruction loss per feature vs classification metrics
    # ============================================================

    # plot_recon_vs_metric(
    #     metric_col="shape_test_auc",
    #     ylabel="Shape test AUC",
    #     title="Reconstruction Loss per Feature vs Shape Test AUC",
    #     filename="plot7_recon_per_feature_vs_shape_test_auc.png",
    # )

    # plot_recon_vs_metric(
    #     metric_col="shape_test_balanced_acc",
    #     ylabel="Shape test Balanced Accuracy",
    #     title="Reconstruction Loss per Feature vs Shape Test Balanced Accuracy",
    #     filename="plot8_recon_per_feature_vs_shape_test_balanced_accuracy.png",
    # )

    # plot_recon_vs_metric(
    #     metric_col="shape_test_macro_f1",
    #     ylabel="Shape test Macro F1",
    #     title="Reconstruction Loss per Feature vs Shape Test Macro F1",
    #     filename="plot9_recon_per_feature_vs_shape_test_macro_f1.png",
    # )

    # plot_recon_vs_metric(
    #     metric_col="venation_test_auc",
    #     ylabel="Venation test AUC",
    #     title="Reconstruction Loss per Feature vs Venation Test AUC",
    #     filename="plot10_recon_per_feature_vs_venation_test_auc.png",
    # )

    # plot_recon_vs_metric(
    #     metric_col="venation_test_balanced_acc",
    #     ylabel="Venation test Balanced Accuracy",
    #     title="Reconstruction Loss per Feature vs Venation Test Balanced Accuracy",
    #     filename="plot11_recon_per_feature_vs_venation_test_balanced_accuracy.png",
    # )

    # plot_recon_vs_metric(
    #     metric_col="venation_test_macro_f1",
    #     ylabel="Venation test Macro F1",
    #     title="Reconstruction Loss per Feature vs Venation Test Macro F1",
    #     filename="plot12_recon_per_feature_vs_venation_test_macro_f1.png",
    # )
    
    plot_recon_vs_metric(
        metric_col="shape_cv_auc_mean",
        ylabel="Shape 5-fold CV AUC mean",
        title="Reconstruction Loss per Feature vs Shape 5-fold CV AUC",
        filename="plot_cv9_recon_per_feature_vs_shape_5fold_cv_auc_mean.png",
    )

    plot_recon_vs_metric(
        metric_col="venation_cv_auc_mean",
        ylabel="Venation 5-fold CV AUC mean",
        title="Reconstruction Loss per Feature vs Venation 5-fold CV AUC",
        filename="plot_cv10_recon_per_feature_vs_venation_5fold_cv_auc_mean.png",
    )
    
    plot_recon_vs_metric(
        metric_col="shape_cv_balanced_acc_mean",
        ylabel="Shape 5-fold CV Balanced Accuracy mean",
        title="Reconstruction Loss per Feature vs Shape 5-fold CV Balanced Accuracy",
        filename="plot_cv11_recon_per_feature_vs_shape_5fold_cv_balanced_accuracy_mean.png",
    )
    
    plot_recon_vs_metric(
        metric_col="venation_cv_balanced_acc_mean",
        ylabel="Venation 5-fold CV Balanced Accuracy mean",
        title="Reconstruction Loss per Feature vs Venation 5-fold CV Balanced Accuracy",
        filename="plot_cv12_recon_per_feature_vs_venation_5fold_cv_balanced_accuracy_mean.png",
    )
    
    plot_recon_vs_metric(
        metric_col="shape_cv_macro_f1_mean",
        ylabel="Shape 5-fold CV Macro F1 mean",
        title="Reconstruction Loss per Feature vs Shape 5-fold CV Macro F1",
        filename="plot_cv13_recon_per_feature_vs_shape_5fold_cv_macro_f1_mean.png",
    )
    
    plot_recon_vs_metric(
        metric_col="venation_cv_macro_f1_mean",
        ylabel="Venation 5-fold CV Macro F1 mean",
        title="Reconstruction Loss per Feature vs Venation 5-fold CV Macro F1",
        filename="plot_cv14_recon_per_feature_vs_venation_5fold_cv_macro_f1_mean.png",
    )
    


    # ============================================================
    # Number of SNPs per LD window
    # ============================================================

    plot_line_metric(
        metric_col="n_snps",
        ylabel="Number of SNPs",
        title="Number of SNPs per LD-informed Window across Scaffolds 1-14",
        filename="plot13_number_of_snps_per_ld_window.png",
        ylim=None,
    )

    print("=" * 80)
    print("Done.")
    print("All outputs saved to:")
    print(output_dir)
    print("=" * 80)


if __name__ == "__main__":
    main()