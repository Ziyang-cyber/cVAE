#!/usr/bin/env python3

import argparse
import os

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


TASKS = ("population", "region", "island")
SPLITS = ("train", "val", "test")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run population, region and island Logistic Regression probes "
            "using island-cVAE posterior mean mu."
        )
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        default=None,
        help="Directory containing block_000, block_001, ...",
    )
    parser.add_argument(
        "--scaffold",
        type=int,
        default=None,
        help="Scaffold number, used to construct root_dir.",
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default="/mnt/shared/scratch/zzhang/hawaii_300",
    )
    parser.add_argument(
        "--n_blocks",
        type=str,
        default="auto",
        help="Number of blocks to evaluate, or 'auto'.",
    )
    parser.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Output window-level metric CSV.",
    )
    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
        help="Inverse L2 regularization strength.",
    )
    parser.add_argument(
        "--no_class_weight",
        action="store_true",
        help="Disable class_weight='balanced'.",
    )
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--cv_splits", type=int, default=5)
    return parser.parse_args()


def resolve_config(args):
    if args.root_dir is None:
        if args.scaffold is None:
            raise ValueError("Provide either --root_dir or --scaffold.")

        root_dir = os.path.join(
            args.base_dir,
            f"scaffold_{args.scaffold}",
            (
                f"outputs_mlpcvae_scaffold{args.scaffold}_"
                "conditionisland_beta100_warmup50_allblocks_test"
            ),
        )
    else:
        root_dir = args.root_dir

    if args.n_blocks == "auto":
        block_dirs = [
            name
            for name in os.listdir(root_dir)
            if name.startswith("block_")
            and os.path.isdir(os.path.join(root_dir, name))
        ]
        block_ids = sorted(
            int(name.split("_")[-1])
            for name in block_dirs
            if name.split("_")[-1].isdigit()
        )
        n_blocks = max(block_ids) + 1 if block_ids else 0
    else:
        n_blocks = int(args.n_blocks)

    if args.out_csv is None:
        out_csv = os.path.join(
            root_dir,
            "window_level_population_region_island_"
            "cvae_logistic_metrics.csv",
        )
    else:
        out_csv = args.out_csv

    return root_dir, n_blocks, out_csv


def read_metric_csv(path):
    if not os.path.exists(path):
        return {}

    frame = pd.read_csv(path)
    if frame.shape[0] == 1:
        return frame.iloc[0].to_dict()
    if frame.shape[1] >= 2:
        return dict(zip(frame.iloc[:, 0], frame.iloc[:, 1]))
    return {}


def clean_labels(values):
    return np.asarray(
        [str(value).strip() for value in values],
        dtype=object,
    )


def load_block_arrays(block_dir):
    arrays = {}

    for split_name in SPLITS:
        arrays[f"{split_name}_mu"] = np.load(
            os.path.join(block_dir, f"{split_name}_mu.npy")
        )

        for task_name in TASKS:
            arrays[f"{task_name}_{split_name}"] = clean_labels(
                np.load(
                    os.path.join(
                        block_dir,
                        f"{task_name}_{split_name}.npy",
                    ),
                    allow_pickle=True,
                )
            )

    return arrays


def make_classifier(C, class_weight, seed):
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    max_iter=5000,
                    solver="lbfgs",
                    penalty="l2",
                    C=C,
                    class_weight=class_weight,
                    random_state=seed,
                ),
            ),
        ]
    )


def macro_ovr_auc(y_true, probabilities, n_classes):
    class_aucs = []

    for class_id in range(n_classes):
        binary_true = (y_true == class_id).astype(int)
        if len(np.unique(binary_true)) == 2:
            class_aucs.append(
                roc_auc_score(
                    binary_true,
                    probabilities[:, class_id],
                )
            )

    return float(np.mean(class_aucs)) if class_aucs else np.nan


def evaluate_classifier(classifier, X, y, n_classes):
    prediction = classifier.predict(X)
    probabilities = classifier.predict_proba(X)

    return {
        "acc": accuracy_score(y, prediction),
        "balanced_acc": balanced_accuracy_score(y, prediction),
        "macro_f1": f1_score(
            y,
            prediction,
            average="macro",
            zero_division=0,
        ),
        "auc": macro_ovr_auc(y, probabilities, n_classes),
    }


def evaluate_cv(
    X,
    y,
    C,
    class_weight,
    seed,
    n_splits,
    n_classes,
):
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    fold_metrics = {
        "acc": [],
        "balanced_acc": [],
        "macro_f1": [],
        "auc": [],
    }

    for fold_id, (train_idx, test_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        classifier = make_classifier(C, class_weight, seed)
        classifier.fit(X[train_idx], y[train_idx])

        metrics = evaluate_classifier(
            classifier,
            X[test_idx],
            y[test_idx],
            n_classes,
        )

        for metric_name in fold_metrics:
            fold_metrics[metric_name].append(metrics[metric_name])

        print(
            f"      fold {fold_id}: "
            f"AUC={metrics['auc']:.3f}, "
            f"balanced_acc={metrics['balanced_acc']:.3f}, "
            f"macro_f1={metrics['macro_f1']:.3f}"
        )

    summary = {}
    for metric_name, values in fold_metrics.items():
        values = np.asarray(values, dtype=float)
        summary[f"cv_{metric_name}_mean"] = np.nanmean(values)
        summary[f"cv_{metric_name}_std"] = np.nanstd(values)

    return summary


def evaluate_task(
    arrays,
    encoded_labels,
    C,
    class_weight,
    seed,
    cv_splits,
    n_classes,
):
    classifier = make_classifier(C, class_weight, seed)
    classifier.fit(
        arrays["train_mu"],
        encoded_labels["train"],
    )

    metrics = {}
    for split_name in SPLITS:
        split_metrics = evaluate_classifier(
            classifier,
            arrays[f"{split_name}_mu"],
            encoded_labels[split_name],
            n_classes,
        )
        for metric_name, value in split_metrics.items():
            metrics[f"{split_name}_{metric_name}"] = value

    all_mu = np.concatenate(
        [arrays[f"{split_name}_mu"] for split_name in SPLITS],
        axis=0,
    )
    all_y = np.concatenate(
        [encoded_labels[split_name] for split_name in SPLITS]
    )

    metrics.update(
        evaluate_cv(
            X=all_mu,
            y=all_y,
            C=C,
            class_weight=class_weight,
            seed=seed,
            n_splits=cv_splits,
            n_classes=n_classes,
        )
    )

    return metrics


def encode_labels(arrays, task_name):
    encoder = LabelEncoder()
    all_labels = np.concatenate(
        [arrays[f"{task_name}_{split_name}"] for split_name in SPLITS]
    )
    encoder.fit(all_labels)

    encoded = {
        split_name: encoder.transform(
            arrays[f"{task_name}_{split_name}"]
        )
        for split_name in SPLITS
    }
    return encoder, encoded


def print_distributions(arrays):
    for split_name in SPLITS:
        print(f"\n{split_name.upper()}:")
        for task_name in TASKS:
            print(f"{task_name} distribution:")
            print(
                pd.Series(arrays[f"{task_name}_{split_name}"])
                .value_counts()
                .sort_index()
                .to_string()
            )


def main():
    args = parse_args()
    root_dir, n_blocks, out_csv = resolve_config(args)

    os.makedirs(
        os.path.dirname(os.path.abspath(out_csv)),
        exist_ok=True,
    )

    class_weight = None if args.no_class_weight else "balanced"

    print("=" * 80)
    print(
        "Population, Region and Island Logistic Regression "
        "using island-cVAE posterior mean mu"
    )
    print("=" * 80)
    print(f"ROOT_DIR:     {root_dir}")
    print(f"N_BLOCKS:     {n_blocks}")
    print(f"OUT_CSV:      {out_csv}")
    print(f"C:            {args.C}")
    print(f"class_weight: {class_weight}")
    print(f"seed:         {args.seed}")
    print(f"CV folds:     {args.cv_splits}")
    print("LR input:     cVAE mu only")
    print("=" * 80)

    rows = []
    encoders = None
    encoded_tasks = None
    reference_labels = None

    for block_id in range(n_blocks):
        block_name = f"block_{block_id:03d}"
        block_dir = os.path.join(root_dir, block_name)

        if not os.path.isdir(block_dir):
            print(f"[Skip] Missing {block_dir}")
            continue

        required_files = [
            f"{split_name}_mu.npy"
            for split_name in SPLITS
        ] + [
            f"{task_name}_{split_name}.npy"
            for task_name in TASKS
            for split_name in SPLITS
        ]
        missing = [
            filename
            for filename in required_files
            if not os.path.isfile(os.path.join(block_dir, filename))
        ]
        if missing:
            print(f"[Skip] Incomplete {block_name}: {missing}")
            continue

        print("\n" + "=" * 80)
        print(f"Evaluating {block_name}")
        print("=" * 80)

        arrays = load_block_arrays(block_dir)

        current_labels = {
            f"{task_name}_{split_name}": arrays[
                f"{task_name}_{split_name}"
            ]
            for task_name in TASKS
            for split_name in SPLITS
        }

        if reference_labels is None:
            reference_labels = current_labels
            encoders = {}
            encoded_tasks = {}

            for task_name in TASKS:
                encoder, encoded = encode_labels(arrays, task_name)
                encoders[task_name] = encoder
                encoded_tasks[task_name] = encoded

            print_distributions(arrays)

            mapping_rows = [
                {
                    "task": task_name,
                    "encoded_id": class_id,
                    "class_name": class_name,
                }
                for task_name in TASKS
                for class_id, class_name in enumerate(
                    encoders[task_name].classes_
                )
            ]
            mapping_path = os.path.splitext(out_csv)[0] + "_class_mapping.csv"
            pd.DataFrame(mapping_rows).to_csv(mapping_path, index=False)
        else:
            for key, values in current_labels.items():
                if not np.array_equal(reference_labels[key], values):
                    raise ValueError(
                        f"Geographic labels changed in {block_name}: {key}"
                    )

        block_info = read_metric_csv(
            os.path.join(block_dir, "block_info.csv")
        )
        best_info = read_metric_csv(
            os.path.join(block_dir, "best_model_summary.csv")
        )
        final_metrics = read_metric_csv(
            os.path.join(block_dir, "final_test_metrics.csv")
        )

        row = {
            "model_type": "island_cvae",
            "condition": block_info.get("condition", "island"),
            "condition_dim": block_info.get("condition_dim", 3),
            "block_id": block_id,
            "block_name": block_name,
            "start": block_info.get("start", np.nan),
            "end": block_info.get("end", np.nan),
            "n_snps": block_info.get("n_snps", np.nan),
            "input_dim": block_info.get("input_dim", np.nan),
            "latent_dim": block_info.get("latent_dim", np.nan),
            "window_type": block_info.get("window_type", ""),
            "best_epoch": best_info.get("best_epoch", np.nan),
            "best_val_loss": best_info.get("best_val_loss", np.nan),
            "cvae_test_loss": final_metrics.get("loss", np.nan),
            "cvae_test_recon": final_metrics.get("recon", np.nan),
            "cvae_test_kl": final_metrics.get("kl", np.nan),
        }

        for task_name in TASKS:
            n_classes = len(encoders[task_name].classes_)
            print(
                f"  {task_name}: {n_classes} classes; "
                f"chance balanced accuracy={1.0 / n_classes:.3f}"
            )

            task_metrics = evaluate_task(
                arrays=arrays,
                encoded_labels=encoded_tasks[task_name],
                C=args.C,
                class_weight=class_weight,
                seed=args.seed,
                cv_splits=args.cv_splits,
                n_classes=n_classes,
            )

            row[f"{task_name}_n_classes"] = n_classes
            row[f"{task_name}_chance_balanced_acc"] = 1.0 / n_classes

            for metric_name, value in task_metrics.items():
                row[f"{task_name}_{metric_name}"] = value

            print(
                f"  {task_name}: "
                f"test_AUC={task_metrics['test_auc']:.3f}, "
                f"CV_AUC={task_metrics['cv_auc_mean']:.3f} "
                f"+/- {task_metrics['cv_auc_std']:.3f}, "
                "CV_balanced_acc="
                f"{task_metrics['cv_balanced_acc_mean']:.3f} "
                f"+/- {task_metrics['cv_balanced_acc_std']:.3f}"
            )

        rows.append(row)

    result = pd.DataFrame(rows)
    result.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print(f"Completed {len(result)} blocks")
    print(f"Saved metrics: {out_csv}")
    print("=" * 80)

    for task_name in TASKS:
        metric = f"{task_name}_cv_auc_mean"
        print(f"\nTop 10 windows by {metric}:")
        print(
            result.sort_values(metric, ascending=False)[
                [
                    "block_id",
                    "block_name",
                    metric,
                    f"{task_name}_cv_auc_std",
                    f"{task_name}_cv_balanced_acc_mean",
                    f"{task_name}_cv_macro_f1_mean",
                ]
            ]
            .head(10)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()