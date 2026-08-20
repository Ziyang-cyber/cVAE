import os
import argparse
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

# ============================================================
# Argument parsing
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run window-level shape and venation Logistic Regression using cVAE posterior mean mu."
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
        help="Scaffold number, e.g. 11, 12, 13, 14. Used to auto-generate root_dir.",
    )

    parser.add_argument(
        "--base_dir",
        type=str,
        default="/home/zzhang/scratch/hawaii_300",
        help="Base directory containing scaffold folders.",
    )

    parser.add_argument(
        "--n_blocks",
        type=str,
        default="auto",
        help="Number of blocks to evaluate, or 'auto'. Default: auto.",
    )

    parser.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Output CSV path. Default: root_dir/window_level_shape_venation_probe_metrics.csv",
    )

    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
        help="Inverse regularization strength for logistic regression.",
    )

    parser.add_argument(
        "--no_class_weight",
        action="store_true",
        help="Disable class_weight='balanced'.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1024,
        help="Random seed.",
    )

    parser.add_argument(
        "--cv_splits",
        type=int,
        default=5,
        help="Number of CV folds.",
    )

    return parser.parse_args()


def resolve_config(args):
    if args.root_dir is None:
        if args.scaffold is None:
            raise ValueError("You must provide either --root_dir or --scaffold.")

        root_dir = os.path.join(
            args.base_dir,
            f"scaffold_{args.scaffold}",
            f"outputs_mlpcvae_scaffold{args.scaffold}_conditionisland_beta100_warmup50_allblocks_test",
        )
    else:
        root_dir = args.root_dir

    if args.n_blocks == "auto":
        block_dirs = [
            d for d in os.listdir(root_dir)
            if d.startswith("block_") and os.path.isdir(os.path.join(root_dir, d))
        ]
        block_ids = sorted([int(d.split("_")[1]) for d in block_dirs])
        n_blocks = max(block_ids) + 1 if block_ids else 0
    else:
        n_blocks = int(args.n_blocks)

    if args.out_csv is None:
        out_csv = os.path.join(root_dir, "window_level_shape_venation_cvae_logistic_metrics.csv")
    else:
        out_csv = args.out_csv

    return root_dir, n_blocks, out_csv


# ============================================================
# Helper functions
# ============================================================

def read_metric_csv(path):
    """
    Read metric CSV robustly.

    Supports two common formats:
    1. index,value format:
           loss,0.123
           recon,0.456

    2. one-row table format:
           loss,recon,kl
           0.123,0.456,0.789
    """
    if not os.path.exists(path):
        return {}

    df = pd.read_csv(path)

    if df.shape[0] == 1:
        return df.iloc[0].to_dict()

    if df.shape[1] >= 2:
        return dict(zip(df.iloc[:, 0], df.iloc[:, 1]))

    return {}


def load_block_arrays(block_dir):
    train_mu = np.load(os.path.join(block_dir, "train_mu.npy"))
    val_mu = np.load(os.path.join(block_dir, "val_mu.npy"))
    test_mu = np.load(os.path.join(block_dir, "test_mu.npy"))

    y_train = np.load(os.path.join(block_dir, "y_train.npy")).astype(int)
    y_val = np.load(os.path.join(block_dir, "y_val.npy")).astype(int)
    y_test = np.load(os.path.join(block_dir, "y_test.npy")).astype(int)

    return train_mu, val_mu, test_mu, y_train, y_val, y_test


def morph_to_shape(y):
    """
    Convert 4-class morph label to binary shape label.

    morph 0 = wtNw -> shape 0
    morph 1 = wtFw -> shape 0
    morph 2 = CwNw -> shape 1
    morph 3 = CwFw -> shape 1
    """
    return (y >= 2).astype(int)


def morph_to_venation(y):
    """
    Convert 4-class morph label to binary venation label.

    morph 0 = wtNw -> venation 0
    morph 1 = wtFw -> venation 1
    morph 2 = CwNw -> venation 0
    morph 3 = CwFw -> venation 1
    """
    return (y % 2).astype(int)


def make_binary_classifier(C, class_weight, seed):
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            penalty="l2",
            C=C,
            class_weight=class_weight,
            random_state=seed,
        )),
    ])

    return clf


def evaluate_binary_classifier(clf, X, y):
    pred = clf.predict(X)
    prob = clf.predict_proba(X)[:, 1]

    acc = accuracy_score(y, pred)
    balanced_acc = balanced_accuracy_score(y, pred)
    macro_f1 = f1_score(y, pred, average="macro", zero_division=0)

    if len(np.unique(y)) < 2:
        auc = np.nan
    else:
        auc = roc_auc_score(y, prob)

    return acc, balanced_acc, macro_f1, auc


def evaluate_cv(X, y, C, class_weight, seed, n_splits=5):
    """
    Stratified K-fold CV for binary logistic regression classification.

    This evaluates only the downstream task on fixed VAE latent representations.
    It does not retrain the VAE.
    """

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )

    fold_accs = []
    fold_bal_accs = []
    fold_macro_f1s = []
    fold_aucs = []

    for fold_id, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        print(f"Fold {fold_id + 1}")
        print("train label counts:", np.bincount(y[train_idx].astype(int)))
        print("test label counts: ", np.bincount(y[test_idx].astype(int)))
        X_train_fold = X[train_idx]
        X_test_fold = X[test_idx]

        y_train_fold = y[train_idx]
        y_test_fold = y[test_idx]

        clf = make_binary_classifier(
            C=C,
            class_weight=class_weight,
            seed=seed,
        )

        clf.fit(X_train_fold, y_train_fold)

        pred = clf.predict(X_test_fold)
        prob = clf.predict_proba(X_test_fold)[:, 1]

        acc = accuracy_score(y_test_fold, pred)
        bal_acc = balanced_accuracy_score(y_test_fold, pred)
        macro_f1 = f1_score(
            y_test_fold,
            pred,
            average="macro",
            zero_division=0,
        )

        if len(np.unique(y_test_fold)) < 2:
            auc = np.nan
        else:
            auc = roc_auc_score(y_test_fold, prob)

        fold_accs.append(acc)
        fold_bal_accs.append(bal_acc)
        fold_macro_f1s.append(macro_f1)
        fold_aucs.append(auc)

    fold_accs = np.array(fold_accs, dtype=float)
    fold_bal_accs = np.array(fold_bal_accs, dtype=float)
    fold_macro_f1s = np.array(fold_macro_f1s, dtype=float)
    fold_aucs = np.array(fold_aucs, dtype=float)

    return {
        "cv_acc_mean": np.nanmean(fold_accs),
        "cv_acc_std": np.nanstd(fold_accs),

        "cv_balanced_acc_mean": np.nanmean(fold_bal_accs),
        "cv_balanced_acc_std": np.nanstd(fold_bal_accs),

        "cv_macro_f1_mean": np.nanmean(fold_macro_f1s),
        "cv_macro_f1_std": np.nanstd(fold_macro_f1s),

        "cv_auc_mean": np.nanmean(fold_aucs),
        "cv_auc_std": np.nanstd(fold_aucs),
    }


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    root_dir, n_blocks, out_window_csv = resolve_config(args)

    os.makedirs(
        os.path.dirname(os.path.abspath(out_window_csv)),
        exist_ok=True,
    )
    
    class_weight = None if args.no_class_weight else "balanced"

    print("=" * 80)
    print("Window-level shape and venation Logistic Regression using posterior mean mu")
    print("=" * 80)
    print(f"ROOT_DIR:     {root_dir}")
    print(f"N_BLOCKS:     {n_blocks}")
    print(f"OUT_CSV:      {out_window_csv}")
    print(f"C:            {args.C}")
    print(f"class_weight: {class_weight}")
    print("=" * 80)

    rows = []

    ref_y_train = None
    ref_y_val = None
    ref_y_test = None

    for block_id in range(n_blocks):
        block_name = f"block_{block_id:03d}"
        block_dir = os.path.join(root_dir, block_name)

        if not os.path.exists(block_dir):
            print(f"[Skip] Missing block directory: {block_dir}")
            continue

        required_files = [
            "train_mu.npy",
            "val_mu.npy",
            "test_mu.npy",
            "y_train.npy",
            "y_val.npy",
            "y_test.npy",
        ]

        missing_files = [
            f for f in required_files
            if not os.path.exists(os.path.join(block_dir, f))
        ]

        if missing_files:
            print(f"[Skip] Incomplete block {block_name}; missing: {missing_files}")
            continue

        print("=" * 80)
        print(f"Evaluating {block_name}")
        print("=" * 80)

        train_mu, val_mu, test_mu, y_train_morph, y_val_morph, y_test_morph = (
            load_block_arrays(block_dir)
        )

        if ref_y_train is None:
            ref_y_train = y_train_morph
            ref_y_val = y_val_morph
            ref_y_test = y_test_morph
        else:
            assert np.array_equal(ref_y_train, y_train_morph), f"Train labels mismatch in {block_name}"
            assert np.array_equal(ref_y_val, y_val_morph), f"Val labels mismatch in {block_name}"
            assert np.array_equal(ref_y_test, y_test_morph), f"Test labels mismatch in {block_name}"

        y_shape_train = morph_to_shape(y_train_morph)
        y_shape_val = morph_to_shape(y_val_morph)
        y_shape_test = morph_to_shape(y_test_morph)

        y_ven_train = morph_to_venation(y_train_morph)
        y_ven_val = morph_to_venation(y_val_morph)
        y_ven_test = morph_to_venation(y_test_morph)
        
        
        # ========================================================
        # Combine train + val + test for 5-fold CV probe
        # ========================================================

        all_mu = np.concatenate(
            [train_mu, val_mu, test_mu],
            axis=0,
        )

        y_shape_all = np.concatenate(
            [y_shape_train, y_shape_val, y_shape_test],
            axis=0,
        )

        y_ven_all = np.concatenate(
            [y_ven_train, y_ven_val, y_ven_test],
            axis=0,
        )
        
        print("Shape sample distribution:")
        print(pd.Series(y_shape_all).value_counts().sort_index())

        print("Venation sample distribution:")
        print(pd.Series(y_ven_all).value_counts().sort_index())
        
        # ========================================================
        # Stratified 5-fold CV on fixed VAE latent mu
        # ========================================================

        shape_cv = evaluate_cv(
            X=all_mu,
            y=y_shape_all,
            C=args.C,
            class_weight=class_weight,
            seed=args.seed,
            n_splits=args.cv_splits,
        )

        ven_cv = evaluate_cv(
            X=all_mu,
            y=y_ven_all,
            C=args.C,
            class_weight=class_weight,
            seed=args.seed,
            n_splits=args.cv_splits,
        )
        
        

        shape_clf = make_binary_classifier(args.C, class_weight, args.seed)
        shape_clf.fit(train_mu, y_shape_train)

        shape_train_acc, shape_train_bal_acc, shape_train_macro_f1, shape_train_auc = (
            evaluate_binary_classifier(shape_clf, train_mu, y_shape_train)
        )
        shape_val_acc, shape_val_bal_acc, shape_val_macro_f1, shape_val_auc = (
            evaluate_binary_classifier(shape_clf, val_mu, y_shape_val)
        )
        shape_test_acc, shape_test_bal_acc, shape_test_macro_f1, shape_test_auc = (
            evaluate_binary_classifier(shape_clf, test_mu, y_shape_test)
        )

        ven_clf = make_binary_classifier(args.C, class_weight, args.seed)
        ven_clf.fit(train_mu, y_ven_train)

        ven_train_acc, ven_train_bal_acc, ven_train_macro_f1, ven_train_auc = (
            evaluate_binary_classifier(ven_clf, train_mu, y_ven_train)
        )
        ven_val_acc, ven_val_bal_acc, ven_val_macro_f1, ven_val_auc = (
            evaluate_binary_classifier(ven_clf, val_mu, y_ven_val)
        )
        ven_test_acc, ven_test_bal_acc, ven_test_macro_f1, ven_test_auc = (
            evaluate_binary_classifier(ven_clf, test_mu, y_ven_test)
        )

        block_info = read_metric_csv(os.path.join(block_dir, "block_info.csv"))
        best_info = read_metric_csv(os.path.join(block_dir, "best_model_summary.csv"))
        final_test_metrics = read_metric_csv(os.path.join(block_dir, "final_test_metrics.csv"))

        row = {
            
            "model_type": "island_cVAE_MLP",
            "condition": block_info.get("condition", "island"),
            "condition_dim": block_info.get("condition_dim", 3),
            
            
            "block_id": block_id,
            "block_name": block_name,

            "n_snps": block_info.get("n_snps", np.nan),
            "input_dim": block_info.get("input_dim", np.nan),
            "window_type": block_info.get("window_type", ""),

            "best_epoch": best_info.get("best_epoch", np.nan),
            "best_val_loss": best_info.get("best_val_loss", np.nan),

            "cvae_test_loss": final_test_metrics.get("loss", np.nan),
            "cvae_test_recon": final_test_metrics.get("recon", np.nan),
            "cvae_test_kl": final_test_metrics.get("kl", np.nan),

            "shape_train_acc": shape_train_acc,
            "shape_train_balanced_acc": shape_train_bal_acc,
            "shape_train_macro_f1": shape_train_macro_f1,
            "shape_train_auc": shape_train_auc,

            "shape_val_acc": shape_val_acc,
            "shape_val_balanced_acc": shape_val_bal_acc,
            "shape_val_macro_f1": shape_val_macro_f1,
            "shape_val_auc": shape_val_auc,

            "shape_test_acc": shape_test_acc,
            "shape_test_balanced_acc": shape_test_bal_acc,
            "shape_test_macro_f1": shape_test_macro_f1,
            "shape_test_auc": shape_test_auc,
            
            "shape_cv_acc_mean": shape_cv["cv_acc_mean"],
            "shape_cv_acc_std": shape_cv["cv_acc_std"],
            "shape_cv_balanced_acc_mean": shape_cv["cv_balanced_acc_mean"],
            "shape_cv_balanced_acc_std": shape_cv["cv_balanced_acc_std"],
            "shape_cv_macro_f1_mean": shape_cv["cv_macro_f1_mean"],
            "shape_cv_macro_f1_std": shape_cv["cv_macro_f1_std"],
            "shape_cv_auc_mean": shape_cv["cv_auc_mean"],
            "shape_cv_auc_std": shape_cv["cv_auc_std"],

            "venation_train_acc": ven_train_acc,
            "venation_train_balanced_acc": ven_train_bal_acc,
            "venation_train_macro_f1": ven_train_macro_f1,
            "venation_train_auc": ven_train_auc,

            "venation_val_acc": ven_val_acc,
            "venation_val_balanced_acc": ven_val_bal_acc,
            "venation_val_macro_f1": ven_val_macro_f1,
            "venation_val_auc": ven_val_auc,

            "venation_test_acc": ven_test_acc,
            "venation_test_balanced_acc": ven_test_bal_acc,
            "venation_test_macro_f1": ven_test_macro_f1,
            "venation_test_auc": ven_test_auc,
            
            "venation_cv_acc_mean": ven_cv["cv_acc_mean"],
            "venation_cv_acc_std": ven_cv["cv_acc_std"],
            "venation_cv_balanced_acc_mean": ven_cv["cv_balanced_acc_mean"],
            "venation_cv_balanced_acc_std": ven_cv["cv_balanced_acc_std"],
            "venation_cv_macro_f1_mean": ven_cv["cv_macro_f1_mean"],
            "venation_cv_macro_f1_std": ven_cv["cv_macro_f1_std"],
            "venation_cv_auc_mean": ven_cv["cv_auc_mean"],
            "venation_cv_auc_std": ven_cv["cv_auc_std"],
        }

        rows.append(row)

        print(
            f"{block_name}: "
            f"shape_test_auc={shape_test_auc:.3f}, "
            f"shape_cv_auc={shape_cv['cv_auc_mean']:.3f}+/-{shape_cv['cv_auc_std']:.3f}, "
            f"shape_cv_bal={shape_cv['cv_balanced_acc_mean']:.3f}+/-{shape_cv['cv_balanced_acc_std']:.3f} | "
            f"ven_test_auc={ven_test_auc:.3f}, "
            f"ven_cv_auc={ven_cv['cv_auc_mean']:.3f}+/-{ven_cv['cv_auc_std']:.3f}, "
            f"ven_cv_bal={ven_cv['cv_balanced_acc_mean']:.3f}+/-{ven_cv['cv_balanced_acc_std']:.3f}"
        )

    window_df = pd.DataFrame(rows)
    window_df.to_csv(out_window_csv, index=False)

    print("=" * 80)
    print("Saved island-cVAE window-level shape/venation LR results to:")
    print(out_window_csv)
    print("=" * 80)

    if len(window_df) == 0:
        print("No valid block results found.")
        return

    print("Top windows by shape test AUC:")
    print(window_df.sort_values("shape_test_auc", ascending=False).head(10))

    print("=" * 80)
    print("Top windows by venation test AUC:")
    print(window_df.sort_values("venation_test_auc", ascending=False).head(10))

    print("=" * 80)
    print("Top windows by shape balanced accuracy:")
    print(window_df.sort_values("shape_test_balanced_acc", ascending=False).head(10))

    print("=" * 80)
    print("Top windows by venation balanced accuracy:")
    print(window_df.sort_values("venation_test_balanced_acc", ascending=False).head(10))

    print("=" * 80)
    print("Top windows by shape CV AUC mean:")
    print(window_df.sort_values("shape_cv_auc_mean", ascending=False).head(10))

    print("=" * 80)
    print("Top windows by venation CV AUC mean:")
    print(window_df.sort_values("venation_cv_auc_mean", ascending=False).head(10))

    print("=" * 80)
    print("Top windows by shape CV balanced accuracy mean:")
    print(window_df.sort_values("shape_cv_balanced_acc_mean", ascending=False).head(10))

    print("=" * 80)
    print("Top windows by venation CV balanced accuracy mean:")
    print(window_df.sort_values("venation_cv_balanced_acc_mean", ascending=False).head(10))

if __name__ == "__main__":
    main()