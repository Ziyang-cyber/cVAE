#!/usr/bin/env python3

import os
import pickle
import argparse

import numpy as np
import pandas as pd
import zarr

from cyvcf2 import VCF
from sklearn.model_selection import train_test_split


def load_panel(panel_path):
    """Load phenotype and geography information."""
    panel = pd.read_csv(
        panel_path,
        sep=r"\s+",
        engine="python",
        dtype={
            "sample": str,
            "population": str,
            "region": str,
        },
    )

    panel.columns = [column.strip() for column in panel.columns]

    required = {
        "sample",
        "morph",
        "shape",
        "venation",
        "population",
        "region",
    }
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"Panel is missing columns: {sorted(missing)}")

    for column in ["sample", "population", "region"]:
        panel[column] = panel[column].astype(str).str.strip()

    return panel


def prepare_panel_with_vcf_indices(panel, vcf_path, label_col):
    """Match panel samples to their column indices in the VCF."""
    vcf = VCF(vcf_path)
    vcf_index = {
        sample: index
        for index, sample in enumerate(vcf.samples)
    }

    keep = panel.copy()
    keep["vcf_index"] = keep["sample"].map(vcf_index)

    before = len(keep)
    keep = keep.dropna(subset=["vcf_index"]).copy()
    keep["vcf_index"] = keep["vcf_index"].astype(int)
    keep[label_col] = keep[label_col].astype(int)

    print(f"Panel samples: {before}")
    print(f"Matched VCF samples: {len(keep)}")
    print(f"VCF samples: {len(vcf.samples)}")
    print("Label distribution:")
    print(keep[label_col].value_counts().sort_index())

    return keep


def stream_vcf_to_zarr(
    vcf_path,
    train_idx,
    test_idx,
    out_dir,
    chunk_size=10000,
):
    """
    Convert biallelic SNP genotypes to two-channel Zarr arrays.

    0/0 -> [0, 1]
    0/1 -> [1, 1]
    1/1 -> [1, 0]
    missing -> [0, 0]
    """
    print("[Pass 1] Counting biallelic SNPs...")

    positions = []
    chroms = []

    for variant in VCF(vcf_path):
        if variant.is_snp and len(variant.ALT) == 1:
            chroms.append(variant.CHROM)
            positions.append(int(variant.POS))

    n_snps = len(positions)
    if n_snps == 0:
        raise ValueError("No biallelic SNPs found in the VCF.")

    print(f"Biallelic SNPs: {n_snps:,}")

    x_train = zarr.open(
        os.path.join(out_dir, "x_train.zarr"),
        mode="w",
        shape=(len(train_idx), n_snps, 2),
        chunks=(len(train_idx), chunk_size, 2),
        dtype=np.int8,
    )

    x_test = zarr.open(
        os.path.join(out_dir, "x_test.zarr"),
        mode="w",
        shape=(len(test_idx), n_snps, 2),
        chunks=(len(test_idx), chunk_size, 2),
        dtype=np.int8,
    )

    train_buffer = np.zeros(
        (len(train_idx), chunk_size, 2),
        dtype=np.int8,
    )
    test_buffer = np.zeros(
        (len(test_idx), chunk_size, 2),
        dtype=np.int8,
    )

    print("[Pass 2] Writing genotype chunks...")

    snp_written = 0
    buffer_index = 0

    for variant in VCF(vcf_path):
        if not (variant.is_snp and len(variant.ALT) == 1):
            continue

        raw_genotypes = variant.genotypes
        genotypes = np.empty((len(raw_genotypes), 2), dtype=np.int16)

        for index, genotype in enumerate(raw_genotypes):
            if len(genotype) >= 2:
                genotypes[index] = genotype[:2]
            else:
                genotypes[index] = -1

        for sample_indices, buffer in [
            (train_idx, train_buffer),
            (test_idx, test_buffer),
        ]:
            selected = genotypes[sample_indices]
            allele_1 = selected[:, 0]
            allele_2 = selected[:, 1]
            missing = (allele_1 < 0) | (allele_2 < 0)
            dosage = allele_1 + allele_2

            homozygous_ref = ~missing & (dosage == 0)
            heterozygous = ~missing & (dosage == 1)
            homozygous_alt = ~missing & (dosage == 2)

            buffer[homozygous_ref, buffer_index, 1] = 1
            buffer[heterozygous, buffer_index, 0] = 1
            buffer[heterozygous, buffer_index, 1] = 1
            buffer[homozygous_alt, buffer_index, 0] = 1

        buffer_index += 1

        if buffer_index == chunk_size:
            end = snp_written + chunk_size
            x_train[:, snp_written:end, :] = train_buffer
            x_test[:, snp_written:end, :] = test_buffer

            snp_written = end
            buffer_index = 0
            train_buffer.fill(0)
            test_buffer.fill(0)

            print(f"Written {snp_written:,}/{n_snps:,} SNPs")

    if buffer_index > 0:
        end = snp_written + buffer_index
        x_train[:, snp_written:end, :] = train_buffer[:, :buffer_index, :]
        x_test[:, snp_written:end, :] = test_buffer[:, :buffer_index, :]
        snp_written = end

        print(f"Written {snp_written:,}/{n_snps:,} SNPs")

    return chroms, positions


def main(
    vcf_path,
    panel_path,
    out_dir,
    label_col="morph",
    test_size=0.3,
    seed=1024,
    chunk_size=10000,
):
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 80)
    print("VCF to two-channel Zarr with geography")
    print(f"VCF: {vcf_path}")
    print(f"Panel: {panel_path}")
    print(f"Output: {out_dir}")
    print(f"Split label: {label_col}")
    print(f"Test size: {test_size}")
    print(f"Seed: {seed}")
    print("=" * 80)

    panel = load_panel(panel_path)
    keep = prepare_panel_with_vcf_indices(
        panel,
        vcf_path,
        label_col,
    )

    train_df, test_df = train_test_split(
        keep,
        test_size=test_size,
        random_state=seed,
        stratify=keep[label_col],
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_idx = train_df["vcf_index"].to_numpy(dtype=int)
    test_idx = test_df["vcf_index"].to_numpy(dtype=int)

    y_train = train_df[label_col].to_numpy(dtype=np.int64)
    y_test = test_df[label_col].to_numpy(dtype=np.int64)

    population_train = train_df["population"].to_numpy(dtype=str)
    population_test = test_df["population"].to_numpy(dtype=str)
    region_train = train_df["region"].to_numpy(dtype=str)
    region_test = test_df["region"].to_numpy(dtype=str)

    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    print("Train population distribution:")
    print(pd.Series(population_train).value_counts().sort_index())
    print("Test population distribution:")
    print(pd.Series(population_test).value_counts().sort_index())

    chroms, positions = stream_vcf_to_zarr(
        vcf_path,
        train_idx,
        test_idx,
        out_dir,
        chunk_size,
    )

    train_metadata = train_df.drop(columns="vcf_index")
    test_metadata = test_df.drop(columns="vcf_index")

    train_sample_ids = train_df["sample"].tolist()
    test_sample_ids = test_df["sample"].tolist()

    outputs = {
        "y_train.pkl": y_train,
        "y_test.pkl": y_test,
        "train_metadata.pkl": train_metadata,
        "test_metadata.pkl": test_metadata,
        "population_train.pkl": population_train,
        "population_test.pkl": population_test,
        "region_train.pkl": region_train,
        "region_test.pkl": region_test,
        "train_sample_ids.pkl": train_sample_ids,
        "test_sample_ids.pkl": test_sample_ids,
        "sample_ids.pkl": train_sample_ids + test_sample_ids,
        "positions.pkl": positions,
        "chroms.pkl": chroms,
        "panel_subset.pkl": keep,
    }

    for filename, value in outputs.items():
        pd.to_pickle(value, os.path.join(out_dir, filename))

    split_summary = {
        "vcf_path": vcf_path,
        "panel_path": panel_path,
        "label_col": label_col,
        "n_matched_samples": len(keep),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_snps": len(positions),
        "test_size": test_size,
        "seed": seed,
        "chunk_size": chunk_size,
        "n_populations": keep["population"].nunique(),
        "n_regions": keep["region"].nunique(),
        "encoding": "two-channel [ALT presence, REF presence]",
    }

    with open(
        os.path.join(out_dir, "split_summary.pkl"),
        "wb",
    ) as file:
        pickle.dump(split_summary, file)

    pd.Series(split_summary).to_csv(
        os.path.join(out_dir, "split_summary.csv")
    )

    print("=" * 80)
    print(f"Finished. Outputs saved to: {out_dir}")
    print("=" * 80)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert cricket VCF to Zarr with geography labels."
    )

    parser.add_argument("--scaffold", type=int, required=True)
    parser.add_argument(
        "--base_dir",
        type=str,
        default="/mnt/shared/scratch/zzhang/hawaii_300",
    )
    parser.add_argument("--vcf_path", type=str, default=None)
    parser.add_argument("--panel_path", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument(
        "--label_col",
        type=str,
        default="morph",
        choices=["morph", "shape", "venation"],
    )
    parser.add_argument("--test_size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--chunk_size", type=int, default=10000)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    scaffold_dir = os.path.join(
        args.base_dir,
        f"scaffold_{args.scaffold}",
    )

    vcf_path = args.vcf_path or os.path.join(
        scaffold_dir,
        f"Hawaii_scaffold{args.scaffold}.vcf.gz",
    )

    panel_path = args.panel_path or os.path.join(
        args.base_dir,
        "cricket_geography.panel",
    )

    out_dir = args.out_dir or os.path.join(
        scaffold_dir,
        f"out_scaffold{args.scaffold}_{args.label_col}_geography",
    )

    main(
        vcf_path=vcf_path,
        panel_path=panel_path,
        out_dir=out_dir,
        label_col=args.label_col,
        test_size=args.test_size,
        seed=args.seed,
        chunk_size=args.chunk_size,
    )