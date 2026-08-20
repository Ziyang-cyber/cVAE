#!/usr/bin/env python3

"""Train an island-conditioned MLP-cVAE for one LD-informed window.


* x_train.zarr remains the training set.
* x_test.zarr is split 50/50 into validation and final test sets.

Island is derived from the population column and supplied as a three-class
one-hot condition to both the encoder and decoder.
"""

import argparse
import os
import pickle
import random
from dataclasses import asdict, dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


# Fixed class order across every scaffold and LD window.
ISLAND_NAMES = ("Hawaii/Hilo", "Kauai", "Oahu")
ISLAND_TO_INDEX = {
    island: index
    for index, island in enumerate(ISLAND_NAMES)
}


@dataclass
class Config:
    base_dir: str = "/mnt/shared/scratch/zzhang/hawaii_300"
    out_dir: str = (
        "/mnt/shared/scratch/zzhang/hawaii_300/"
        "scaffold_1/out_scaffold1_morph_geography"
    )
    ld_block_pkl: str = (
        "/mnt/shared/scratch/zzhang/hawaii_300/"
        "scaffold_1/scaffold_1_merged_ld_blocks.pkl"
    )
    save_dir: str = (
        "/mnt/shared/scratch/zzhang/hawaii_300/scaffold_1/"
        "outputs_mlpcvae_scaffold1_conditionisland_"
        "beta100_warmup50_allblocks_test"
    )

    block_id: int = 0
    use_ext_window: bool = True

    latent_dim: int = 16
    hidden_dims: tuple = (512, 128)
    dropout: float = 0.1
    condition_dim: int = len(ISLAND_NAMES)

    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 200
    beta: float = 100.0
    beta_warmup_epochs: int = 50
    seed: int = 1024
    final_test_size_from_original_test: float = 0.5

    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def format_number_label(value):
    return f"{value:g}".replace(".", "p").replace("-", "m")


def population_to_island(population):
    """Map the population labels used in this dataset to three islands."""

    population = str(population).strip()

    if population.startswith(("Hilo", "Hawaii")):
        return "Hawaii/Hilo"
    if population.startswith("Kauai"):
        return "Kauai"
    if population.startswith("Oahu"):
        return "Oahu"

    raise ValueError(f"Cannot derive island from population: {population}")


def encode_islands(island_labels):
    """Return fixed integer indices and three-dimensional one-hot vectors."""

    indices = np.asarray(
        [ISLAND_TO_INDEX[label] for label in island_labels],
        dtype=np.int64,
    )
    one_hot = np.eye(len(ISLAND_NAMES), dtype=np.float32)[indices]
    return indices, one_hot


class ConditionalGenotypeDataset(Dataset):
    def __init__(self, x_array, condition_array):
        self.x = torch.from_numpy(x_array.astype(np.float32, copy=False))
        self.condition = torch.from_numpy(
            condition_array.astype(np.float32, copy=False)
        )

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        return self.x[index], self.condition[index]


class LDWindowDataModule:
    """Load one LD window and perform train/val/test split."""

    def __init__(self, cfg):
        self.cfg = cfg

    def setup(self):
        x_train_zarr = zarr.open(
            os.path.join(self.cfg.out_dir, "x_train.zarr"),
            mode="r",
        )
        x_holdout_zarr = zarr.open(
            os.path.join(self.cfg.out_dir, "x_test.zarr"),
            mode="r",
        )

        self.y_train = np.asarray(
            load_pickle(os.path.join(self.cfg.out_dir, "y_train.pkl")),
            dtype=int,
        )
        y_holdout = np.asarray(
            load_pickle(os.path.join(self.cfg.out_dir, "y_test.pkl")),
            dtype=int,
        )

        train_metadata = pd.read_pickle(
            os.path.join(self.cfg.out_dir, "train_metadata.pkl")
        ).reset_index(drop=True)
        holdout_metadata = pd.read_pickle(
            os.path.join(self.cfg.out_dir, "test_metadata.pkl")
        ).reset_index(drop=True)

        # These compact checks protect the sample alignment on which the
        # conditional model depends.
        if not (
            x_train_zarr.shape[0]
            == len(self.y_train)
            == len(train_metadata)
        ):
            raise ValueError("Training genotype/label/metadata lengths differ.")
        if not (
            x_holdout_zarr.shape[0]
            == len(y_holdout)
            == len(holdout_metadata)
        ):
            raise ValueError("Holdout genotype/label/metadata lengths differ.")

        train_metadata = train_metadata.copy()
        holdout_metadata = holdout_metadata.copy()
        train_metadata["island"] = train_metadata["population"].map(
            population_to_island
        )
        holdout_metadata["island"] = holdout_metadata["population"].map(
            population_to_island
        )

        ld_object = load_pickle(self.cfg.ld_block_pkl)
        block = ld_object["merged_blocks"].iloc[self.cfg.block_id]

        if self.cfg.use_ext_window:
            start = int(block["ext_start_idx_full"])
            end = int(block["ext_end_idx_full"])
            n_snps = int(block["ext_n_snps"])
            window_type = "extended"
        else:
            start = int(block["core_start_idx_full"])
            end = int(block["core_end_idx_full"])
            n_snps = int(block["core_n_snps"])
            window_type = "core"

        self.x_train = np.asarray(
            x_train_zarr[:, start : end + 1, :],
            dtype=np.float32,
        ).reshape(x_train_zarr.shape[0], -1)

        x_holdout = np.asarray(
            x_holdout_zarr[:, start : end + 1, :],
            dtype=np.float32,
        ).reshape(x_holdout_zarr.shape[0], -1)

        holdout_indices = np.arange(len(y_holdout))
        self.val_indices, self.test_indices = train_test_split(
            holdout_indices,
            test_size=self.cfg.final_test_size_from_original_test,
            random_state=self.cfg.seed,
            stratify=y_holdout,
        )

        self.x_val = x_holdout[self.val_indices]
        self.x_test = x_holdout[self.test_indices]
        self.y_val = y_holdout[self.val_indices]
        self.y_test = y_holdout[self.test_indices]

        self.train_metadata = train_metadata.reset_index(drop=True)
        self.val_metadata = holdout_metadata.iloc[
            self.val_indices
        ].reset_index(drop=True)
        self.test_metadata = holdout_metadata.iloc[
            self.test_indices
        ].reset_index(drop=True)

        self.input_dim = self.x_train.shape[1]

        for split_name in ("train", "val", "test"):
            metadata = getattr(self, f"{split_name}_metadata")

            setattr(
                self,
                f"population_{split_name}",
                metadata["population"].astype(str).to_numpy(),
            )
            setattr(
                self,
                f"region_{split_name}",
                metadata["region"].astype(str).to_numpy(),
            )
            setattr(
                self,
                f"island_{split_name}",
                metadata["island"].astype(str).to_numpy(),
            )
            setattr(
                self,
                f"sample_ids_{split_name}",
                metadata["sample"].astype(str).to_numpy(),
            )

            indices, one_hot = encode_islands(
                getattr(self, f"island_{split_name}")
            )
            setattr(self, f"island_index_{split_name}", indices)
            setattr(self, f"condition_{split_name}", one_hot)

        self.block_info = {
            "block_id": self.cfg.block_id,
            "window_type": window_type,
            "start": start,
            "end": end,
            "n_snps": n_snps,
            "input_dim": self.input_dim,
            "condition": "island",
            "condition_dim": self.cfg.condition_dim,
            "latent_dim": self.cfg.latent_dim,
            "train_samples": len(self.x_train),
            "val_samples": len(self.x_val),
            "test_samples": len(self.x_test),
        }

        print("=" * 80)
        print(
            f"Block {self.cfg.block_id} | {window_type} window | "
            f"SNPs {start}:{end} (n={n_snps})"
        )
        print(
            f"Shapes: train={self.x_train.shape}, "
            f"val={self.x_val.shape}, test={self.x_test.shape}"
        )
        for split_name in ("train", "val", "test"):
            labels = getattr(self, f"island_{split_name}")
            counts = pd.Series(labels).value_counts().reindex(
                ISLAND_NAMES, fill_value=0
            )
            print(f"\n{split_name.capitalize()} island distribution:")
            print(counts.to_string())
        print("=" * 80)

    def _loader(self, split_name, shuffle):
        dataset = ConditionalGenotypeDataset(
            getattr(self, f"x_{split_name}"),
            getattr(self, f"condition_{split_name}"),
        )
        return DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            num_workers=self.cfg.num_workers,
            drop_last=False,
        )

    def train_dataloader(self):
        return self._loader("train", shuffle=True)

    def val_dataloader(self):
        return self._loader("val", shuffle=False)

    def test_dataloader(self):
        return self._loader("test", shuffle=False)


class MLPConditionalVAE(nn.Module):
    """cVAE with q(z|x,island), p(x|z,island), and p(z)=N(0,I)."""

    def __init__(
        self,
        input_dim,
        condition_dim=3,
        hidden_dims=(512, 128),
        latent_dim=16,
        dropout=0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.latent_dim = latent_dim

        encoder_layers = []
        previous_dim = input_dim + condition_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            previous_dim = hidden_dim

        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        decoder_layers = []
        previous_dim = latent_dim + condition_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            previous_dim = hidden_dim

        decoder_layers.append(nn.Linear(previous_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x, condition):
        hidden = self.encoder(torch.cat([x, condition], dim=1))
        return self.fc_mu(hidden), self.fc_logvar(hidden)

    @staticmethod
    def reparameterize(mu, logvar):
        standard_deviation = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(standard_deviation)
        return mu + epsilon * standard_deviation

    def decode(self, z, condition):
        return self.decoder(torch.cat([z, condition], dim=1))

    def forward(self, x, condition):
        mu, logvar = self.encode(x, condition)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z, condition)
        return logits, mu, logvar


def get_beta(epoch, beta_final, warmup_epochs):
    if warmup_epochs <= 0:
        return beta_final
    return beta_final * min(1.0, epoch / warmup_epochs)


def cvae_loss(logits, x, mu, logvar, beta):

    batch_size = x.size(0)
    reconstruction_loss = F.binary_cross_entropy_with_logits(
        logits,
        x,
        reduction="sum",
    ) / batch_size

    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    ) / batch_size

    return (
        reconstruction_loss + beta * kl_loss,
        reconstruction_loss,
        kl_loss,
    )


class CVAETrainer:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.model.to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        self.history = []
        self.best_val_loss = float("inf")
        self.best_epoch = None
        self.best_state_dict = None

    def train_one_epoch(self, loader, epoch):
        self.model.train()
        totals = np.zeros(3, dtype=float)
        beta = get_beta(
            epoch,
            self.cfg.beta,
            self.cfg.beta_warmup_epochs,
        )

        for x, condition in loader:
            x = x.to(self.device)
            condition = condition.to(self.device)

            logits, mu, logvar = self.model(x, condition)
            loss, reconstruction, kl = cvae_loss(
                logits,
                x,
                mu,
                logvar,
                beta,
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            totals += [loss.item(), reconstruction.item(), kl.item()]

        totals /= len(loader)
        return {"loss": totals[0], "recon": totals[1], "kl": totals[2]}

    @torch.no_grad()
    def evaluate(self, loader, epoch=None):
        self.model.eval()
        totals = np.zeros(3, dtype=float)
        beta = self.cfg.beta if epoch is None else get_beta(
            epoch,
            self.cfg.beta,
            self.cfg.beta_warmup_epochs,
        )

        for x, condition in loader:
            x = x.to(self.device)
            condition = condition.to(self.device)

            # Match the original deterministic evaluation: reconstruct from mu.
            mu, logvar = self.model.encode(x, condition)
            logits = self.model.decode(mu, condition)
            loss, reconstruction, kl = cvae_loss(
                logits,
                x,
                mu,
                logvar,
                beta,
            )
            totals += [loss.item(), reconstruction.item(), kl.item()]

        totals /= len(loader)
        return {"loss": totals[0], "recon": totals[1], "kl": totals[2]}

    def fit(self, train_loader, val_loader):
        print(f"Training island-cVAE on {self.device}")
        print(
            "Trainable parameters: "
            f"{sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}"
        )

        for epoch in range(1, self.cfg.max_epochs + 1):
            beta = get_beta(
                epoch,
                self.cfg.beta,
                self.cfg.beta_warmup_epochs,
            )
            train_metrics = self.train_one_epoch(train_loader, epoch)
            val_metrics = self.evaluate(val_loader, epoch)

            row = {
                "epoch": epoch,
                "beta": beta,
                "train_loss": train_metrics["loss"],
                "train_recon": train_metrics["recon"],
                "train_kl": train_metrics["kl"],
                "val_loss": val_metrics["loss"],
                "val_recon": val_metrics["recon"],
                "val_kl": val_metrics["kl"],
            }
            self.history.append(row)

            if row["val_loss"] < self.best_val_loss:
                self.best_val_loss = row["val_loss"]
                self.best_epoch = epoch
                # Keep the best checkpoint on CPU so it does not duplicate the
                # large first/last MLP layers in GPU memory.
                self.best_state_dict = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in self.model.state_dict().items()
                }

            print(
                f"Epoch {epoch:03d} | beta={beta:.6g} | "
                f"train={row['train_loss']:.2f} "
                f"(recon={row['train_recon']:.2f}, kl={row['train_kl']:.2f}) | "
                f"val={row['val_loss']:.2f} "
                f"(recon={row['val_recon']:.2f}, kl={row['val_kl']:.2f}) | "
                f"best={self.best_epoch}"
            )

    def restore_best_model(self):
        self.model.load_state_dict(self.best_state_dict)
        self.model.to(self.device)
        print(
            f"Restored epoch {self.best_epoch} "
            f"(validation loss={self.best_val_loss:.4f})"
        )

    @torch.no_grad()
    def encode_dataset(self, x_array, condition_array, batch_size=64):
        self.model.eval()
        loader = DataLoader(
            ConditionalGenotypeDataset(x_array, condition_array),
            batch_size=batch_size,
            shuffle=False,
        )

        z_values = []
        mu_values = []
        logvar_values = []

        for x, condition in loader:
            x = x.to(self.device)
            condition = condition.to(self.device)
            mu, logvar = self.model.encode(x, condition)
            z = self.model.reparameterize(mu, logvar)

            z_values.append(z.cpu().numpy())
            mu_values.append(mu.cpu().numpy())
            logvar_values.append(logvar.cpu().numpy())

        return (
            np.concatenate(z_values),
            np.concatenate(mu_values),
            np.concatenate(logvar_values),
        )


def plot_training_curves(history, block_save_dir):
    log = pd.DataFrame(history)
    plot_dir = os.path.join(block_save_dir, "plots")
    ensure_dir(plot_dir)

    plot_specs = (
        ("loss", "cVAE total loss", "total_loss.png"),
        ("recon", "Reconstruction loss", "reconstruction_loss.png"),
        ("kl", "KL loss", "kl_loss.png"),
    )

    for metric, ylabel, filename in plot_specs:
        plt.figure(figsize=(8, 5))
        plt.plot(log["epoch"], log[f"train_{metric}"], label="train")
        plt.plot(log["epoch"], log[f"val_{metric}"], label="validation")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"Island-conditioned {ylabel}")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, filename), dpi=300)
        plt.close()


def save_numpy_outputs(data, latent_outputs, block_save_dir):
    train_latent, val_latent, test_latent = latent_outputs
    arrays = {
        "train_z.npy": train_latent[0],
        "val_z.npy": val_latent[0],
        "test_z.npy": test_latent[0],
        "train_mu.npy": train_latent[1],
        "val_mu.npy": val_latent[1],
        "test_mu.npy": test_latent[1],
        "train_logvar.npy": train_latent[2],
        "val_logvar.npy": val_latent[2],
        "test_logvar.npy": test_latent[2],
        "y_train.npy": data.y_train,
        "y_val.npy": data.y_val,
        "y_test.npy": data.y_test,
        "holdout_val_indices.npy": data.val_indices,
        "holdout_test_indices.npy": data.test_indices,
    }

    for split_name in ("train", "val", "test"):
        arrays[f"population_{split_name}.npy"] = getattr(
            data, f"population_{split_name}"
        )
        arrays[f"region_{split_name}.npy"] = getattr(
            data, f"region_{split_name}"
        )
        arrays[f"island_{split_name}.npy"] = getattr(
            data, f"island_{split_name}"
        )
        arrays[f"island_index_{split_name}.npy"] = getattr(
            data, f"island_index_{split_name}"
        )
        arrays[f"sample_ids_{split_name}.npy"] = getattr(
            data, f"sample_ids_{split_name}"
        )

    for filename, values in arrays.items():
        np.save(os.path.join(block_save_dir, filename), values)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an island-conditioned MLP-cVAE for one LD window."
    )
    parser.add_argument("--scaffold", type=int, default=None)
    parser.add_argument(
        "--base_dir",
        default="/mnt/shared/scratch/zzhang/hawaii_300",
    )
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--ld_block_pkl", default=None)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--block_id", type=int, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--latent_dim", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--beta_warmup_epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--final_test_size", type=float, default=None)

    window_group = parser.add_mutually_exclusive_group()
    window_group.add_argument("--use_ext_window", action="store_true")
    window_group.add_argument("--use_core_window", action="store_true")
    return parser.parse_args()


def build_config(args):
    cfg = Config()
    cfg.base_dir = args.base_dir

    for argument_name, config_name in (
        ("block_id", "block_id"),
        ("max_epochs", "max_epochs"),
        ("latent_dim", "latent_dim"),
        ("beta", "beta"),
        ("beta_warmup_epochs", "beta_warmup_epochs"),
        ("seed", "seed"),
        ("final_test_size", "final_test_size_from_original_test"),
    ):
        value = getattr(args, argument_name)
        if value is not None:
            setattr(cfg, config_name, value)

    if args.use_ext_window:
        cfg.use_ext_window = True
    if args.use_core_window:
        cfg.use_ext_window = False

    if args.scaffold is not None:
        if not 1 <= args.scaffold <= 14:
            raise ValueError("--scaffold must be between 1 and 14.")

        scaffold_dir = os.path.join(
            cfg.base_dir,
            f"scaffold_{args.scaffold}",
        )
        cfg.out_dir = os.path.join(
            scaffold_dir,
            f"out_scaffold{args.scaffold}_morph_geography",
        )
        cfg.ld_block_pkl = os.path.join(
            scaffold_dir,
            f"scaffold_{args.scaffold}_merged_ld_blocks.pkl",
        )
        cfg.save_dir = os.path.join(
            scaffold_dir,
            (
                f"outputs_mlpcvae_scaffold{args.scaffold}_"
                f"conditionisland_beta{format_number_label(cfg.beta)}_"
                f"warmup{cfg.beta_warmup_epochs}_allblocks_test"
            ),
        )

    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.ld_block_pkl is not None:
        cfg.ld_block_pkl = args.ld_block_pkl
    if args.save_dir is not None:
        cfg.save_dir = args.save_dir

    return cfg


def main(cfg):
    set_seed(cfg.seed)

    print("=" * 80)
    print("Island-conditioned MLP-cVAE")
    print(f"Input directory: {cfg.out_dir}")
    print(f"LD blocks:       {cfg.ld_block_pkl}")
    print(f"Save directory:  {cfg.save_dir}")
    print(f"Block ID:        {cfg.block_id}")
    print(f"Seed:            {cfg.seed}")
    print(f"Latent dim:      {cfg.latent_dim}")
    print(f"Beta/warm-up:    {cfg.beta}/{cfg.beta_warmup_epochs}")
    print(f"Epochs:          {cfg.max_epochs}")
    print(f"Device:          {cfg.device}")
    print("=" * 80)

    data = LDWindowDataModule(cfg)
    data.setup()

    model = MLPConditionalVAE(
        input_dim=data.input_dim,
        condition_dim=cfg.condition_dim,
        hidden_dims=cfg.hidden_dims,
        latent_dim=cfg.latent_dim,
        dropout=cfg.dropout,
    )
    trainer = CVAETrainer(model, cfg)

    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()
    test_loader = data.test_dataloader()
    trainer.fit(train_loader, val_loader)

    block_save_dir = os.path.join(
        cfg.save_dir,
        f"block_{cfg.block_id:03d}",
    )
    ensure_dir(block_save_dir)

    checkpoint_common = {
        "config": asdict(cfg),
        "block_info": data.block_info,
        "input_dim": data.input_dim,
        "condition_name": "island",
        "condition_classes": list(ISLAND_NAMES),
        "condition_to_index": ISLAND_TO_INDEX,
    }

    # Save the model at the final training epoch, matching the old workflow.
    torch.save(
        {
            **checkpoint_common,
            "model_state_dict": model.state_dict(),
        },
        os.path.join(block_save_dir, "final_model.pt"),
    )

    trainer.restore_best_model()
    final_test_metrics = trainer.evaluate(test_loader)

    latent_outputs = []
    for split_name in ("train", "val", "test"):
        latent_outputs.append(
            trainer.encode_dataset(
                getattr(data, f"x_{split_name}"),
                getattr(data, f"condition_{split_name}"),
                batch_size=cfg.batch_size,
            )
        )

    save_numpy_outputs(
        data,
        latent_outputs,
        block_save_dir,
    )

    for split_name in ("train", "val", "test"):
        getattr(data, f"{split_name}_metadata").to_csv(
            os.path.join(block_save_dir, f"{split_name}_metadata.csv"),
            index=False,
        )

    pd.DataFrame(
        {
            "island": ISLAND_NAMES,
            "island_index": range(len(ISLAND_NAMES)),
        }
    ).to_csv(
        os.path.join(block_save_dir, "island_class_mapping.csv"),
        index=False,
    )

    torch.save(
        {
            **checkpoint_common,
            "model_state_dict": model.state_dict(),
            "best_epoch": trainer.best_epoch,
            "best_val_loss": trainer.best_val_loss,
            "final_test_metrics": final_test_metrics,
        },
        os.path.join(block_save_dir, "best_model.pt"),
    )

    pd.DataFrame(trainer.history).to_csv(
        os.path.join(block_save_dir, "training_log.csv"),
        index=False,
    )
    pd.Series(data.block_info).to_csv(
        os.path.join(block_save_dir, "block_info.csv")
    )
    pd.Series(
        {
            "best_epoch": trainer.best_epoch,
            "best_val_loss": trainer.best_val_loss,
        }
    ).to_csv(os.path.join(block_save_dir, "best_model_summary.csv"))
    pd.Series(final_test_metrics).to_csv(
        os.path.join(block_save_dir, "final_test_metrics.csv")
    )
    plot_training_curves(trainer.history, block_save_dir)

    print("=" * 80)
    print(f"Saved: {block_save_dir}")
    print(f"Best epoch: {trainer.best_epoch}")
    print(f"Final test metrics: {final_test_metrics}")
    print(
        "Latent shapes: "
        f"train={latent_outputs[0][1].shape}, "
        f"val={latent_outputs[1][1].shape}, "
        f"test={latent_outputs[2][1].shape}"
    )
    print("=" * 80)


if __name__ == "__main__":
    main(build_config(parse_args()))