#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train PGMGAT on any preprocessed tensor bundle (same protocol as root ``ALFA-train_mg_gat_bilstm.py``)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_BUNDLE = Path(__file__).resolve().parent
if str(_BUNDLE) not in sys.path:
    sys.path.insert(0, str(_BUNDLE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from model import PGMGAT

from pg_mgat_core import (
    aggregate_scores,
    blend_phase_thresholds,
    build_three_graphs,
    compute_phase_conditioned_stats,
    compute_phase_thresholds,
    phase_normalize_residual,
    segmented_ewma,
    set_seed,
)

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def resolve_torch_device(spec: str) -> torch.device:
    choice = (spec or "auto").lower().strip()
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device=cuda requested but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build or use --device auto|cpu."
            )
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown --device {spec!r} (use auto, cuda, or cpu)")


class PGMGATTrainer:
    def __init__(self, config: Dict):
        self.config = config
        self.device = resolve_torch_device(str(config.get("device", "auto")))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(config["output_dir"]) / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.train_history = {"epoch": [], "train_loss": [], "val_loss": [], "learning_rate": []}

    def load_data(self) -> None:
        data_dir = Path(self.config["data_dir"])
        with open(data_dir / "feature_columns.json", "r", encoding="utf-8") as handle:
            self.feature_columns = json.load(handle)

        self.train_sequences = np.load(data_dir / "train_sequences.npy")
        self.train_targets = np.load(data_dir / "train_targets.npy")
        self.train_phase_priors = np.load(data_dir / "train_phase_priors.npy")

        self.val_sequences = np.load(data_dir / "val_sequences.npy")
        self.val_targets = np.load(data_dir / "val_targets.npy")
        self.val_labels = np.load(data_dir / "val_labels.npy")
        self.val_phase_priors = np.load(data_dir / "val_phase_priors.npy")
        self.val_phase_targets = np.load(data_dir / "val_phase_targets.npy")
        self.val_target_times = np.load(data_dir / "val_target_times.npy")

        # Backward compatibility: some datasets store sequences as [N, L, F].
        # Convert to [N, Lg, Lw, F] with Lg=1 so model code remains unified.
        if self.train_sequences.ndim == 3:
            self.train_sequences = self.train_sequences[:, None, :, :]
        if self.val_sequences.ndim == 3:
            self.val_sequences = self.val_sequences[:, None, :, :]
        if not self.config.get("use_phase", True):
            # Ablation: remove phase guidance by replacing priors/targets with uniform weights.
            self.train_phase_priors = np.full_like(self.train_phase_priors, 1.0 / self.train_phase_priors.shape[-1])
            self.val_phase_priors = np.full_like(self.val_phase_priors, 1.0 / self.val_phase_priors.shape[-1])
            self.val_phase_targets = np.full_like(self.val_phase_targets, 1.0 / self.val_phase_targets.shape[-1])

        self.num_features = self.train_sequences.shape[-1]
        self.graph_seq_len = self.train_sequences.shape[1]
        self.window_size = self.train_sequences.shape[2]

        train_flat = self.train_sequences.reshape(-1, self.num_features)
        self.graphs = tuple(
            (edge_index.to(self.device), edge_weight.to(self.device))
            for edge_index, edge_weight in build_three_graphs(
                train_flat,
                topk=self.config["topk"],
                use_abs_corr=self.config["use_abs_corr"],
                metric_sample_cap=self.config["metric_sample_cap"],
            )
        )

        train_dataset = TensorDataset(
            torch.from_numpy(self.train_sequences).float(),
            torch.from_numpy(self.train_phase_priors).float(),
            torch.from_numpy(self.train_targets).float(),
        )
        val_dataset = TensorDataset(
            torch.from_numpy(self.val_sequences).float(),
            torch.from_numpy(self.val_phase_priors).float(),
            torch.from_numpy(self.val_targets).float(),
        )

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config["batch_size"],
            shuffle=True,
            drop_last=False,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config["batch_size"],
            shuffle=False,
        )

        print(f"[INFO] device          : {self.device}")
        print(f"[INFO] train_sequences : {self.train_sequences.shape}")
        print(f"[INFO] train_targets   : {self.train_targets.shape}")
        print(f"[INFO] val_sequences   : {self.val_sequences.shape}")
        print(f"[INFO] val_targets     : {self.val_targets.shape}")
        print(f"[INFO] num_features    : {self.num_features}")
        print(f"[INFO] window_size     : {self.window_size}")
        print(f"[INFO] graph_seq_len   : {self.graph_seq_len}")
        print(f"[INFO] output_dir      : {self.output_dir}")

    def build_model(self) -> None:
        self.model = PGMGAT(
            num_nodes=self.num_features,
            window_size=self.window_size,
            phase_dim=3,
            node_emb_dim=self.config["node_emb_dim"],
            gat_heads=self.config["gat_heads"],
            gat_dropout=self.config["gat_dropout"],
            tcn_hidden=self.config["tcn_hidden"],
            tcn_levels=self.config["tcn_levels"],
            tcn_kernel_size=self.config["tcn_kernel_size"],
            dropout=self.config["dropout"],
            use_phase=self.config.get("use_phase", True),
            use_gat=self.config.get("use_gat", True),
            use_tcn=self.config.get("use_tcn", True),
        ).to(self.device)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"],
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            patience=self.config["scheduler_patience"],
            factor=0.5,
        )
        self.loss_fn = nn.HuberLoss(delta=1.0)

        total_params = sum(parameter.numel() for parameter in self.model.parameters())
        print(f"[INFO] model params    : {total_params:,}")

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0

        for sequences, phase_priors, targets in tqdm(self.train_loader, desc="train", leave=False):
            sequences = sequences.to(self.device)
            phase_priors = phase_priors.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(sequences, phase_priors, self.graphs)
            loss = self.loss_fn(predictions, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item() * len(sequences)

        return total_loss / len(self.train_loader.dataset)

    def validate(self) -> float:
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for sequences, phase_priors, targets in tqdm(self.val_loader, desc="val", leave=False):
                sequences = sequences.to(self.device)
                phase_priors = phase_priors.to(self.device)
                targets = targets.to(self.device)
                predictions = self.model(sequences, phase_priors, self.graphs)
                loss = self.loss_fn(predictions, targets)
                total_loss += loss.item() * len(sequences)

        return total_loss / len(self.val_loader.dataset)

    def predict_arrays(self, sequences: np.ndarray, phase_priors: np.ndarray) -> np.ndarray:
        self.model.eval()
        dataset = TensorDataset(
            torch.from_numpy(sequences).float(),
            torch.from_numpy(phase_priors).float(),
        )
        loader = DataLoader(dataset, batch_size=self.config["batch_size"], shuffle=False)

        outputs = []
        with torch.no_grad():
            for batch_sequences, batch_phase in loader:
                batch_sequences = batch_sequences.to(self.device)
                batch_phase = batch_phase.to(self.device)
                predictions = self.model(batch_sequences, batch_phase, self.graphs)
                outputs.append(predictions.cpu().numpy())

        return np.concatenate(outputs, axis=0)

    def train(self) -> float:
        best_val_loss = float("inf")
        patience_counter = 0
        patience = self.config["patience"]
        start_time = time.time()

        for epoch in range(1, self.config["max_epochs"] + 1):
            epoch_start = time.time()
            train_loss = self.train_epoch()
            val_loss = self.validate()
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]["lr"]

            self.train_history["epoch"].append(epoch)
            self.train_history["train_loss"].append(float(train_loss))
            self.train_history["val_loss"].append(float(val_loss))
            self.train_history["learning_rate"].append(float(current_lr))

            print(
                f"Epoch {epoch:03d}/{self.config['max_epochs']:03d} | "
                f"train={train_loss:.6f} | val={val_loss:.6f} | "
                f"lr={current_lr:.2e} | time={(time.time() - epoch_start):.1f}s"
            )

            if val_loss + 1e-6 < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.save_model("best_model.pth")
                print(f"  [*] saved best_model.pth (val={best_val_loss:.6f})")
            else:
                patience_counter += 1
                print(f"  patience {patience_counter}/{patience}")

            if patience_counter >= patience:
                print("[INFO] early stopping triggered")
                break

        total_minutes = (time.time() - start_time) / 60.0
        self.plot_training_curve()
        self.save_training_history()
        print(f"[INFO] training finished in {total_minutes:.1f} min, best val={best_val_loss:.6f}")
        return best_val_loss

    def evaluate_and_calibrate(self) -> Dict:
        checkpoint = torch.load(self.output_dir / "best_model.pth", map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])

        predictions = self.predict_arrays(self.val_sequences, self.val_phase_priors)
        residual = np.abs(predictions - self.val_targets)

        phase_stats = compute_phase_conditioned_stats(
            residual,
            self.val_phase_targets,
            min_phase_samples=self.config["min_phase_samples"],
            eps=self.config["phase_norm_eps"],
        )
        normalized_residual = phase_normalize_residual(
            residual,
            self.val_phase_targets,
            phase_stats["phase_means"],
            phase_stats["phase_stds"],
            eps=self.config["phase_norm_eps"],
        )

        scores = aggregate_scores(
            normalized_residual,
            how=self.config["score_reduce"],
            topk_ratio=self.config["score_topk_ratio"],
        )
        scores_smoothed = segmented_ewma(scores, self.config["ewma_alpha"], self.val_target_times)

        threshold_info = compute_phase_thresholds(
            scores_smoothed,
            self.val_phase_targets,
            method=self.config["threshold_method"],
            strict_level=self.config["threshold_strict_level"],
            min_phase_samples=self.config["min_phase_samples"],
        )
        dynamic_thresholds = blend_phase_thresholds(
            self.val_phase_targets,
            threshold_info["phase_thresholds"],
        )
        false_alarm_rate = float(np.mean(scores_smoothed > dynamic_thresholds))

        report = {
            "model_name": "PGMGAT",
            "threshold_method": self.config["threshold_method"],
            "threshold_strict_level": self.config["threshold_strict_level"],
            "threshold_policy": self.config.get("threshold_policy", "phase"),
            "ablation_mode": self.config.get("ablation_mode", "full"),
            "ewma_alpha": float(self.config["ewma_alpha"]),
            "score_reduce": self.config["score_reduce"],
            "score_topk_ratio": float(self.config["score_topk_ratio"]),
            "num_features": int(self.num_features),
            "window_size": int(self.window_size),
            "graph_seq_len": int(self.graph_seq_len),
            "feature_columns": self.feature_columns,
            "val_loss": float(self.train_history["val_loss"][-1]),
            "val_false_alarm_rate": false_alarm_rate,
            "score_stats": {
                "mean": float(scores_smoothed.mean()),
                "std": float(scores_smoothed.std()),
                "min": float(scores_smoothed.min()),
                "max": float(scores_smoothed.max()),
                "q95": float(np.quantile(scores_smoothed, 0.95)),
                "q99": float(np.quantile(scores_smoothed, 0.99)),
            },
            "phase_stats": {
                "phase_names": ["takeoff", "cruise", "landing"],
                "phase_counts": threshold_info["phase_counts"].astype(int).tolist(),
                "phase_thresholds": threshold_info["phase_thresholds"].tolist(),
                "phase_fallback": threshold_info["phase_fallback"].astype(bool).tolist(),
                "global_threshold": float(threshold_info["global_threshold"]),
                "phase_means": phase_stats["phase_means"].tolist(),
                "phase_stds": phase_stats["phase_stds"].tolist(),
            },
        }

        with open(self.output_dir / "evaluation_report.json", "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)

        self.plot_validation_calibration(scores_smoothed, dynamic_thresholds)
        print("[INFO] evaluation_report.json saved")
        print(f"[INFO] validation false alarm rate = {false_alarm_rate:.6f}")
        print(f"[INFO] phase thresholds = {threshold_info['phase_thresholds']}")
        return report

    def save_model(self, filename: str) -> None:
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
                "edge_index_1": self.graphs[0][0].detach().cpu(),
                "edge_weight_1": self.graphs[0][1].detach().cpu(),
                "edge_index_2": self.graphs[1][0].detach().cpu(),
                "edge_weight_2": self.graphs[1][1].detach().cpu(),
                "edge_index_3": self.graphs[2][0].detach().cpu(),
                "edge_weight_3": self.graphs[2][1].detach().cpu(),
                "num_features": self.num_features,
                "window_size": self.window_size,
                "graph_seq_len": self.graph_seq_len,
                "feature_columns": self.feature_columns,
                "train_history": self.train_history,
                "model_name": "PGMGAT",
            },
            self.output_dir / filename,
        )

    def save_training_history(self) -> None:
        with open(self.output_dir / "training_history.json", "w", encoding="utf-8") as handle:
            json.dump(self.train_history, handle, indent=2, ensure_ascii=False)

    def plot_training_curve(self) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(self.train_history["epoch"], self.train_history["train_loss"], label="train", linewidth=2)
        ax.plot(self.train_history["epoch"], self.train_history["val_loss"], label="val", linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("PG-MGAT Training Curve")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / "training_curve.png", dpi=300, bbox_inches="tight")
        plt.close()

    def plot_validation_calibration(self, scores: np.ndarray, thresholds: np.ndarray) -> None:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(scores, label="EWMA score", linewidth=1.5)
        ax.plot(thresholds, label="dynamic threshold", linewidth=1.5, linestyle="--")
        ax.set_xlabel("Validation Sample")
        ax.set_ylabel("Score")
        ax.set_title("Validation Phase-aware Calibration")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / "validation_phase_calibration.png", dpi=300, bbox_inches="tight")
        plt.close()


def get_default_config() -> Dict:
    return {
        "data_dir": "Data_PG_MGAT",
        "output_dir": "models/pg_mgat_tcn",
        "batch_size": 64,
        "max_epochs": 30,
        "learning_rate": 5e-4,
        "weight_decay": 5e-4,
        "patience": 6,
        "scheduler_patience": 2,
        "node_emb_dim": 48,
        "gat_heads": 4,
        "gat_dropout": 0.15,
        "tcn_hidden": 64,
        "tcn_levels": 3,
        "tcn_kernel_size": 3,
        "dropout": 0.3,
        "topk": 6,
        "use_abs_corr": True,
        "metric_sample_cap": 2000,
        "ewma_alpha": 0.60,
        "score_reduce": "median",
        "score_topk_ratio": 0.20,
        "threshold_method": "pot",
        "threshold_strict_level": "strict",
        "threshold_policy": "phase",
        "ablation_mode": "full",
        "use_phase": True,
        "use_gat": True,
        "use_tcn": True,
        "min_phase_samples": 40,
        "phase_norm_eps": 1e-6,
        "device": "auto",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PG-MGAT + Causal TCN model")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON config path")
    parser.add_argument("--data_dir", type=str, default=None, help="Preprocessed data directory")
    parser.add_argument("--output_dir", type=str, default=None, help="Training output directory")
    parser.add_argument("--epochs", type=int, default=None, help="Max training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=None, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=None, help="Weight decay")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate")
    parser.add_argument("--topk", type=int, default=None, help="Top-k edges per node")
    parser.add_argument("--tcn_hidden", type=int, default=None, help="Temporal hidden dimension")
    parser.add_argument("--node_emb_dim", type=int, default=None, help="Node embedding dimension")
    parser.add_argument("--ewma_alpha", type=float, default=None, help="EWMA smoothing alpha for validation calibration")
    parser.add_argument(
        "--score_reduce",
        type=str,
        default=None,
        choices=["mean", "median", "max", "topk_mean"],
        help="Residual aggregation used for calibration",
    )
    parser.add_argument("--score_topk_ratio", type=float, default=None, help="Top-k ratio when score_reduce=topk_mean")
    parser.add_argument(
        "--threshold_method",
        type=str,
        default=None,
        choices=["pot", "mad", "iqr", "zscore", "quantile"],
        help="Validation threshold estimator",
    )
    parser.add_argument(
        "--threshold_strict_level",
        type=str,
        default=None,
        choices=["normal", "strict", "very_strict"],
        help="Validation threshold strictness",
    )
    parser.add_argument("--ablation_mode", type=str, default=None, choices=["full", "minus_phase", "minus_gat", "minus_tcn"])
    parser.add_argument("--threshold_policy", type=str, default=None, choices=["phase", "global"])
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cuda", "cpu"],
        help="Training device: auto picks CUDA when available",
    )
    args = parser.parse_args()

    config = get_default_config()
    if args.config:
        with open(args.config, "r", encoding="utf-8") as handle:
            config.update(json.load(handle))

    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.epochs:
        config["max_epochs"] = args.epochs
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.learning_rate:
        config["learning_rate"] = args.learning_rate
    if args.weight_decay is not None:
        config["weight_decay"] = args.weight_decay
    if args.dropout is not None:
        config["dropout"] = args.dropout
    if args.topk is not None:
        config["topk"] = args.topk
    if args.tcn_hidden is not None:
        config["tcn_hidden"] = args.tcn_hidden
    if args.node_emb_dim is not None:
        config["node_emb_dim"] = args.node_emb_dim
    if args.ewma_alpha is not None:
        config["ewma_alpha"] = args.ewma_alpha
    if args.score_reduce:
        config["score_reduce"] = args.score_reduce
    if args.score_topk_ratio is not None:
        config["score_topk_ratio"] = args.score_topk_ratio
    if args.threshold_method:
        config["threshold_method"] = args.threshold_method
    if args.threshold_strict_level:
        config["threshold_strict_level"] = args.threshold_strict_level
    if args.threshold_policy:
        config["threshold_policy"] = args.threshold_policy
    if args.ablation_mode:
        config["ablation_mode"] = args.ablation_mode
        config["use_phase"] = args.ablation_mode != "minus_phase"
        config["use_gat"] = args.ablation_mode != "minus_gat"
        config["use_tcn"] = args.ablation_mode != "minus_tcn"
    if args.device:
        config["device"] = args.device

    print("=" * 80)
    print("PG-MGAT + Causal TCN Training")
    for key, value in config.items():
        print(f"{key}: {value}")
    print("=" * 80)

    set_seed(2024)
    trainer = PGMGATTrainer(config)
    trainer.load_data()
    trainer.build_model()
    best_val = trainer.train()
    report = trainer.evaluate_and_calibrate()

    print("=" * 80)
    print(f"best_val_loss    : {best_val:.6f}")
    print(f"output_dir       : {trainer.output_dir}")
    print(f"phase_thresholds : {report['phase_stats']['phase_thresholds']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
