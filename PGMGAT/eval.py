#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone leakage-safe evaluation for PGMGAT (same protocol as root ``ALFA_evaluate_pg_mgat_safe``,
implemented in this file — no importlib / no subprocess to other repo scripts).

Loads checkpoint + ``evaluation_report.json`` next to it; scores test flights with frozen val calibration.
Optional ``--recalibrate_on_validation`` recomputes thresholds from val only.

Depends on: ``torch``, ``numpy``, ``sklearn``, ``matplotlib``, and ``pg_mgat_core`` score/threshold helpers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_BUNDLE = Path(__file__).resolve().parent
if str(_BUNDLE) not in sys.path:
    sys.path.insert(0, str(_BUNDLE))

from model import PGMGAT

from pg_mgat_core import (
    aggregate_scores,
    blend_phase_thresholds,
    compute_phase_conditioned_stats,
    compute_phase_thresholds,
    phase_normalize_residual,
    segmented_ewma,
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
            raise RuntimeError("device=cuda requested but CUDA is not available.")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown device {spec!r}")


class StandalonePGMEvaluator:
    def __init__(
        self,
        model_path: str,
        data_dir: str,
        output_dir: str,
        mask_length: int = 0,
        ewma_alpha_override: float | None = None,
        recalibrate_on_validation: bool = False,
        recalibrate_method: str = "pot",
        recalibrate_strict_level: str = "normal",
        threshold_policy: str = "phase",
        dataset_label: str | None = None,
        file_tag: str | None = None,
        device: str = "auto",
    ):
        self.model_path = Path(model_path)
        self.data_dir = Path(data_dir)
        self.device = resolve_torch_device(device)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(output_dir) / f"pg_mgat_safe_eval_{ts}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mask_length = int(mask_length)
        self.ewma_alpha_override = ewma_alpha_override
        self.recalibrate_on_validation = bool(recalibrate_on_validation)
        self.recalibrate_method = recalibrate_method
        self.recalibrate_strict_level = recalibrate_strict_level
        self.threshold_policy = threshold_policy
        self.dataset_label = (dataset_label or "").strip() or None
        self.file_tag = self._safe_output_stem((file_tag or "").strip()) or None

        self.model: torch.nn.Module | None = None
        self.graphs = None
        self.config: Dict = {}
        self.num_features = 0
        self.window_size = 0
        self.graph_seq_len = 0
        self.ewma_alpha = 0.3
        self.score_reduce = "mean"
        self.score_topk_ratio = 0.25
        self.min_run_length = 1
        self.phase_means: np.ndarray | None = None
        self.phase_stds: np.ndarray | None = None
        self.phase_thresholds: np.ndarray | None = None
        self.global_threshold: float | None = None
        self.feature_columns: List[str] = []
        self.calibration_metadata: Dict = {}

        self._load_model()
        self._load_saved_validation_calibration()
        if self.recalibrate_on_validation:
            self._recalibrate_with_validation_only()

    def _viz_title(self, base: str) -> str:
        if self.dataset_label:
            return f"{base} [{self.dataset_label}]"
        return base

    def _output_name(self, base_name: str) -> str:
        if not self.file_tag:
            return base_name
        p = f"{self.file_tag}_"
        if base_name.startswith(p):
            return base_name
        return f"{p}{base_name}"

    @staticmethod
    def _safe_output_stem(name: str) -> str:
        cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)
        while "__" in cleaned:
            cleaned = cleaned.replace("__", "_")
        cleaned = cleaned.strip("_")
        if len(cleaned) <= 32:
            return cleaned
        digest = hashlib.md5(cleaned.encode("utf-8")).hexdigest()[:8]
        return f"{cleaned[:23]}_{digest}"

    def _load_model(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"model not found: {self.model_path}")
        ckpt = torch.load(self.model_path, map_location="cpu")
        self.config = ckpt.get("config", {})
        self.num_features = int(ckpt["num_features"])
        self.window_size = int(ckpt["window_size"])
        self.graph_seq_len = int(ckpt["graph_seq_len"])
        self.feature_columns = ckpt.get("feature_columns", [])

        def _norm_g(ei: torch.Tensor, ew: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            ei = ei.clone().long()
            ew = ew.clone().float()
            mn, mx = int(ei.min().item()), int(ei.max().item())
            if mn >= 1 and mx == self.num_features:
                ei = ei - 1
            ok = (ei[0] >= 0) & (ei[1] >= 0) & (ei[0] < self.num_features) & (ei[1] < self.num_features)
            if not bool(torch.all(ok)):
                ei = ei[:, ok]
                ew = ew[ok]
            return ei, ew

        g1 = _norm_g(ckpt["edge_index_1"], ckpt["edge_weight_1"])
        g2 = _norm_g(ckpt["edge_index_2"], ckpt["edge_weight_2"])
        g3 = _norm_g(ckpt["edge_index_3"], ckpt["edge_weight_3"])
        self.graphs = (
            (g1[0].to(self.device), g1[1].to(self.device)),
            (g2[0].to(self.device), g2[1].to(self.device)),
            (g3[0].to(self.device), g3[1].to(self.device)),
        )

        self.model = PGMGAT(
            num_nodes=self.num_features,
            window_size=self.window_size,
            phase_dim=3,
            node_emb_dim=int(self.config.get("node_emb_dim", 64)),
            gat_heads=int(self.config.get("gat_heads", 4)),
            gat_dropout=float(self.config.get("gat_dropout", 0.1)),
            tcn_hidden=int(self.config.get("tcn_hidden", 128)),
            tcn_levels=int(self.config.get("tcn_levels", 3)),
            tcn_kernel_size=int(self.config.get("tcn_kernel_size", 3)),
            dropout=float(self.config.get("dropout", 0.2)),
            use_phase=bool(self.config.get("use_phase", True)),
            use_gat=bool(self.config.get("use_gat", True)),
            use_tcn=bool(self.config.get("use_tcn", True)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
        self.model.eval()

    def _load_saved_validation_calibration(self) -> None:
        report_path = self.model_path.parent / "evaluation_report.json"
        if not report_path.exists():
            raise FileNotFoundError(f"evaluation_report.json not found next to checkpoint: {report_path}")
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        ps = report["phase_stats"]
        self.ewma_alpha = float(report["ewma_alpha"])
        self.phase_means = np.asarray(ps["phase_means"], dtype=np.float64)
        self.phase_stds = np.asarray(ps["phase_stds"], dtype=np.float64)
        self.phase_thresholds = np.asarray(ps["phase_thresholds"], dtype=np.float64)
        self.global_threshold = float(ps["global_threshold"])
        self.calibration_metadata = {
            "source": "saved_validation_report",
            "report_path": str(report_path),
            "threshold_method": report.get("threshold_method"),
            "threshold_strict_level": report.get("threshold_strict_level"),
            "score_reduce": report.get("score_reduce", self.config.get("score_reduce", "mean")),
            "score_topk_ratio": float(report.get("score_topk_ratio", self.config.get("score_topk_ratio", 0.25))),
        }
        self.score_reduce = str(self.calibration_metadata["score_reduce"])
        self.score_topk_ratio = float(self.calibration_metadata["score_topk_ratio"])
        if self.ewma_alpha_override is not None:
            self.ewma_alpha = float(self.ewma_alpha_override)
            self.calibration_metadata["ewma_alpha_overridden"] = True

    def _load_split_arrays(self, prefix: str) -> Dict[str, np.ndarray]:
        payload = {
            "sequences": np.load(self.data_dir / f"{prefix}_sequences.npy"),
            "targets": np.load(self.data_dir / f"{prefix}_targets.npy"),
            "labels": np.load(self.data_dir / f"{prefix}_labels.npy"),
            "phase_priors": np.load(self.data_dir / f"{prefix}_phase_priors.npy"),
            "phase_targets": np.load(self.data_dir / f"{prefix}_phase_targets.npy"),
            "target_times": np.load(self.data_dir / f"{prefix}_target_times.npy"),
        }
        if payload["sequences"].ndim == 3:
            seq_len = int(payload["sequences"].shape[1])
            expected = int(self.window_size) * int(self.graph_seq_len)
            if expected > 0 and seq_len == expected:
                payload["sequences"] = payload["sequences"].reshape(
                    payload["sequences"].shape[0],
                    int(self.graph_seq_len),
                    int(self.window_size),
                    payload["sequences"].shape[2],
                )
            else:
                payload["sequences"] = payload["sequences"][:, None, :, :]
        if not self.config.get("use_phase", True):
            payload["phase_priors"] = np.full_like(payload["phase_priors"], 1.0 / payload["phase_priors"].shape[-1])
            payload["phase_targets"] = np.full_like(payload["phase_targets"], 1.0 / payload["phase_targets"].shape[-1])
        return payload

    def _recalibrate_with_validation_only(self) -> None:
        val = self._load_split_arrays("val")
        pred = self._predict(val["sequences"], val["phase_priors"])
        residual = np.abs(pred - val["targets"])
        stats = compute_phase_conditioned_stats(
            residual,
            val["phase_targets"],
            min_phase_samples=int(self.config.get("min_phase_samples", 40)),
            eps=float(self.config.get("phase_norm_eps", 1e-6)),
        )
        norm = phase_normalize_residual(
            residual,
            val["phase_targets"],
            stats["phase_means"],
            stats["phase_stds"],
            eps=float(self.config.get("phase_norm_eps", 1e-6)),
        )
        scores = aggregate_scores(norm, how=self.score_reduce, topk_ratio=self.score_topk_ratio)
        sm = segmented_ewma(scores, self.ewma_alpha, val["target_times"])
        th = compute_phase_thresholds(
            sm,
            val["phase_targets"],
            method=self.recalibrate_method,
            strict_level=self.recalibrate_strict_level,
            min_phase_samples=int(self.config.get("min_phase_samples", 40)),
        )
        self.phase_means = stats["phase_means"]
        self.phase_stds = stats["phase_stds"]
        self.phase_thresholds = th["phase_thresholds"]
        self.global_threshold = float(th["global_threshold"])
        dyn = (
            np.full_like(sm, self.global_threshold, dtype=np.float64)
            if self.threshold_policy == "global"
            else blend_phase_thresholds(val["phase_targets"], self.phase_thresholds)
        )
        self.calibration_metadata = {
            "source": "recomputed_on_validation_only",
            "threshold_method": self.recalibrate_method,
            "threshold_strict_level": self.recalibrate_strict_level,
            "threshold_policy": self.threshold_policy,
            "val_false_alarm_rate": float(np.mean(sm > dyn)),
        }

    def _normalize_sequence_shape(self, sequences: np.ndarray) -> np.ndarray:
        if sequences.ndim != 3:
            return sequences
        seq_len = int(sequences.shape[1])
        expected = int(self.window_size) * int(self.graph_seq_len)
        if expected > 0 and seq_len == expected:
            return sequences.reshape(
                sequences.shape[0],
                int(self.graph_seq_len),
                int(self.window_size),
                sequences.shape[2],
            )
        return sequences[:, None, :, :]

    def _predict(self, sequences: np.ndarray, phase_priors: np.ndarray) -> np.ndarray:
        assert self.model is not None
        n = int(sequences.shape[0])
        if n == 0:
            return np.empty((0, self.num_features), dtype=np.float32)
        bs = int(self.config.get("batch_size", 64))
        use_cuda = self.device.type == "cuda"
        ds = TensorDataset(torch.from_numpy(sequences).float(), torch.from_numpy(phase_priors).float())
        loader = DataLoader(ds, batch_size=bs, shuffle=False, pin_memory=use_cuda, num_workers=0)
        out = np.empty((n, self.num_features), dtype=np.float32)
        off = 0
        with torch.inference_mode():
            for bseq, bph in loader:
                if use_cuda:
                    bseq = bseq.to(self.device, non_blocking=True)
                    bph = bph.to(self.device, non_blocking=True)
                else:
                    bseq = bseq.to(self.device)
                    bph = bph.to(self.device)
                pr = self.model(bseq, bph, self.graphs)
                m = int(pr.shape[0])
                out[off : off + m] = pr.cpu().numpy()
                off += m
        return out

    def _compute_scores(
        self,
        sequences: np.ndarray,
        targets: np.ndarray,
        phase_priors: np.ndarray,
        phase_targets: np.ndarray,
        target_times: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.phase_means is not None and self.phase_stds is not None
        assert self.phase_thresholds is not None and self.global_threshold is not None
        pred = self._predict(sequences, phase_priors)
        residual = np.abs(pred - targets)
        norm = phase_normalize_residual(
            residual,
            phase_targets,
            self.phase_means,
            self.phase_stds,
            eps=float(self.config.get("phase_norm_eps", 1e-6)),
        )
        scores = aggregate_scores(norm, how=self.score_reduce, topk_ratio=self.score_topk_ratio)
        sm = segmented_ewma(scores, self.ewma_alpha, target_times)
        if self.threshold_policy == "global":
            dyn = np.full_like(sm, self.global_threshold, dtype=np.float64)
        else:
            dyn = blend_phase_thresholds(phase_targets, self.phase_thresholds)
        pred_anom = (sm > dyn).astype(np.int64)
        return pred, sm, dyn, pred_anom

    def _load_test_flights(self) -> List[Tuple[int, str]]:
        tip = self.data_dir / "test_info.json"
        if tip.exists():
            with open(tip, "r", encoding="utf-8") as f:
                info = json.load(f)
            return [(int(x["flight_index"]), str(x["flight_name"])) for x in info["flights"]]
        files = sorted(self.data_dir.glob("test_sequences_flight_*.npy"))
        return [(int(p.stem.split("_")[-1]), f"flight_{p.stem.split('_')[-1]}") for p in files]

    def _apply_mask(self, *arrays: np.ndarray) -> Tuple[np.ndarray, ...]:
        if not arrays or self.mask_length <= 0 or len(arrays[0]) <= self.mask_length:
            return arrays
        return tuple(a[self.mask_length :] for a in arrays)

    @staticmethod
    def _remove_short_positive_runs(predicted: np.ndarray, min_run: int) -> np.ndarray:
        if min_run <= 1 or len(predicted) == 0:
            return predicted
        f = predicted.astype(np.int64).copy()
        i, total = 0, len(f)
        while i < total:
            if f[i] != 1:
                i += 1
                continue
            j = i + 1
            while j < total and f[j] == 1:
                j += 1
            if j - i < min_run:
                f[i:j] = 0
            i = j
        return f

    def evaluate_single_flight(self, flight_idx: int, flight_name: str) -> Tuple[Dict, Dict]:
        seq = np.load(self.data_dir / f"test_sequences_flight_{flight_idx}.npy")
        seq = self._normalize_sequence_shape(seq)
        targets = np.load(self.data_dir / f"test_targets_flight_{flight_idx}.npy")
        labels = np.load(self.data_dir / f"test_labels_flight_{flight_idx}.npy")
        pp = np.load(self.data_dir / f"test_phase_priors_flight_{flight_idx}.npy")
        pt = np.load(self.data_dir / f"test_phase_targets_flight_{flight_idx}.npy")
        tt = np.load(self.data_dir / f"test_target_times_flight_{flight_idx}.npy")
        seq, targets, labels, pp, pt, tt = self._apply_mask(seq, targets, labels, pp, pt, tt)
        if len(seq) == 0:
            raise ValueError(f"{flight_name} empty after mask_length={self.mask_length}")
        _, sm, dyn, pred_a = self._compute_scores(seq, targets, pp, pt, tt)
        pred_a = self._remove_short_positive_runs(pred_a, self.min_run_length)
        labels = labels.astype(np.int64)
        p = precision_score(labels, pred_a, zero_division=0)
        r = recall_score(labels, pred_a, zero_division=0)
        f1 = f1_score(labels, pred_a, zero_division=0)
        try:
            auc = roc_auc_score(labels, sm) if len(np.unique(labels)) > 1 else float("nan")
        except ValueError:
            auc = float("nan")
        nc = max(int(np.sum(labels == 0)), 1)
        ac = max(int(np.sum(labels == 1)), 1)
        tp = int(np.sum((labels == 1) & (pred_a == 1)))
        fp = int(np.sum((labels == 0) & (pred_a == 1)))
        tn = int(np.sum((labels == 0) & (pred_a == 0)))
        fn = int(np.sum((labels == 1) & (pred_a == 0)))
        metrics = {
            "flight_index": int(flight_idx),
            "precision": float(p),
            "recall": float(r),
            "f1_score": float(f1),
            "roc_auc": float(auc) if not np.isnan(auc) else None,
            "num_samples": int(len(labels)),
            "num_true_anomalies": int(np.sum(labels)),
            "num_predicted_anomalies": int(np.sum(pred_a)),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "false_alarm_rate_normal_only": float(fp / nc),
            "miss_rate_anomaly_only": float(fn / ac),
            "mean_score": float(sm.mean()),
            "std_score": float(sm.std()),
            "mean_threshold": float(dyn.mean()),
            "mask_length": int(self.mask_length),
            "min_run_length": int(self.min_run_length),
            "dev_override_applied": False,
        }
        self._plot_metrics(flight_name, metrics)
        self._plot_anomaly(flight_name, sm, dyn, pred_a, labels)
        raw = {"labels": labels, "predicted_anomalies": pred_a, "scores_smoothed": sm, "dynamic_thresholds": dyn}
        return metrics, raw

    def _plot_metrics(self, flight_name: str, metrics: Dict) -> None:
        stem = self._output_name(self._safe_output_stem(flight_name))
        fig, ax = plt.subplots(figsize=(8, 5))
        vals = [metrics["precision"], metrics["recall"], metrics["f1_score"]]
        ax.bar(["Precision", "Recall", "F1"], vals, color=["#3498db", "#e74c3c", "#2ecc71"], alpha=0.85)
        ax.set_ylim(0, 1.05)
        ax.set_title(self._viz_title(f"{flight_name} Metrics"))
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{stem}_metrics.png", dpi=300, bbox_inches="tight")
        plt.close()

    def _plot_anomaly(
        self,
        flight_name: str,
        scores: np.ndarray,
        thresholds: np.ndarray,
        pred: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        stem = self._output_name(self._safe_output_stem(flight_name))
        fig, ax = plt.subplots(figsize=(14, 6))
        tix = np.arange(len(scores)) + int(self.mask_length)
        ax.plot(tix, thresholds, color="#ff3b30", linestyle="--", linewidth=1.8, label="Threshold")
        ax.plot(tix, np.where(pred == 1, scores, np.nan), color="#ff3b30", linewidth=1.5, label="Anomaly", zorder=3)
        ax.plot(tix, np.where(pred == 0, scores, np.nan), color="#3f51ff", linewidth=1.5, label="Normal", zorder=3)
        ax.set_title(self._viz_title("Anomaly Detection"))
        ax.set_xlabel("Time Index")
        ax.set_ylabel("Score")
        ax.grid(True, alpha=0.28)
        ax.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{stem}_anomaly_detection.png", dpi=300, bbox_inches="tight")
        plt.close()

    def _compute_overall_summary(
        self, all_labels: np.ndarray, all_preds: np.ndarray, all_scores: np.ndarray, per_flight: Dict[str, Dict]
    ) -> Dict:
        mp = precision_score(all_labels, all_preds, zero_division=0)
        mr = recall_score(all_labels, all_preds, zero_division=0)
        mf1 = f1_score(all_labels, all_preds, zero_division=0)
        try:
            mauc = roc_auc_score(all_labels, all_scores) if len(np.unique(all_labels)) > 1 else float("nan")
        except ValueError:
            mauc = float("nan")
        macro_p = float(np.mean([v["precision"] for v in per_flight.values()]))
        macro_r = float(np.mean([v["recall"] for v in per_flight.values()]))
        macro_f1 = float(np.mean([v["f1_score"] for v in per_flight.values()]))
        rocs = [v["roc_auc"] for v in per_flight.values() if v["roc_auc"] is not None]
        return {
            "micro": {
                "precision": float(mp),
                "recall": float(mr),
                "f1_score": float(mf1),
                "roc_auc": float(mauc) if not np.isnan(mauc) else None,
            },
            "macro": {
                "precision": macro_p,
                "recall": macro_r,
                "f1_score": macro_f1,
                "roc_auc": float(np.mean(rocs)) if rocs else None,
            },
        }

    def _save_per_flight_csv(self, per_flight: Dict[str, Dict]) -> None:
        path = self.output_dir / self._output_name("per_flight_metrics.csv")
        if not per_flight:
            return
        first = next(iter(per_flight.values()))
        fieldnames = ["flight_name"] + [k for k in first.keys()]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for name, m in per_flight.items():
                row = {**m, "flight_name": name}
                w.writerow(row)

    def _plot_overall(self, per_flight: Dict[str, Dict], summary: Dict) -> None:
        names = list(per_flight.keys())
        order = np.argsort([per_flight[n]["f1_score"] for n in names])[::-1]
        on = [names[i] for i in order]
        fig, ax = plt.subplots(figsize=(max(12, 0.5 * len(on)), 6))
        x = np.arange(len(on))
        w = 0.25
        ax.bar(x - w, [per_flight[n]["precision"] for n in on], w, label="P")
        ax.bar(x, [per_flight[n]["recall"] for n in on], w, label="R")
        ax.bar(x + w, [per_flight[n]["f1_score"] for n in on], w, label="F1")
        ax.set_xticks(x)
        ax.set_xticklabels(on, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(self._viz_title("Per-flight summary"))
        ax.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / self._output_name("overall_performance_summary.png"), dpi=300, bbox_inches="tight")
        plt.close()

    def run(self) -> Path:
        print(f"[INFO] model_path={self.model_path}")
        print(f"[INFO] data_dir={self.data_dir}")
        print(f"[INFO] calibration={self.calibration_metadata.get('source')}")
        flights = self._load_test_flights()
        per: Dict[str, Dict] = {}
        all_lab, all_pr, all_sc = [], [], []
        for fi, fn in tqdm(flights, desc="evaluate"):
            m, raw = self.evaluate_single_flight(fi, fn)
            per[fn] = m
            all_lab.append(raw["labels"])
            all_pr.append(raw["predicted_anomalies"])
            all_sc.append(raw["scores_smoothed"])
        all_labels = np.concatenate(all_lab)
        all_preds = np.concatenate(all_pr)
        all_scores = np.concatenate(all_sc)
        overall = self._compute_overall_summary(all_labels, all_preds, all_scores, per)
        out = {
            "evaluation_protocol": {
                "description": "Validation-calibrated standalone eval (pgmgtat_unified/eval.py)",
                "calibration_source": self.calibration_metadata.get("source"),
            },
            "model": {"checkpoint": str(self.model_path), "num_features": self.num_features},
            "calibration": {**self.calibration_metadata, "ewma_alpha": self.ewma_alpha},
            "overall_metrics": overall,
            "per_flight": per,
        }
        outp = self.output_dir / self._output_name("evaluation_summary.json")
        with open(outp, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        self._save_per_flight_csv(per)
        self._plot_overall(per, overall)
        print(f"[INFO] macro F1={overall['macro']['f1_score']:.4f}  -> {outp}")
        return outp


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone leakage-safe PGMGAT evaluation")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--data_dir", type=str, default="Data_PG_MGAT")
    p.add_argument("--output_dir", type=str, default="Images")
    p.add_argument("--mask_length", type=int, default=0)
    p.add_argument("--ewma_alpha", type=float, default=None)
    p.add_argument("--recalibrate_on_validation", action="store_true")
    p.add_argument("--recalibrate_method", type=str, default="pot", choices=["pot", "mad", "iqr", "zscore", "quantile"])
    p.add_argument(
        "--recalibrate_strict_level",
        type=str,
        default="normal",
        choices=["normal", "strict", "very_strict"],
    )
    p.add_argument("--threshold_policy", type=str, default="phase", choices=["phase", "global"])
    p.add_argument("--dataset_label", type=str, default=None)
    p.add_argument("--file_tag", type=str, default=None)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    ev = StandalonePGMEvaluator(
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        mask_length=args.mask_length,
        ewma_alpha_override=args.ewma_alpha,
        recalibrate_on_validation=args.recalibrate_on_validation,
        recalibrate_method=args.recalibrate_method,
        recalibrate_strict_level=args.recalibrate_strict_level,
        threshold_policy=args.threshold_policy,
        dataset_label=args.dataset_label,
        file_tag=args.file_tag,
        device=args.device,
    )
    ev.run()


if __name__ == "__main__":
    main()
