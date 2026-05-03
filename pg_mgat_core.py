#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core components for the phase-guided MG-GAT + Causal TCN pipeline."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import genpareto as gpd
from scipy.stats import spearmanr

try:
    from minepy import MINE

    MINE_AVAILABLE = True
except ImportError:
    MINE_AVAILABLE = False

# `dcor` import is intentionally disabled here. In this environment it can hang
# during module import, so we fall back to a stable correlation surrogate.
DCOR_AVAILABLE = False

PHASE_NAMES = ["takeoff", "cruise", "landing"]


def set_seed(seed: int = 42) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_manual_annotation_budget(
    annotations: List[object],
    budget: float,
    seed: int,
    stratify_by_flight: bool = True,
) -> List[object]:
    """Sample manual annotations under a label budget ratio.

    The function accepts either dataclass-like objects with attributes
    ``flight_name``/``label`` or dict-like objects with same keys.
    """
    if not annotations:
        return []
    budget = float(np.clip(budget, 0.0, 1.0))
    if budget <= 0.0:
        return []
    if budget >= 1.0:
        return list(annotations)

    rng = np.random.default_rng(int(seed))
    target_n = max(1, int(round(len(annotations) * budget)))

    def _flight(x: object) -> str:
        if hasattr(x, "flight_name"):
            return str(getattr(x, "flight_name"))
        if isinstance(x, dict):
            return str(x.get("flight_name"))
        raise ValueError(f"annotation item has no flight_name: {x!r}")

    if not stratify_by_flight:
        idx = np.arange(len(annotations))
        rng.shuffle(idx)
        keep = sorted(idx[:target_n].tolist())
        return [annotations[i] for i in keep]

    by_flight: Dict[str, List[int]] = {}
    for i, ann in enumerate(annotations):
        by_flight.setdefault(_flight(ann), []).append(i)

    selected: List[int] = []
    remaining: List[int] = []
    for indices in by_flight.values():
        rng.shuffle(indices)
        k = max(1, int(round(len(indices) * budget)))
        selected.extend(indices[:k])
        remaining.extend(indices[k:])

    if len(selected) > target_n:
        rng.shuffle(selected)
        selected = selected[:target_n]
    elif len(selected) < target_n:
        rng.shuffle(remaining)
        selected.extend(remaining[: target_n - len(selected)])

    selected = sorted(set(selected))
    if len(selected) > target_n:
        selected = selected[:target_n]
    return [annotations[i] for i in selected]


def weaklabel_mode_config(mode: str) -> Dict[str, object]:
    """Return heuristic config used by weak-label budget experiments."""
    mode = str(mode).strip().lower()
    if mode == "weak_only":
        return {
            "use_manual_overrides": False,
            "scale_blend_alpha": 0.0,
            "min_scale": 1.0,
            "max_scale": 1.0,
            "default_min_run_length": 1,
        }
    if mode == "manual_only":
        return {
            "use_manual_overrides": True,
            "scale_blend_alpha": 1.0,
            "min_scale": 0.20,
            "max_scale": 3.00,
            "default_min_run_length": 1,
        }
    if mode == "weak_plus_manual":
        return {
            "use_manual_overrides": True,
            "scale_blend_alpha": 0.50,
            "min_scale": 0.35,
            "max_scale": 2.50,
            "default_min_run_length": 1,
        }
    raise ValueError(f"unsupported mode: {mode}")


def _pairwise_spearman(X: np.ndarray) -> np.ndarray:
    """Pairwise absolute Spearman correlation."""
    try:
        corr, _ = spearmanr(X, axis=0)
        if np.isscalar(corr):
            size = X.shape[1]
            corr = np.eye(size, dtype=np.float64)
        elif corr.shape[0] != corr.shape[1]:
            size = X.shape[1]
            corr = corr[:size, :size]
        return np.nan_to_num(np.abs(corr), nan=0.0)
    except Exception:
        size = X.shape[1]
        return np.eye(size, dtype=np.float64)


def _pairwise_dcor(X: np.ndarray) -> np.ndarray:
    """Pairwise distance correlation with Pearson fallback."""
    if not DCOR_AVAILABLE:
        return np.abs(np.corrcoef(X, rowvar=False))

    size = X.shape[1]
    out = np.ones((size, size), dtype=np.float64)
    for i in range(size):
        for j in range(i, size):
            value = dcor.distance_correlation(X[:, i], X[:, j])
            out[i, j] = out[j, i] = value if np.isfinite(value) else 0.0
    return out


def _pairwise_mic(X: np.ndarray) -> np.ndarray:
    """Pairwise MIC with mutual-information fallback."""
    size = X.shape[1]
    out = np.ones((size, size), dtype=np.float64)

    if MINE_AVAILABLE:
        for i in range(size):
            for j in range(i, size):
                if i == j:
                    out[i, j] = 1.0
                    continue
                mine = MINE(alpha=0.6, c=15)
                mine.compute_score(X[:, i], X[:, j])
                mic = mine.mic()
                out[i, j] = out[j, i] = mic if np.isfinite(mic) else 0.0
        return out

    from sklearn.feature_selection import mutual_info_regression

    for i in range(size):
        for j in range(i, size):
            if i == j:
                out[i, j] = 1.0
                continue
            mi_ij = mutual_info_regression(
                X[:, [i]],
                X[:, j],
                discrete_features=False,
                random_state=42,
            )
            mi_ji = mutual_info_regression(
                X[:, [j]],
                X[:, i],
                discrete_features=False,
                random_state=42,
            )
            mi = 0.5 * (mi_ij[0] + mi_ji[0])
            out[i, j] = out[j, i] = float(mi)

    max_value = out.max() if out.max() > 0 else 1.0
    return out / max_value


def _clean_adj(A: np.ndarray, use_abs: bool = True) -> np.ndarray:
    """Sanitize, symmetrize, and row-normalize adjacency weights."""
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    if use_abs:
        A = np.abs(A)
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    degree = np.clip(A.sum(axis=1), 1e-6, None)
    return A / degree[:, None]


def matrix_to_topk_edges(
    A: np.ndarray,
    topk: int,
    add_self_loops: bool = True,
    self_loop_weight: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert an adjacency matrix to a symmetric top-k edge list."""
    size = A.shape[0]
    mask = np.zeros_like(A, dtype=bool)

    for i in range(size):
        scores = A[i].copy()
        scores[i] = -1.0
        idx = np.argsort(scores)[::-1][:topk]
        valid_idx = idx[scores[idx] > 0]
        mask[i, valid_idx] = True

    mask = np.logical_or(mask, mask.T)
    rows, cols = np.where(mask)
    values = A[rows, cols]

    if add_self_loops:
        diag_idx = np.arange(size)
        rows = np.concatenate([rows, diag_idx])
        cols = np.concatenate([cols, diag_idx])
        values = np.concatenate([values, np.full(size, self_loop_weight, dtype=np.float64)])

    edge_index = torch.from_numpy(np.stack([rows, cols], axis=0).astype(np.int64))
    edge_weight = torch.from_numpy(values.astype(np.float32))
    return edge_index, edge_weight


def build_three_graphs(
    X_train_flat: np.ndarray,
    topk: int = 8,
    use_abs_corr: bool = True,
    metric_sample_cap: int = 10000,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
    """Build MIC, dCor, and Spearman prototype graphs from normal training data."""
    subset = X_train_flat[: min(metric_sample_cap, len(X_train_flat))]
    adj_mic = _clean_adj(_pairwise_mic(subset), use_abs_corr)
    adj_dcor = _clean_adj(_pairwise_dcor(subset), use_abs_corr)
    adj_sp = _clean_adj(_pairwise_spearman(subset), use_abs_corr)

    return (
        matrix_to_topk_edges(adj_mic, topk),
        matrix_to_topk_edges(adj_dcor, topk),
        matrix_to_topk_edges(adj_sp, topk),
    )


class TileEdges:
    @staticmethod
    def tile(edge_index: torch.Tensor, num_copies: int, num_nodes: int) -> torch.Tensor:
        offsets = (torch.arange(num_copies, device=edge_index.device) * num_nodes).view(-1, 1)
        e0 = edge_index[0].view(1, -1) + offsets
        e1 = edge_index[1].view(1, -1) + offsets
        return torch.stack([e0.reshape(-1), e1.reshape(-1)], dim=0)

    @staticmethod
    def tile_weight(edge_weight: torch.Tensor, num_copies: int) -> torch.Tensor:
        return edge_weight.repeat(num_copies)


class ChannelAttention(nn.Module):
    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        hidden_dim = max(4, dim // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, dim, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=2)
        weights = self.mlp(pooled)
        return x * weights.unsqueeze(2)


class SpatialAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = self.proj(x).squeeze(-1)
        weights = torch.softmax(score, dim=2).unsqueeze(-1)
        return x * weights


class BranchRefinement(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.channel = ChannelAttention(dim)
        self.spatial = SpatialAttention(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel(x)
        x = self.spatial(x)
        return x


class GATv2Conv(nn.Module):
    """Manual GATv2-style layer used without torch-geometric."""

    def __init__(self, in_channels: int, out_channels: int, heads: int = 1, dropout: float = 0.1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.head_dim = out_channels // heads

        self.W = nn.Linear(in_channels, heads * self.head_dim, bias=False)
        self.a = nn.Parameter(torch.empty(1, heads, 2 * self.head_dim))
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        h = self.W(x).view(num_nodes, self.heads, self.head_dim)

        src, dst = edge_index[0], edge_index[1]
        h_src = h[src]
        h_dst = h[dst]

        h_concat = torch.cat([h_src, h_dst], dim=-1)
        attention = torch.sum(self.a * h_concat, dim=-1)
        attention = F.leaky_relu(attention, negative_slope=0.2)

        if edge_weight is not None:
            attention = attention * edge_weight.unsqueeze(1)

        attention = torch.exp(attention - attention.max(dim=0, keepdim=True).values)
        attention_sum = torch.zeros(num_nodes, self.heads, device=x.device)
        attention_sum.scatter_add_(0, dst.unsqueeze(1).expand(-1, self.heads), attention)
        attention = attention / (attention_sum[dst] + 1e-8)
        attention = self.dropout(attention)

        out = torch.zeros(num_nodes, self.heads, self.head_dim, device=x.device)
        out.scatter_add_(
            0,
            dst.unsqueeze(1).unsqueeze(2).expand(-1, self.heads, self.head_dim),
            h_src * attention.unsqueeze(2),
        )
        return out.reshape(num_nodes, self.heads * self.head_dim)


class GATBranch(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.conv1 = GATv2Conv(in_dim, out_dim, heads=heads, dropout=dropout)
        self.conv2 = GATv2Conv(out_dim, out_dim, heads=heads, dropout=dropout)
        self.act = nn.ELU()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor],
    ) -> torch.Tensor:
        batch_size, seq_len, num_nodes, feat_dim = x.shape
        x_flat = x.reshape(batch_size * seq_len * num_nodes, feat_dim)

        tiled_edge_index = TileEdges.tile(edge_index, batch_size * seq_len, num_nodes)
        tiled_edge_weight = (
            TileEdges.tile_weight(edge_weight, batch_size * seq_len)
            if edge_weight is not None
            else None
        )

        h = self.act(self.conv1(x_flat, tiled_edge_index, tiled_edge_weight))
        h = self.act(self.conv2(h, tiled_edge_index, tiled_edge_weight))
        return h.reshape(batch_size, seq_len, num_nodes, -1)


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size <= 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class ResidualCausalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.out_act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_act(self.net(x) + self.residual(x))


class CausalTCN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        levels: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        blocks: List[nn.Module] = []
        in_channels = input_dim
        for level in range(levels):
            dilation = 2 ** level
            blocks.append(
                ResidualCausalBlock(
                    in_channels=in_channels,
                    out_channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            in_channels = hidden_dim
        self.network = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PGMGAT(nn.Module):
    """Phase-guided multi-graph GAT with causal TCN forecasting."""

    def __init__(
        self,
        num_nodes: int,
        window_size: int,
        phase_dim: int = 3,
        node_emb_dim: int = 64,
        gat_heads: int = 4,
        gat_dropout: float = 0.1,
        tcn_hidden: int = 128,
        tcn_levels: int = 3,
        tcn_kernel_size: int = 3,
        dropout: float = 0.2,
        use_phase: bool = True,
        use_gat: bool = True,
        use_tcn: bool = True,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.window_size = window_size
        self.phase_dim = phase_dim
        self.use_phase = bool(use_phase)
        self.use_gat = bool(use_gat)
        self.use_tcn = bool(use_tcn)

        self.window_embed = nn.Linear(window_size, node_emb_dim)
        self.branch1 = GATBranch(node_emb_dim, node_emb_dim, heads=gat_heads, dropout=gat_dropout)
        self.branch2 = GATBranch(node_emb_dim, node_emb_dim, heads=gat_heads, dropout=gat_dropout)
        self.branch3 = GATBranch(node_emb_dim, node_emb_dim, heads=gat_heads, dropout=gat_dropout)

        self.refine1 = BranchRefinement(node_emb_dim)
        self.refine2 = BranchRefinement(node_emb_dim)
        self.refine3 = BranchRefinement(node_emb_dim)

        score_hidden = max(16, node_emb_dim // 2)
        self.branch_score_1 = nn.Sequential(
            nn.Linear(node_emb_dim + phase_dim, score_hidden),
            nn.GELU(),
            nn.Linear(score_hidden, 1),
        )
        self.branch_score_2 = nn.Sequential(
            nn.Linear(node_emb_dim + phase_dim, score_hidden),
            nn.GELU(),
            nn.Linear(score_hidden, 1),
        )
        self.branch_score_3 = nn.Sequential(
            nn.Linear(node_emb_dim + phase_dim, score_hidden),
            nn.GELU(),
            nn.Linear(score_hidden, 1),
        )

        self.temporal_model = CausalTCN(
            input_dim=node_emb_dim,
            hidden_dim=tcn_hidden,
            levels=tcn_levels,
            kernel_size=tcn_kernel_size,
            dropout=dropout,
        )
        self.no_tcn_adapter = nn.Sequential(
            nn.LayerNorm(node_emb_dim),
            nn.Linear(node_emb_dim, tcn_hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(tcn_hidden),
            nn.Linear(tcn_hidden, tcn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(tcn_hidden, num_nodes),
        )

        self.last_branch_weights: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        phase_priors: torch.Tensor,
        graphs: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
    ) -> torch.Tensor:
        # x: [B, Lg, Lw, N] -> [B, Lg, N, Lw]
        x = x.permute(0, 1, 3, 2)
        x = self.window_embed(x)

        if self.use_gat:
            h1 = self.refine1(self.branch1(x, *graphs[0]))
            h2 = self.refine2(self.branch2(x, *graphs[1]))
            h3 = self.refine3(self.branch3(x, *graphs[2]))
        else:
            # Ablation: remove graph message passing and keep only local window embedding.
            h1 = x
            h2 = x
            h3 = x

        z1 = h1.mean(dim=2)
        z2 = h2.mean(dim=2)
        z3 = h3.mean(dim=2)

        while phase_priors.dim() > 3:
            phase_priors = phase_priors.mean(dim=2)
        if phase_priors.dim() == 2:
            phase_priors = phase_priors.unsqueeze(1)
        if phase_priors.size(1) != z1.size(1):
            if phase_priors.size(1) == 1:
                phase_priors = phase_priors.expand(-1, z1.size(1), -1)
            elif z1.size(1) == 1:
                phase_priors = phase_priors.mean(dim=1, keepdim=True)
            else:
                phase_priors = phase_priors[:, : z1.size(1), :]
        phase_in = phase_priors if self.use_phase else torch.zeros_like(phase_priors)
        score_1 = self.branch_score_1(torch.cat([z1, phase_in], dim=-1))
        score_2 = self.branch_score_2(torch.cat([z2, phase_in], dim=-1))
        score_3 = self.branch_score_3(torch.cat([z3, phase_in], dim=-1))

        branch_scores = torch.cat([score_1, score_2, score_3], dim=-1)
        branch_weights = torch.softmax(branch_scores, dim=-1)
        self.last_branch_weights = branch_weights.detach()

        fused = (
            branch_weights[..., 0].unsqueeze(-1).unsqueeze(-1) * h1
            + branch_weights[..., 1].unsqueeze(-1).unsqueeze(-1) * h2
            + branch_weights[..., 2].unsqueeze(-1).unsqueeze(-1) * h3
        )

        pooled = fused.mean(dim=2)
        if self.use_tcn:
            temporal_in = pooled.transpose(1, 2)
            temporal_out = self.temporal_model(temporal_in)
            final_state = temporal_out[:, :, -1]
        else:
            # Ablation: bypass temporal convolution and predict from pooled state.
            final_state = self.no_tcn_adapter(pooled[:, -1, :])
        return self.head(final_state)


def ewma(x: np.ndarray, alpha: float) -> np.ndarray:
    """Standard EWMA for a single continuous segment."""
    scores = np.asarray(x, dtype=np.float64)
    if scores.size == 0:
        return scores
    out = np.empty_like(scores, dtype=np.float64)
    out[0] = scores[0]
    for idx in range(1, len(scores)):
        out[idx] = alpha * scores[idx] + (1.0 - alpha) * out[idx - 1]
    return out


def segmented_ewma(
    x: np.ndarray,
    alpha: float,
    time_index: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply EWMA with automatic resets across time-index boundaries."""
    scores = np.asarray(x, dtype=np.float64)
    if scores.size == 0:
        return scores
    if time_index is None or len(time_index) != len(scores):
        return ewma(scores, alpha)

    times = np.asarray(time_index)
    out = np.empty_like(scores, dtype=np.float64)
    start = 0
    for idx in range(1, len(scores)):
        if times[idx] <= times[idx - 1]:
            out[start:idx] = ewma(scores[start:idx], alpha)
            start = idx
    out[start:] = ewma(scores[start:], alpha)
    return out


def aggregate_scores(
    residual: np.ndarray,
    how: str = "mean",
    topk_ratio: float = 0.25,
) -> np.ndarray:
    """Aggregate per-feature anomaly residuals into a single score."""
    if residual.ndim == 1:
        return residual
    if how == "mean":
        return residual.mean(axis=1)
    if how == "median":
        return np.median(residual, axis=1)
    if how == "max":
        return residual.max(axis=1)
    if how == "topk_mean":
        k = max(1, int(residual.shape[1] * topk_ratio))
        part = np.partition(residual, -k, axis=1)[:, -k:]
        return part.mean(axis=1)
    return residual.mean(axis=1)


def pot_threshold(
    scores: np.ndarray,
    u_q: float = 0.95,
    tail_prob: float = 0.005,
    fallback_q: float = 0.995,
) -> float:
    """POT-EVT threshold with quantile fallback."""
    clean_scores = np.asarray(scores, dtype=np.float64)
    clean_scores = clean_scores[np.isfinite(clean_scores)]
    if len(clean_scores) == 0:
        return float("inf")

    try:
        u = np.quantile(clean_scores, u_q)
        tail = clean_scores[clean_scores > u] - u
        if len(tail) < 30:
            raise RuntimeError("tail too short")
        shape, _, scale = gpd.fit(tail, floc=0)
        return float(u + gpd.ppf(1 - tail_prob, shape, loc=0, scale=scale))
    except Exception:
        return float(np.quantile(clean_scores, fallback_q))


def calculate_unsupervised_threshold(
    scores: np.ndarray,
    method: str = "pot",
    strict_level: str = "normal",
) -> float:
    """Threshold selection without labels."""
    scores = np.asarray(scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    if len(scores) == 0:
        return float("inf")

    if strict_level == "strict":
        mad_k, iqr_k, z_k, q, pot_u, pot_p, pot_fallback = 4.0, 2.0, 4.0, 0.998, 0.96, 0.003, 0.997
    elif strict_level == "very_strict":
        mad_k, iqr_k, z_k, q, pot_u, pot_p, pot_fallback = 5.0, 2.5, 5.0, 0.999, 0.98, 0.001, 0.999
    else:
        mad_k, iqr_k, z_k, q, pot_u, pot_p, pot_fallback = 3.0, 1.5, 3.0, 0.995, 0.95, 0.005, 0.995

    if method == "mad":
        median = np.median(scores)
        mad = np.median(np.abs(scores - median)) + 1e-8
        return float(median + mad_k * mad)
    if method == "iqr":
        q1 = np.percentile(scores, 25)
        q3 = np.percentile(scores, 75)
        return float(q3 + iqr_k * (q3 - q1))
    if method == "zscore":
        return float(scores.mean() + z_k * (scores.std() + 1e-8))
    if method == "quantile":
        return float(np.quantile(scores, q))
    if method in {"quantile90", "percentile90"}:
        return float(np.quantile(scores, 0.90))
    if method in {"quantile95", "percentile95"}:
        return float(np.quantile(scores, 0.95))
    if method in {"quantile98", "percentile98"}:
        return float(np.quantile(scores, 0.98))
    return pot_threshold(scores, pot_u, pot_p, pot_fallback)


def compute_phase_conditioned_stats(
    residual: np.ndarray,
    phase_targets: np.ndarray,
    min_phase_samples: int = 50,
    eps: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """Estimate phase-specific residual mean/std with safe fallbacks."""
    phase_targets = np.asarray(phase_targets, dtype=np.float64)
    phase_targets = phase_targets / np.clip(phase_targets.sum(axis=1, keepdims=True), 1e-8, None)
    residual = np.asarray(residual, dtype=np.float64)

    dominant_phase = np.argmax(phase_targets, axis=1)
    global_mean = residual.mean(axis=0)
    global_std = residual.std(axis=0) + eps

    phase_means = np.zeros((len(PHASE_NAMES), residual.shape[1]), dtype=np.float64)
    phase_stds = np.zeros_like(phase_means)
    phase_counts = np.zeros(len(PHASE_NAMES), dtype=np.int64)
    phase_fallback = np.zeros(len(PHASE_NAMES), dtype=bool)

    for phase_idx in range(len(PHASE_NAMES)):
        mask = dominant_phase == phase_idx
        phase_counts[phase_idx] = int(mask.sum())
        if mask.sum() < min_phase_samples:
            phase_means[phase_idx] = global_mean
            phase_stds[phase_idx] = global_std
            phase_fallback[phase_idx] = True
            continue

        phase_residual = residual[mask]
        phase_means[phase_idx] = phase_residual.mean(axis=0)
        phase_stds[phase_idx] = phase_residual.std(axis=0) + eps

    return {
        "phase_means": phase_means,
        "phase_stds": phase_stds,
        "phase_counts": phase_counts,
        "phase_fallback": phase_fallback,
    }


def phase_normalize_residual(
    residual: np.ndarray,
    phase_targets: np.ndarray,
    phase_means: np.ndarray,
    phase_stds: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Phase-weighted residual normalization."""
    phase_targets = np.asarray(phase_targets, dtype=np.float64)
    phase_targets = phase_targets / np.clip(phase_targets.sum(axis=1, keepdims=True), 1e-8, None)
    residual = np.asarray(residual, dtype=np.float64)

    normalized_terms = []
    for phase_idx in range(len(PHASE_NAMES)):
        centered = np.abs(residual - phase_means[phase_idx])
        normalized = centered / (phase_stds[phase_idx] + eps)
        normalized_terms.append(normalized)

    stacked = np.stack(normalized_terms, axis=1)
    weighted = np.sum(phase_targets[:, :, None] * stacked, axis=1)
    return weighted


def compute_phase_thresholds(
    scores: np.ndarray,
    phase_targets: np.ndarray,
    method: str = "pot",
    strict_level: str = "normal",
    min_phase_samples: int = 50,
) -> Dict[str, np.ndarray]:
    """Estimate one threshold per flight phase with global fallback."""
    scores = np.asarray(scores, dtype=np.float64)
    phase_targets = np.asarray(phase_targets, dtype=np.float64)
    phase_targets = phase_targets / np.clip(phase_targets.sum(axis=1, keepdims=True), 1e-8, None)
    dominant_phase = np.argmax(phase_targets, axis=1)

    global_threshold = calculate_unsupervised_threshold(scores, method, strict_level)
    thresholds = np.full(len(PHASE_NAMES), global_threshold, dtype=np.float64)
    counts = np.zeros(len(PHASE_NAMES), dtype=np.int64)
    fallback = np.zeros(len(PHASE_NAMES), dtype=bool)

    for phase_idx in range(len(PHASE_NAMES)):
        mask = dominant_phase == phase_idx
        counts[phase_idx] = int(mask.sum())
        if mask.sum() < min_phase_samples:
            fallback[phase_idx] = True
            continue
        thresholds[phase_idx] = calculate_unsupervised_threshold(
            scores[mask],
            method=method,
            strict_level=strict_level,
        )

    return {
        "phase_thresholds": thresholds,
        "phase_counts": counts,
        "phase_fallback": fallback,
        "global_threshold": float(global_threshold),
    }


def blend_phase_thresholds(
    phase_targets: np.ndarray,
    phase_thresholds: np.ndarray,
) -> np.ndarray:
    """Blend phase thresholds with soft phase priors."""
    phase_targets = np.asarray(phase_targets, dtype=np.float64)
    phase_targets = phase_targets / np.clip(phase_targets.sum(axis=1, keepdims=True), 1e-8, None)
    return phase_targets @ np.asarray(phase_thresholds, dtype=np.float64)
