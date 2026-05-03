# -*- coding: utf-8 -*-
"""
Standalone ablation: **no phase prior** in branch scoring.
Same architecture as the full spatio-temporal stack, but ``phase_in`` is always zero
(weak phase labels are not used for gating branches).

This file does **not** import ``PGMGAT`` from ``pg_mgat_core`` (self-contained copy).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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
            TileEdges.tile_weight(edge_weight, batch_size * seq_len) if edge_weight is not None else None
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
        return x[:, :, : -self.chomp_size].contiguous()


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
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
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
            dilation = 2**level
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


class AblationNoPhase(nn.Module):
    """Multi-graph GAT + TCN; branch softmax ignores phase (always-zero phase features)."""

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
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.window_size = window_size
        self.phase_dim = phase_dim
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
        x = x.permute(0, 1, 3, 2)
        x = self.window_embed(x)
        h1 = self.refine1(self.branch1(x, *graphs[0]))
        h2 = self.refine2(self.branch2(x, *graphs[1]))
        h3 = self.refine3(self.branch3(x, *graphs[2]))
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
        phase_in = torch.zeros_like(phase_priors)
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
        temporal_in = pooled.transpose(1, 2)
        temporal_out = self.temporal_model(temporal_in)
        final_state = temporal_out[:, :, -1]
        return self.head(final_state)


Model = AblationNoPhase
__all__ = ["AblationNoPhase", "Model"]
