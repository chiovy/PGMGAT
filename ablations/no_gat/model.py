# -*- coding: utf-8 -*-
"""
Standalone ablation: **no GAT** (no graph message passing; three branches share the window embedding).

Does **not** import ``PGMGAT`` from ``pg_mgat_core``.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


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


class AblationNoGAT(nn.Module):
    """Window embedding + phase-gated pseudo-branches + causal TCN head (``graphs`` ignored)."""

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
        _ = graphs
        x = x.permute(0, 1, 3, 2)
        x = self.window_embed(x)
        h1 = h2 = h3 = x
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
        phase_in = phase_priors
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


Model = AblationNoGAT
__all__ = ["AblationNoGAT", "Model"]
