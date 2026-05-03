#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BiLSTM baseline: next-step prediction; numpy helpers only."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class BiLSTMModel(nn.Module):
    """Bidirectional LSTM; input [B, T, N], output [B, N]."""

    def __init__(
        self,
        num_features: int,
        hidden_size: int = 16,
        num_layers: int = 1,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bilstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_features)
        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)
            elif "fc" in name:
                if "weight" in name:
                    nn.init.xavier_uniform_(param.data)
                elif "bias" in name:
                    param.data.fill_(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bilstm_out, _ = self.bilstm(x)
        last_output = self.dropout(bilstm_out[:, -1, :])
        return self.fc(last_output)


def ewma(x: np.ndarray, alpha: float) -> np.ndarray:
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i - 1]
    return y


def aggregate_scores(residual: np.ndarray, how: str = "mean", topk_ratio: float = 0.25) -> np.ndarray:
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
