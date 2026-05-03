#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CNN-LSTM baseline: architecture + small numpy helpers (no training loop)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class CNNLSTMModel(nn.Module):
    """CNN + LSTM for next-step prediction; input [B, T, N]."""

    def __init__(
        self,
        num_features: int,
        cnn_channels: list | None = None,
        kernel_size: int = 3,
        lstm_hidden: int = 32,
        lstm_layers: int = 1,
        dropout: float = 0.5,
    ):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [8, 16]
        self.num_features = num_features
        cnn_layers = []
        in_channels = num_features
        for out_channels in cnn_channels:
            cnn_layers.extend(
                [
                    nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_channels = out_channels
        self.cnn = nn.Sequential(*cnn_layers)
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=False,
        )
        self.fc = nn.Linear(lstm_hidden, num_features)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _num_features = x.shape
        x = x.transpose(1, 2)
        cnn_out = self.cnn(x)
        cnn_out = cnn_out.transpose(1, 2)
        lstm_out, _ = self.lstm(cnn_out)
        last_output = lstm_out[:, -1, :]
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
