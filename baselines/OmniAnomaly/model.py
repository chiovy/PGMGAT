#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tiny OmniAnomaly-style GRU + VAE (architecture and VAE loss only)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


def make_windows(x: np.ndarray, seq_len: int) -> np.ndarray:
    return np.stack([x[i : i + seq_len] for i in range(len(x) - seq_len + 1)])


class TinyOmniAnomaly(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 32, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.GRU(input_size=n_features, hidden_size=hidden_size, batch_first=True)
        self.fc_mu = nn.Linear(hidden_size, latent_dim)
        self.fc_logvar = nn.Linear(hidden_size, latent_dim)
        self.decoder = nn.GRU(input_size=latent_dim, hidden_size=hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, n_features)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, h = self.encoder(x)
        h = h[-1]
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        z_seq = z.unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(z_seq)
        recon = self.output(dec_out)
        return recon, mu, logvar


def vae_loss(x: torch.Tensor, recon: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float) -> torch.Tensor:
    recon_loss = ((x - recon) ** 2).mean()
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl_loss
