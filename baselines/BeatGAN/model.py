# PyTorch BeatGAN-style 1D architecture. Input [B, C, L] with L divisible by 32.
# Align with PG-MGAT windows: pad T_raw to ceil(T_raw/32)*32 before the network.

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn


def conv1d_out_len(length: int, kernel_size: int = 4, stride: int = 2, padding: int = 1) -> int:
    return (length + 2 * padding - kernel_size) // stride + 1


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def weights_init(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.normal_(m.weight, mean=1.0, std=0.02)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.01)


def align_beatgan_time_steps(raw_time_steps: int) -> int:
    if raw_time_steps <= 0:
        raise ValueError("raw_time_steps must be positive")
    return ((int(raw_time_steps) + 31) // 32) * 32


@dataclass
class BeatGANConfig:
    in_channels: int = 1
    seq_len: int = 320
    raw_seq_len: int | None = None
    nz: int = 50
    ndf: int = 32
    ngf: int = 32
    lambda_adv: float = 1.0
    lr: float = 1e-4
    beta1: float = 0.5
    beta2: float = 0.999
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def reduced_len(self) -> int:
        length = self.seq_len
        for _ in range(5):
            length = conv1d_out_len(length, 4, 2, 1)
        if length < 1:
            raise ValueError(f"seq_len={self.seq_len} is too short for 5 downsampling layers.")
        if self.seq_len % 32 != 0:
            raise ValueError(
                f"seq_len={self.seq_len} is not divisible by 32. "
                "Use align_beatgan_time_steps(raw_len) after fixing raw window length."
            )
        return length


class Encoder1D(nn.Module):
    def __init__(self, cfg: BeatGANConfig, out_channels: int):
        super().__init__()
        self.cfg = cfg
        self.final_len = cfg.reduced_len()
        c = cfg.ndf
        layers = [
            nn.Conv1d(cfg.in_channels, c, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c, c * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c * 2, c * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c * 4, c * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c * 8, c * 16, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c * 16),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        self.features = nn.Sequential(*layers)
        self.to_latent = nn.Conv1d(c * 16, out_channels, kernel_size=self.final_len, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        feat = self.features(x)
        z = self.to_latent(feat)
        if return_features:
            return z, feat
        return z


class Decoder1D(nn.Module):
    def __init__(self, cfg: BeatGANConfig):
        super().__init__()
        final_len = cfg.reduced_len()
        c = cfg.ngf
        self.net = nn.Sequential(
            nn.ConvTranspose1d(cfg.nz, c * 16, kernel_size=final_len, stride=1, padding=0, bias=False),
            nn.BatchNorm1d(c * 16),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(c * 16, c * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c * 8),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(c * 8, c * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(c * 4, c * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(c * 2, c, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(c, cfg.in_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Generator(nn.Module):
    def __init__(self, cfg: BeatGANConfig):
        super().__init__()
        self.encoder = Encoder1D(cfg, out_channels=cfg.nz)
        self.decoder = Decoder1D(cfg)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


class Discriminator(nn.Module):
    def __init__(self, cfg: BeatGANConfig):
        super().__init__()
        self.encoder = Encoder1D(cfg, out_channels=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logit, feat = self.encoder(x, return_features=True)
        prob = torch.sigmoid(logit.view(logit.size(0), -1).squeeze(1))
        return prob, feat
