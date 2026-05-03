#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Visualize Generalized Pareto (GPD) fit on tail exceedances from a 1D score array.

This is a lightweight alternative to the full-model pipelines in::

    experiments/ablation/search_best_gpd_fit_3datasets.py   # validation scores + grid search + plots
    experiments/ablation/run_phase_effectiveness_gpd_3datasets.py  # _plot_gpd_fit(...)

Feed any ``.npy`` file shaped (N,) or (N,1) of anomaly / calibration scores.

Outputs (under ``--out_dir``)::

    gpd_fit_density.png   — histogram of excesses + fitted GPD pdf
    gpd_fit_qqplot.png    — empirical vs theoretical quantiles
    gpd_fit_summary.json  — xi, beta, threshold u, tail count, KS statistic

Example::

    python gpd_fit_from_scores.py --scores_npy path/to/val_scores.npy --tail_quantile 0.95 --out_dir out_gpd
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import genpareto, kstest


def _load_scores(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size < 20:
        raise ValueError(f"Need at least 20 finite scores, got {arr.size}")
    return arr


def _fit_gpd_tail(scores: np.ndarray, tail_quantile: float, min_tail: int) -> Tuple[Dict[str, float], np.ndarray, float, float, float]:
    u = float(np.quantile(scores, tail_quantile))
    excess = scores[scores > u] - u
    excess = excess[np.isfinite(excess) & (excess >= 0)]
    if len(excess) < min_tail:
        u = float(np.quantile(scores, max(0.5, tail_quantile - 0.05)))
        excess = scores[scores > u] - u
        excess = excess[np.isfinite(excess) & (excess >= 0)]
    if len(excess) < min_tail or float(np.max(excess)) <= 0:
        raise ValueError(f"Too few tail exceedances ({len(excess)}); lower --tail_quantile or --min_tail")

    shape, loc, scale = genpareto.fit(excess, floc=0.0)
    ks = kstest(excess, "genpareto", args=(shape, loc, scale))
    return (
        {
            "threshold_u": u,
            "tail_quantile_requested": float(tail_quantile),
            "tail_count": int(len(excess)),
            "shape_xi": float(shape),
            "scale_beta": float(scale),
            "loc": float(loc),
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
        },
        excess,
        float(shape),
        float(scale),
        float(loc),
    )


def _plot_density(excess: np.ndarray, shape: float, scale: float, loc: float, u: float, out: Path, title: str) -> None:
    x = np.linspace(0, max(1e-9, float(np.max(excess)) * 1.06), 400)
    pdf = genpareto.pdf(x, shape, loc=loc, scale=scale)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(excess, bins=min(40, max(10, len(excess) // 3)), density=True, alpha=0.62, color="#4a90d9", edgecolor="white", label="Excess density")
    ax.plot(x, pdf, "r-", lw=2.2, label=f"GPD fit  ξ={shape:.4f}, β={scale:.4f}")
    ax.set_title(title)
    ax.set_xlabel("Excess (score − u)")
    ax.set_ylabel("Density")
    ax.axvline(0.0, color="#333", lw=0.8)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_qq(excess: np.ndarray, shape: float, scale: float, loc: float, out: Path, title: str) -> None:
    p = (np.arange(1, len(excess) + 1) - 0.5) / len(excess)
    empirical = np.sort(excess)
    theoretical = genpareto.ppf(p, shape, loc=loc, scale=scale)
    ok = np.isfinite(theoretical)
    line_max = float(max(np.max(empirical), np.max(theoretical[ok])))

    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.scatter(theoretical[ok], empirical[ok], s=18, alpha=0.78, c="#2c3e50")
    ax.plot([0, line_max], [0, line_max], "r--", lw=1.6, label="y = x")
    ax.set_title(title)
    ax.set_xlabel("Theoretical GPD quantiles")
    ax.set_ylabel("Empirical quantiles")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot GPD tail fit from 1D scores (.npy)")
    ap.add_argument("--scores_npy", type=str, required=True, help="Path to .npy with shape (N,) or (N,1)")
    ap.add_argument("--tail_quantile", type=float, default=0.95, help="Quantile for threshold u (tail start)")
    ap.add_argument("--min_tail", type=int, default=15, help="Minimum number of exceedances")
    ap.add_argument("--out_dir", type=str, default="gpd_fit_out", help="Directory for PNG + JSON")
    ap.add_argument("--title_prefix", type=str, default="", help="Optional prefix for plot titles")
    args = ap.parse_args()

    scores_path = Path(args.scores_npy)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scores = _load_scores(scores_path)
    meta, excess, shape, scale, loc = _fit_gpd_tail(scores, float(args.tail_quantile), int(args.min_tail))
    meta["scores_path"] = str(scores_path.resolve())
    meta["scores_n"] = int(scores.size)

    prefix = (args.title_prefix.strip() + ": ") if args.title_prefix.strip() else ""
    u = meta["threshold_u"]
    _plot_density(excess, shape, scale, loc, u, out_dir / "gpd_fit_density.png", f"{prefix}GPD on exceedances (u={u:.4g})")
    _plot_qq(excess, shape, scale, loc, out_dir / "gpd_fit_qqplot.png", f"{prefix}GPD QQ plot")

    (out_dir / "gpd_fit_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE]", out_dir / "gpd_fit_density.png")
    print("[DONE]", out_dir / "gpd_fit_qqplot.png")
    print("[DONE]", out_dir / "gpd_fit_summary.json")


if __name__ == "__main__":
    main()
