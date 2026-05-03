#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
PAT = re.compile(r"([0-9]*\.?[0-9]+)")


def parse_score(s: str) -> float:
    m = PAT.search(str(s))
    return float(m.group(1)) if m else 0.0


def load_metric_map(csv_name: str, dataset_col: str) -> dict[str, float]:
    rows = list(csv.DictReader((ROOT / csv_name).open("r", encoding="utf-8")))
    return {r["model"].strip().upper(): parse_score(r[dataset_col]) for r in rows}


def radar_angles(n: int) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.concatenate([a, [a[0]]])


def make_plot(dataset_key: str, pretty_name: str, out_name: str) -> None:
    pre = load_metric_map("pre_dataset_avg_table.csv", dataset_key)
    rec = load_metric_map("recall_dataset_avg_table.csv", dataset_key)
    f1 = load_metric_map("f1_dataset_avg_table.csv", dataset_key)
    auc = load_metric_map("auc_dataset_avg_table.csv", dataset_key)
    models = sorted(set(pre) & set(rec) & set(f1) & set(auc))

    labels = ["Precision", "Recall", "F1", "AUC"]
    ang = radar_angles(len(labels))

    # Plot strongest models first? keep all, but highlight PGMGAT strongly.
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    # Zoom ALFA scale to emphasize near-top differences.
    if dataset_key == "alfa_avg":
        rmin, rmax = 0.84, 1.0
        ticks = [0.84, 0.88, 0.92, 0.96, 1.00]
    else:
        rmin, rmax = 0.0, 1.0
        ticks = [0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_ylim(rmin, rmax)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{x:.2f}" if dataset_key == "alfa_avg" else f"{x:.1f}" for x in ticks], fontsize=10, color="#666")
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(labels, fontsize=12, fontweight="bold")
    ax.grid(alpha=0.25)

    # palette for non-main models
    palette = plt.cm.tab10(np.linspace(0, 1, max(10, len(models))))
    color_idx = 0
    handles = []
    for m in models:
        vals = [pre[m], rec[m], f1[m], auc[m]]
        vals = vals + [vals[0]]
        if m == "PGMGAT":
            # swap highlight color: use blue for PGMGAT
            h = ax.plot(ang, vals, color="#1f77b4", linewidth=3.6, marker="o", markersize=6, label=m, zorder=20)[0]
            ax.fill(ang, vals, color="#1f77b4", alpha=0.16, zorder=10)
        else:
            c = palette[color_idx % len(palette)]
            color_idx += 1
            # swap the original first blue with red for visual exchange
            if np.allclose(c[:3], [0.12156863, 0.46666667, 0.70588235], atol=1e-3):
                c = np.array([0.83921569, 0.15294118, 0.15686275, 1.0])  # #d62728
            h = ax.plot(ang, vals, color=c, linewidth=1.4, alpha=0.8, label=m)[0]
            ax.fill(ang, vals, color=c, alpha=0.04)
        handles.append(h)

    ax.set_title(f"{pretty_name} 4-Metric Radar", fontsize=14, pad=20, fontweight="bold")
    leg = ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=9, frameon=True)
    for t in leg.get_texts():
        if t.get_text() == "PGMGAT":
            t.set_color("#1f77b4")
            t.set_fontweight("bold")

    plt.tight_layout()
    out = ROOT / out_name
    plt.savefig(out, dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] {out}")


def main() -> None:
    make_plot("alfa_avg", "ALFA", "radar_4metrics_alfa.png")
    make_plot("gpsdata_avg", "GPSDATA", "radar_4metrics_gpsdata.png")
    make_plot("raw16_avg", "RAW16", "radar_4metrics_raw16.png")


if __name__ == "__main__":
    main()

