#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Grouped bar chart of anomaly thresholds from evaluation_report.json files.

Existing related code: baseline evaluators write ``evaluation_report.json`` with a
``threshold`` field (see e.g. ``Basline/basline1/baseline_compare_.../`` runs).

Inputs
-------
1) **Manifest CSV** (recommended), UTF-8, columns::

       dataset,model,report_json

   ``report_json`` is the path to ``evaluation_report.json``.

2) **Auto-scan** a root folder that contains paths like::

       <root>/<dataset>/<model>/train/<timestamp>/evaluation_report.json

Usage examples::

    python threshold_comparison.py --manifest my_thresholds.csv --out_dir out_thr
    python threshold_comparison.py --scan_root ..\\baseline_compare_vs_pg_mgat_tcn_nomask_phase_safe_260429_202902 --out_dir out_thr
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_threshold(path: Path) -> Tuple[float, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    thr = float(data.get("threshold", float("nan")))
    return thr, data


def _read_manifest(path: Path) -> List[Tuple[str, str, Path]]:
    rows: List[Tuple[str, str, Path]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        need = {"dataset", "model", "report_json"}
        if not reader.fieldnames or not need.issubset({h.strip().lower() for h in reader.fieldnames}):
            cols = set(reader.fieldnames or [])
            raise ValueError(f"Manifest must have columns {need}, got {cols}")
        fn = {h.strip().lower(): h for h in reader.fieldnames}
        for r in reader:
            ds = str(r[fn["dataset"]]).strip()
            md = str(r[fn["model"]]).strip()
            jp = Path(str(r[fn["report_json"]]).strip())
            if not ds or not md:
                continue
            rows.append((ds, md, jp))
    return rows


def _scan_reports(root: Path) -> List[Tuple[str, str, Path]]:
    """Infer dataset/model from .../<dataset>/<model>/train/<ts>/evaluation_report.json."""
    out: List[Tuple[str, str, Path]] = []
    for p in root.rglob("evaluation_report.json"):
        parts = [x.lower() for x in p.parts]
        if "train" not in parts:
            continue
        try:
            ti = parts.index("train")
        except ValueError:
            continue
        if ti < 2:
            continue
        model = p.parts[ti - 1]
        dataset = p.parts[ti - 2]
        out.append((dataset, model, p))
    return out


def _aggregate(rows: List[Tuple[str, str, Path]]) -> Tuple[List[str], List[str], np.ndarray, List[str]]:
    """Return datasets (sorted), models (sorted), matrix [dataset][model] mean threshold, warnings."""
    by_ds: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    warns: List[str] = []
    for ds, md, rpath in rows:
        if not rpath.is_file():
            warns.append(f"missing file: {rpath}")
            continue
        try:
            thr, _ = _load_threshold(rpath)
        except Exception as e:
            warns.append(f"{rpath}: {e}")
            continue
        if not np.isfinite(thr):
            warns.append(f"non-finite threshold: {rpath}")
            continue
        by_ds[ds][md].append(thr)

    datasets = sorted(by_ds.keys())
    models_all = sorted({m for d in by_ds.values() for m in d})
    mat = np.full((len(datasets), len(models_all)), np.nan, dtype=np.float64)
    for i, ds in enumerate(datasets):
        for j, md in enumerate(models_all):
            vals = by_ds[ds].get(md, [])
            if vals:
                mat[i, j] = float(np.mean(vals))
    keep = [j for j in range(len(models_all)) if np.any(np.isfinite(mat[:, j]))]
    models = [models_all[j] for j in keep]
    mat = mat[:, keep]
    return datasets, models, mat, warns


def _plot(datasets: List[str], models: List[str], mat: np.ndarray, out_path: Path, log_scale: bool) -> None:
    x = np.arange(len(datasets))
    n = len(models)
    width = min(0.8 / max(n, 1), 0.14)

    fig, ax = plt.subplots(figsize=(max(6.0, len(datasets) * 1.4), 5.2))
    cmap = plt.cm.tab10(np.linspace(0, 1, max(10, n)))
    for j, md in enumerate(models):
        offs = (j - (n - 1) / 2) * width
        vals = mat[:, j]
        ax.bar(x + offs, vals, width=width * 0.92, label=md, color=cmap[j % len(cmap)], alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels([d.upper() for d in datasets], fontsize=11, fontweight="bold")
    ax.set_ylabel("Threshold (mean if multiple runs)", fontsize=11)
    ax.set_title("Threshold comparison across datasets / models", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(ncol=min(4, n), fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.18))
    if log_scale:
        ax.set_yscale("log")
        ax.set_ylabel("Threshold (log scale)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot threshold comparison from evaluation_report.json")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest", type=str, help="CSV with dataset,model,report_json")
    g.add_argument("--scan_root", type=str, help="Root to scan for .../dataset/model/train/*/evaluation_report.json")
    p.add_argument("--out_dir", type=str, default=None, help="Output directory (default: cwd / threshold_viz_out)")
    p.add_argument("--log_scale", action="store_true", help="Use log scale on Y (useful when spreads are large)")
    args = p.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path.cwd() / "threshold_viz_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.manifest:
        rows = _read_manifest(Path(args.manifest))
    else:
        root = Path(args.scan_root)
        if not root.is_dir():
            raise SystemExit(f"scan_root is not a directory: {root}")
        rows = _scan_reports(root)
        if not rows:
            raise SystemExit(f"No evaluation_report.json found under {root}")

    datasets, models, mat, warns = _aggregate(rows)
    if not datasets or not models or np.all(np.isnan(mat)):
        raise SystemExit("No valid thresholds loaded; check manifest paths or scan_root layout.")

    for w in warns[:50]:
        print("[WARN]", w)
    if len(warns) > 50:
        print(f"[WARN] ... and {len(warns) - 50} more warnings")

    table_path = out_dir / "threshold_comparison_table.csv"
    with table_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset"] + models)
        for i, ds in enumerate(datasets):
            w.writerow([ds] + [f"{v:.8g}" if np.isfinite(v) else "" for v in mat[i]])

    _plot(datasets, models, mat, out_dir / "threshold_comparison_grouped.png", bool(args.log_scale))
    print("[DONE]", out_dir / "threshold_comparison_grouped.png")
    print("[DONE]", table_path)


if __name__ == "__main__":
    main()
