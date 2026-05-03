#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PG-MGAT preprocessing for `dataset_raw_16` (10 normal + 6 abnormal single-CSV flights).

Each CSV is one merged time series (simulation columns: Time, u_cmd, position, ...).
This is **not** the MAVROS multi-topic layout used by `data_preprocessing_ALFA.py`; we
subclass the core preprocessor and override discovery, loading, and phase features.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from data_preprocessing_ALFA import UAVDataPreprocessor


def _parse_sim_time_series(raw: pd.Series) -> np.ndarray:
    """Parse Time cells like '0秒' / '11.549秒' to seconds (float)."""

    def one(val: object) -> float:
        s = str(val).strip()
        s = re.sub(r"[^\d.\-]", "", s)
        if not s:
            return 0.0
        try:
            return float(s)
        except ValueError:
            return 0.0

    return raw.map(one).to_numpy(dtype=np.float64)


class DatasetRaw16Preprocessor(UAVDataPreprocessor):
    """Preprocessor for dataset_raw_16 layout (normal/*.csv, abnormal/*.csv)."""

    SENSOR_COLS = ("u_cmd", "position", "velocity", "accel", "torque", "current", "voltage")

    def __init__(
        self,
        dataset_root: str = "dataset_raw_16",
        output_dir: str = "Data_PG_MGAT_dataset_raw_16",
        **kwargs,
    ):
        super().__init__(processed_dir=dataset_root, output_dir=output_dir, **kwargs)
        self.dataset_root = Path(dataset_root)

    def get_flight_type(self, folder_name: str) -> Tuple[str, Optional[bool]]:
        name = folder_name.lower()
        if name.startswith("normal_"):
            return "normal", False
        if name.startswith("abnormal_"):
            return "abnormal", True
        return "unknown", None

    def derive_phase_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Phase-rule inputs from simulation columns (no MAVROS topic names)."""
        out = pd.DataFrame(index=df.index)

        altitude = pd.to_numeric(df["position"], errors="coerce").astype(np.float64)
        vertical_speed = pd.to_numeric(df["velocity"], errors="coerce").diff().fillna(0.0)
        speed = pd.to_numeric(df["velocity"], errors="coerce").abs().astype(np.float64)
        throttle = pd.to_numeric(df["u_cmd"], errors="coerce").abs().astype(np.float64)
        pitch = pd.to_numeric(df["accel"], errors="coerce").fillna(0.0).astype(np.float64)
        roll = pd.to_numeric(df["torque"], errors="coerce").fillna(0.0).astype(np.float64)
        heading = pd.to_numeric(df["current"], errors="coerce").fillna(0.0).astype(np.float64)

        altitude = altitude.ffill().bfill().fillna(0.0)
        vertical_speed = vertical_speed.ffill().bfill().fillna(0.0)
        speed = speed.ffill().bfill().fillna(0.0)
        throttle = throttle.ffill().bfill().fillna(0.0)
        pitch = pitch.ffill().bfill().fillna(0.0)
        roll = roll.ffill().bfill().fillna(0.0)
        heading = heading.ffill().bfill().fillna(0.0)

        ts = df["timestamp"]
        dt = ts.diff().dt.total_seconds()
        dt = dt.replace(0.0, np.nan).fillna(1.0 / max(self.target_freq, 1))

        delta_h = altitude.diff().fillna(0.0)

        heading_values = heading.to_numpy(dtype=np.float64)
        if np.nanmax(np.abs(heading_values)) > 2 * np.pi + 1e-6:
            heading_values = np.deg2rad(heading_values)
        heading_unwrapped = np.unwrap(heading_values)
        heading_rate = np.diff(heading_unwrapped, prepend=heading_unwrapped[0]) / dt.to_numpy()

        out["phase_altitude"] = altitude.to_numpy(dtype=np.float64)
        out["phase_delta_h"] = delta_h.to_numpy(dtype=np.float64)
        out["phase_vertical_speed"] = vertical_speed.to_numpy(dtype=np.float64)
        out["phase_speed"] = speed.to_numpy(dtype=np.float64)
        out["phase_throttle"] = throttle.to_numpy(dtype=np.float64)
        out["phase_pitch"] = pitch.to_numpy(dtype=np.float64)
        out["phase_roll"] = roll.to_numpy(dtype=np.float64)
        out["phase_heading_rate"] = heading_rate.astype(np.float64)

        out = out.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
        return out

    def load_merged_simulation_csv(self, csv_path: Path) -> Optional[pd.DataFrame]:
        try:
            raw = pd.read_csv(csv_path, encoding="utf-8")
        except UnicodeDecodeError:
            raw = pd.read_csv(csv_path, encoding="utf-8-sig")
        if len(raw) == 0:
            return None
        required = {"Time", *self.SENSOR_COLS}
        if not required.issubset(set(raw.columns)):
            print(f"[SKIP] {csv_path.name} missing columns: {required - set(raw.columns)}")
            return None

        tsec = _parse_sim_time_series(raw["Time"])
        frame = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(tsec, unit="s"),
            }
        )
        for col in self.SENSOR_COLS:
            frame[col] = pd.to_numeric(raw[col], errors="coerce").astype(np.float64)
        if "fault_flag" in raw.columns:
            frame["fault_flag"] = pd.to_numeric(raw["fault_flag"], errors="coerce").fillna(0).astype(np.int64)
        else:
            frame["fault_flag"] = 0
        return frame.sort_values("timestamp").reset_index(drop=True)

    def create_failure_labels(self, frame: pd.DataFrame, is_failure: bool) -> pd.DataFrame:
        out = frame.copy()
        if not is_failure:
            out["Failure_Status"] = 0
            return out
        active = out["fault_flag"].to_numpy() > 0
        if active.any():
            out["Failure_Status"] = active.astype(np.int64)
        else:
            mid = len(out) // 2
            trigger = out["timestamp"].iloc[mid]
            out["Failure_Status"] = (out["timestamp"] >= trigger).astype(np.int64)
        return out

    def resample_to_frequency(self, df: pd.DataFrame) -> pd.DataFrame:
        """Resample to target Hz; use max for Failure_Status so anomaly bins stay flagged."""
        if len(df) == 0:
            return df
        frame = df.sort_values("timestamp").set_index("timestamp")
        interval_ms = int(round(1000 / self.target_freq))
        agg: Dict[str, str] = {}
        for col in frame.columns:
            if col == "Failure_Status":
                agg[col] = "max"
            else:
                agg[col] = "mean"
        resampled = frame.resample(f"{interval_ms}ms").agg(agg)
        resampled = resampled.ffill().bfill()
        resampled = resampled.reset_index()
        return resampled

    def process_single_csv_flight(self, csv_path: Path) -> Optional[Dict[str, object]]:
        stem = csv_path.stem
        flight_type, is_failure = self.get_flight_type(stem)
        if is_failure is None:
            self.stats["skipped_flights"] = int(self.stats["skipped_flights"]) + 1
            print(f"[SKIP] {stem} has no reliable ground-truth tag.")
            return None

        merged = self.load_merged_simulation_csv(csv_path)
        if merged is None or len(merged) == 0:
            self.stats["skipped_flights"] = int(self.stats["skipped_flights"]) + 1
            return None

        merged = merged.ffill().bfill()
        merged = self.create_failure_labels(merged, is_failure)
        if "fault_flag" in merged.columns:
            merged = merged.drop(columns=["fault_flag"])
        merged = self.resample_to_frequency(merged)

        phase_features = self.derive_phase_features(merged)
        phase_outputs = self.generate_phase_priors(phase_features)

        drop_meta = {"timestamp", "Failure_Status"}
        sensor_feature_columns = [c for c in merged.columns if c not in drop_meta]

        self.stats["usable_flights"] = int(self.stats["usable_flights"]) + 1
        if is_failure:
            self.stats["failure_flights"] = int(self.stats["failure_flights"]) + 1
        else:
            self.stats["normal_flights"] = int(self.stats["normal_flights"]) + 1

        trigger_ts = None
        if is_failure:
            active = merged["Failure_Status"].to_numpy() > 0
            if active.any():
                trigger_ts = merged.loc[active, "timestamp"].iloc[0]

        return {
            "flight_name": stem,
            "flight_type": flight_type,
            "is_failure": is_failure,
            "failure_trigger_time": trigger_ts.isoformat() if trigger_ts is not None else None,
            "data": merged,
            "phase_features": phase_features,
            "phase_outputs": phase_outputs,
            "feature_columns": sensor_feature_columns,
        }

    def run_preprocessing(self) -> None:
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(f"dataset_root does not exist: {self.dataset_root}")

        print("[INFO] PG-MGAT preprocessing (dataset_raw_16)")
        print(f"[INFO] dataset_root: {self.dataset_root}")
        print(f"[INFO] output_dir  : {self.output_dir}")
        print("=" * 80)

        normal_dir = self.dataset_root / "normal"
        abnormal_dir = self.dataset_root / "abnormal"
        if not normal_dir.is_dir() or not abnormal_dir.is_dir():
            raise FileNotFoundError("Expected dataset_raw_16/normal and dataset_raw_16/abnormal")

        flights: List[Dict[str, object]] = []
        for csv_path in tqdm(sorted(normal_dir.glob("*.csv")), desc="normal flights"):
            r = self.process_single_csv_flight(csv_path)
            if r is not None:
                flights.append(r)
        for csv_path in tqdm(sorted(abnormal_dir.glob("*.csv")), desc="abnormal flights"):
            r = self.process_single_csv_flight(csv_path)
            if r is not None:
                flights.append(r)

        if not flights:
            raise ValueError("No flights were processed successfully.")

        data_dict = self.split_and_prepare(flights)
        self.save_processed_data(data_dict)
        print("=" * 80)
        print("[INFO] Preprocessing complete.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PG-MGAT preprocessing for dataset_raw_16")
    p.add_argument("--dataset_root", type=str, default="dataset_raw_16", help="Folder with normal/ and abnormal/")
    p.add_argument("--output_dir", type=str, default="Data_PG_MGAT_dataset_raw_16", help="Output tensors directory")
    p.add_argument("--target_freq", type=int, default=10, help="Resample Hz")
    p.add_argument("--window_size", type=int, default=25)
    p.add_argument("--graph_seq_len", type=int, default=8)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--random_seed", type=int, default=2024)
    p.add_argument("--feature_presence_threshold", type=float, default=0.5)
    p.add_argument("--phase_smooth_lambda", type=float, default=0.60)
    p.add_argument("--phase_rule_blend_eta", type=float, default=0.35)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    pre = DatasetRaw16Preprocessor(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        target_freq=args.target_freq,
        window_size=args.window_size,
        graph_seq_len=args.graph_seq_len,
        stride=args.stride,
        val_ratio=args.val_ratio,
        random_seed=args.random_seed,
        feature_presence_threshold=args.feature_presence_threshold,
        phase_smooth_lambda=args.phase_smooth_lambda,
        phase_rule_blend_eta=args.phase_rule_blend_eta,
    )
    pre.run_preprocessing()


if __name__ == "__main__":
    main()
