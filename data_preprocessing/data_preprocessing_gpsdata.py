#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PG-MGAT preprocessing for `gpsdata/` (No_Failure/*.csv, Failure/*.csv).

GPS CSVs use wide numeric features (PX4/EKF-style), `timestamp` in microseconds,
and `label` (0/1) on failure flights. This builds the same tensors as `data_preprocessing_ALFA.py`.

If only one normal file exists, it is split **in time** into train / val portions
(val_ratio) so validation calibration is non-empty (no random mixing of segments).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from data_preprocessing_ALFA import UAVDataPreprocessor

EXCLUDE_FROM_FEATURES: Set[str] = {
    "timestamp",
    "time_utc_usec",
    "label",
    "Failure_Status",
    "Failure",
}


def _sanitize_col(name: str) -> str:
    s = re.sub(r"[\[\]]", "_", name)
    s = s.replace("%", "").replace("/", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


class GPSDataPGMGATPreprocessor(UAVDataPreprocessor):
    """Load gpsdata layout and emit PG-MGAT tensors under output_dir."""

    def __init__(
        self,
        dataset_root: str = "gpsdata",
        output_dir: str = "Data_PG_MGAT_gpsdata",
        **kwargs,
    ):
        super().__init__(processed_dir=dataset_root, output_dir=output_dir, **kwargs)
        self.dataset_root = Path(dataset_root)

    def get_flight_type(self, name: str) -> Tuple[str, Optional[bool]]:
        lower = name.lower()
        if "failure" in lower or "jamming" in lower or "spoofing" in lower or "abnormal" in lower:
            return "gps_failure", True
        if "benign" in lower or "normal" in lower or "no_failure" in lower:
            return "gps_normal", False
        return "gps_unknown", None

    def _numeric_feature_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep numeric columns only; drop excluded / leaky columns."""
        out = {}
        for col in df.columns:
            c = _sanitize_col(col)
            if c in EXCLUDE_FROM_FEATURES or col in EXCLUDE_FROM_FEATURES:
                continue
            if c == "timestamp":
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            out[c] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
        return pd.DataFrame(out)

    def derive_phase_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Phase proxies from GPS/EKF columns (names after sanitize)."""
        out = pd.DataFrame(index=df.index)

        def col(*names: str) -> pd.Series:
            for n in names:
                if n in df.columns:
                    return pd.to_numeric(df[n], errors="coerce")
            return pd.Series(np.nan, index=df.index)

        altitude = col("alt_x", "alt_y", "rel_altitude")
        vertical_speed = col("vel_d_m_s", "vz")
        speed = col("vel_m_s")
        throttle = col("jamming_indicator", "noise_per_ms")
        pitch = col("ax")
        roll = col("ay")
        heading = col("cog_rad", "heading_y")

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

        return out.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)

    def resample_to_frequency(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) == 0:
            return df
        frame = df.sort_values("timestamp").set_index("timestamp")
        interval_ms = int(round(1000 / self.target_freq))
        agg: Dict[str, str] = {c: "mean" for c in frame.columns if c != "Failure_Status"}
        if "Failure_Status" in frame.columns:
            agg["Failure_Status"] = "max"
        resampled = frame.resample(f"{interval_ms}ms").agg(agg)
        resampled = resampled.ffill().bfill().reset_index()
        return resampled

    def load_gps_csv(self, csv_path: Path, is_failure: bool) -> Optional[pd.DataFrame]:
        try:
            raw = pd.read_csv(csv_path, encoding="utf-8")
        except UnicodeDecodeError:
            raw = pd.read_csv(csv_path, encoding="utf-8-sig")
        if len(raw) == 0:
            return None

        raw.columns = [_sanitize_col(c) for c in raw.columns]
        if "timestamp" not in raw.columns:
            print(f"[SKIP] {csv_path.name}: no timestamp column")
            return None

        ts = pd.to_numeric(raw["timestamp"], errors="coerce")
        raw = raw.assign(timestamp=pd.to_datetime(ts, unit="us"))
        raw = raw.dropna(subset=["timestamp"])

        feat = self._numeric_feature_frame(raw)
        feat["timestamp"] = raw["timestamp"].values

        if is_failure:
            if "label" in raw.columns:
                lab = pd.to_numeric(raw["label"], errors="coerce").fillna(0).astype(np.int64)
            else:
                lab = pd.Series(np.zeros(len(raw), dtype=np.int64))
            feat["Failure_Status"] = (lab > 0).astype(np.int64)
        else:
            feat["Failure_Status"] = 0

        feat = feat.sort_values("timestamp").reset_index(drop=True)
        return feat

    def build_flight_dict(self, csv_path: Path, is_failure: bool) -> Optional[Dict[str, object]]:
        stem = csv_path.stem
        merged = self.load_gps_csv(csv_path, is_failure)
        if merged is None or len(merged) < self.window_size + self.graph_seq_len + 2:
            print(f"[SKIP] {stem}: too few rows after load")
            return None

        merged = merged.ffill().bfill()
        merged = self.resample_to_frequency(merged)

        phase_features = self.derive_phase_features(merged)
        phase_outputs = self.generate_phase_priors(phase_features)

        drop_meta = {"timestamp", "Failure_Status"}
        sensor_cols = [c for c in merged.columns if c not in drop_meta]

        self.stats["usable_flights"] = int(self.stats["usable_flights"]) + 1
        if is_failure:
            self.stats["failure_flights"] = int(self.stats["failure_flights"]) + 1
        else:
            self.stats["normal_flights"] = int(self.stats["normal_flights"]) + 1

        return {
            "flight_name": stem,
            "flight_type": "failure" if is_failure else "normal",
            "is_failure": is_failure,
            "failure_trigger_time": None,
            "data": merged,
            "phase_features": phase_features,
            "phase_outputs": phase_outputs,
            "feature_columns": sensor_cols,
        }

    @staticmethod
    def _slice_flight(flight: Dict[str, object], start: int, end: int, new_name: str) -> Dict[str, object]:
        sl = slice(start, end)
        data = flight["data"].iloc[sl].reset_index(drop=True)
        pf = flight["phase_features"].iloc[sl].reset_index(drop=True)
        po = flight["phase_outputs"].iloc[sl].reset_index(drop=True)
        return {
            "flight_name": new_name,
            "flight_type": flight["flight_type"],
            "is_failure": flight["is_failure"],
            "failure_trigger_time": flight["failure_trigger_time"],
            "data": data,
            "phase_features": pf,
            "phase_outputs": po,
            "feature_columns": flight["feature_columns"],
        }

    def split_and_prepare(self, flights: List[Dict[str, object]]) -> Dict[str, object]:
        normal_flights = [f for f in flights if not f["is_failure"]]
        failure_flights = [f for f in flights if f["is_failure"]]
        if not normal_flights:
            raise ValueError("No normal flights available for training.")

        feature_columns = self.select_common_features(normal_flights)
        if not feature_columns:
            raise ValueError("No common feature columns were selected.")

        min_need = self.window_size + self.graph_seq_len + 5
        if len(normal_flights) == 1:
            nf = normal_flights[0]
            n = len(nf["data"])
            cut = int(round(n * (1.0 - self.val_ratio)))
            cut = max(min_need, min(cut, n - min_need))
            train_flights = [self._slice_flight(nf, 0, cut, f"{nf['flight_name']}_train")]
            val_flights = [self._slice_flight(nf, cut, n, f"{nf['flight_name']}_val")]
        else:
            train_flights, val_flights = self.split_normal_flights(normal_flights)

        fill_values = self.compute_feature_fill_values(train_flights, feature_columns)
        scaler = self.fit_feature_scaler(train_flights, feature_columns, fill_values)

        prepared_train = [
            self.prepare_flight_for_model(flight, feature_columns, fill_values, scaler)
            for flight in train_flights
        ]
        prepared_val = [
            self.prepare_flight_for_model(flight, feature_columns, fill_values, scaler)
            for flight in val_flights
        ]
        prepared_test = [
            self.prepare_flight_for_model(flight, feature_columns, fill_values, scaler)
            for flight in failure_flights
        ]

        train_samples = [self.build_prediction_samples(flight) for flight in prepared_train]
        val_samples = [self.build_prediction_samples(flight) for flight in prepared_val]
        test_samples = [self.build_prediction_samples(flight) for flight in prepared_test]

        train_phase_windows = [self.build_phase_window_dataset(flight) for flight in prepared_train]
        val_phase_windows = [self.build_phase_window_dataset(flight) for flight in prepared_val]

        feature_dim = len(feature_columns)
        empty_sequence_shape = (0, self.graph_seq_len, self.window_size, feature_dim)

        train_data = self.concat_sample_dicts(train_samples, empty_sequence_shape)
        val_data = self.concat_sample_dicts(val_samples, empty_sequence_shape)
        train_phase_data = self.concat_phase_dicts(train_phase_windows, feature_dim)
        val_phase_data = self.concat_phase_dicts(val_phase_windows, feature_dim)

        self.stats["train_flights"] = len(train_flights)
        self.stats["val_flights"] = len(val_flights)
        self.stats["test_flights"] = len(failure_flights)
        self.stats["train_samples"] = int(train_data["sequences"].shape[0])
        self.stats["val_samples"] = int(val_data["sequences"].shape[0])
        self.stats["test_samples"] = int(sum(item["sequences"].shape[0] for item in test_samples))
        self.stats["feature_count"] = len(feature_columns)

        return {
            "feature_columns": feature_columns,
            "phase_feature_columns": self.phase_feature_columns,
            "fill_values": fill_values,
            "scaler": scaler,
            "train_flights": train_flights,
            "val_flights": val_flights,
            "failure_flights": failure_flights,
            "prepared_train": prepared_train,
            "prepared_val": prepared_val,
            "prepared_test": prepared_test,
            "train_data": train_data,
            "val_data": val_data,
            "train_phase_data": train_phase_data,
            "val_phase_data": val_phase_data,
            "test_samples": test_samples,
        }

    def run_preprocessing(self) -> None:
        nf_dir = self.dataset_root / "No_Failure"
        ff_dir = self.dataset_root / "Failure"
        if not nf_dir.is_dir() or not ff_dir.is_dir():
            raise FileNotFoundError(f"Expected {nf_dir} and {ff_dir}")

        print("[INFO] PG-MGAT preprocessing (gpsdata)")
        print(f"[INFO] dataset_root: {self.dataset_root}")
        print(f"[INFO] output_dir  : {self.output_dir}")
        print("=" * 80)

        flights: List[Dict[str, object]] = []
        for csv_path in tqdm(sorted(nf_dir.glob("*.csv")), desc="No_Failure"):
            f = self.build_flight_dict(csv_path, is_failure=False)
            if f is not None:
                flights.append(f)
        for csv_path in tqdm(sorted(ff_dir.glob("*.csv")), desc="Failure"):
            f = self.build_flight_dict(csv_path, is_failure=True)
            if f is not None:
                flights.append(f)

        if not flights:
            raise ValueError("No flights processed")

        data_dict = self.split_and_prepare(flights)
        self.save_processed_data(data_dict)
        print("=" * 80)
        print("[INFO] Preprocessing complete.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PG-MGAT preprocessing for gpsdata/")
    p.add_argument("--dataset_root", type=str, default="gpsdata")
    p.add_argument("--output_dir", type=str, default="Data_PG_MGAT_gpsdata")
    p.add_argument("--target_freq", type=int, default=10)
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
    pre = GPSDataPGMGATPreprocessor(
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
