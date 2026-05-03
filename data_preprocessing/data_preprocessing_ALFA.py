#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PG-MGAT-oriented UAV data preprocessing.

This script keeps the original multi-file flight parsing workflow, but upgrades
the outputs for the current method:

1. Flight-level train/val split on normal flights.
2. Rule-based phase weak labels with causal smoothing.
3. Two-scale samples: graph-sequence length Lg and window length Lw.
4. Separate next-step targets and anomaly labels.
5. New outputs written to a dedicated directory.
"""

import argparse
import json
import pickle
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore")

PHASE_NAMES = ["takeoff", "cruise", "landing"]


class UAVDataPreprocessor:
    """Preprocess raw UAV flight folders for the PG-MGAT pipeline."""

    def __init__(
        self,
        processed_dir: str = "processed",
        output_dir: str = "Data_PG_MGAT",
        target_freq: int = 10,
        window_size: int = 25,
        graph_seq_len: int = 8,
        stride: int = 1,
        val_ratio: float = 0.2,
        random_seed: int = 2024,
        feature_presence_threshold: float = 0.5,
        phase_smooth_lambda: float = 0.60,
        phase_rule_blend_eta: float = 0.35,
    ):
        self.processed_dir = Path(processed_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.target_freq = target_freq
        self.window_size = window_size
        self.graph_seq_len = graph_seq_len
        self.stride = stride
        self.val_ratio = val_ratio
        self.random_seed = random_seed
        self.feature_presence_threshold = feature_presence_threshold
        self.phase_smooth_lambda = phase_smooth_lambda
        self.phase_rule_blend_eta = phase_rule_blend_eta

        self.phase_feature_columns = [
            "phase_altitude",
            "phase_delta_h",
            "phase_vertical_speed",
            "phase_speed",
            "phase_throttle",
            "phase_pitch",
            "phase_roll",
            "phase_heading_rate",
        ]

        self.stats: Dict[str, object] = {
            "usable_flights": 0,
            "skipped_flights": 0,
            "normal_flights": 0,
            "failure_flights": 0,
            "train_flights": 0,
            "val_flights": 0,
            "test_flights": 0,
            "train_samples": 0,
            "val_samples": 0,
            "test_samples": 0,
            "feature_count": 0,
        }

    @staticmethod
    def _sanitize_name(name: str) -> str:
        cleaned = name.replace("field.", "")
        cleaned = cleaned.replace("%", "")
        cleaned = cleaned.replace(".", "_")
        cleaned = cleaned.replace("/", "_")
        while "__" in cleaned:
            cleaned = cleaned.replace("__", "_")
        return cleaned.strip("_")

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x, axis=1, keepdims=True)
        ex = np.exp(x)
        denom = np.clip(ex.sum(axis=1, keepdims=True), 1e-8, None)
        return ex / denom

    @staticmethod
    def _robust_zscore(values: np.ndarray) -> np.ndarray:
        values = values.astype(np.float64, copy=False)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        if mad > 1e-8:
            scale = 1.4826 * mad
        else:
            scale = values.std()
            if scale <= 1e-8:
                scale = 1.0
        return (values - median) / scale

    @staticmethod
    def _normalize_prob_rows(arr: np.ndarray) -> np.ndarray:
        row_sum = np.clip(arr.sum(axis=1, keepdims=True), 1e-8, None)
        return arr / row_sum

    def get_flight_type(self, folder_name: str) -> Tuple[str, Optional[bool]]:
        """Return (flight_type, is_failure). None means skip this flight."""
        name = folder_name.lower()

        if "no_ground_truth" in name:
            return "unknown", None
        if "no_failure" in name:
            return "normal", False
        if "engine_failure" in name:
            return "engine_failure", True
        if "aileron" in name:
            return "aileron_failure", True
        if "elevator_failure" in name:
            return "elevator_failure", True
        if "rudder" in name:
            return "rudder_failure", True
        if "failure" in name:
            return "other_failure", True
        return "unknown", None

    def load_csv_data(self, csv_path: Path) -> Optional[pd.DataFrame]:
        """Load a CSV file and add a datetime timestamp column."""
        try:
            df = pd.read_csv(csv_path, on_bad_lines="skip", encoding="utf-8")
            if len(df) == 0 or "%time" not in df.columns:
                return None
            df["timestamp"] = pd.to_datetime(df["%time"], unit="ns", errors="coerce")
            df = df.drop(columns=["%time"])
            df = df.dropna(subset=["timestamp"])
            if len(df) == 0:
                return None
            return df
        except Exception as exc:
            print(f"[WARN] failed to read {csv_path.name}: {exc}")
            return None

    def _extract_from_map(
        self,
        df: pd.DataFrame,
        rename_map: Dict[str, str],
    ) -> pd.DataFrame:
        data = {}
        for src, dst in rename_map.items():
            if src in df.columns and pd.api.types.is_numeric_dtype(df[src]):
                data[dst] = df[src].astype(np.float64).to_numpy()

        if not data:
            return pd.DataFrame()

        out = pd.DataFrame(data)
        out["timestamp"] = df["timestamp"].to_numpy()
        return out

    def _extract_by_keywords(
        self,
        df: pd.DataFrame,
        include_keywords: List[str],
        prefix: Optional[str] = None,
        exclude_keywords: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        numeric_cols = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if col != "timestamp"
        ]

        data = {}
        for col in numeric_cols:
            lower_col = col.lower()
            if exclude_keywords and any(k in lower_col for k in exclude_keywords):
                continue
            if any(k in lower_col for k in include_keywords):
                name = self._sanitize_name(col)
                if prefix:
                    name = f"{prefix}_{name}"
                data[name] = df[col].astype(np.float64).to_numpy()

        if not data:
            return pd.DataFrame()

        out = pd.DataFrame(data)
        out["timestamp"] = df["timestamp"].to_numpy()
        return out

    def extract_core_features(self, df: pd.DataFrame, file_name: str) -> pd.DataFrame:
        """Extract curated sensor features from a single raw topic file."""
        name = file_name.lower()

        if "diagnostics" in name or "mavlink" in name or "time_reference" in name:
            return pd.DataFrame()
        if "state" in name or "setpoint_raw" in name or "raw_fix" in name:
            return pd.DataFrame()
        if "imu-data_raw" in name or "imu-mag" in name or "imu-temperature" in name:
            return pd.DataFrame()
        if "atm_pressure" in name or "path_dev" in name or "mavctrl-rpy" in name:
            return pd.DataFrame()
        if "rc-in" in name:
            return pd.DataFrame()

        if "mavros-imu-data" in name:
            return self._extract_by_keywords(
                df,
                include_keywords=["orientation", "angular_velocity", "linear_acceleration"],
                prefix="imu",
                exclude_keywords=["covariance"],
            )

        if "mavros-local_position-odom" in name:
            rename_map = {
                "field.pose.pose.position.x": "odom_position_x",
                "field.pose.pose.position.y": "odom_position_y",
                "field.pose.pose.position.z": "odom_position_z",
                "field.twist.twist.linear.x": "odom_velocity_x",
                "field.twist.twist.linear.y": "odom_velocity_y",
                "field.twist.twist.linear.z": "odom_velocity_z",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-nav_info-errors" in name:
            rename_map = {
                "field.alt_error": "nav_error_alt",
                "field.aspd_error": "nav_error_airspeed",
                "field.xtrack_error": "nav_error_xtrack",
                "field.wp_dist": "nav_wp_dist",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-nav_info-airspeed" in name:
            rename_map = {
                "field.commanded": "nav_airspeed_commanded",
                "field.measured": "nav_airspeed_measured",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-nav_info-pitch" in name:
            rename_map = {
                "field.commanded": "nav_pitch_commanded",
                "field.measured": "nav_pitch_measured",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-nav_info-roll" in name:
            rename_map = {
                "field.commanded": "nav_roll_commanded",
                "field.measured": "nav_roll_measured",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-nav_info-yaw" in name:
            rename_map = {
                "field.commanded": "nav_yaw_commanded",
                "field.measured": "nav_yaw_measured",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-nav_info-velocity" in name:
            rename_map = {
                "field.des_x": "nav_velocity_des_x",
                "field.des_y": "nav_velocity_des_y",
                "field.des_z": "nav_velocity_des_z",
                "field.meas_x": "nav_velocity_meas_x",
                "field.meas_y": "nav_velocity_meas_y",
                "field.meas_z": "nav_velocity_meas_z",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-vfr_hud" in name:
            rename_map = {
                "field.airspeed": "vfr_hud_airspeed",
                "field.groundspeed": "vfr_hud_groundspeed",
                "field.heading": "vfr_hud_heading",
                "field.throttle": "vfr_hud_throttle",
                "field.altitude": "vfr_hud_altitude",
                "field.climb": "vfr_hud_climb",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-wind_estimation" in name:
            rename_map = {
                "field.twist.linear.x": "wind_linear_x",
                "field.twist.linear.y": "wind_linear_y",
                "field.twist.linear.z": "wind_linear_z",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-battery" in name:
            rename_map = {
                "field.voltage": "battery_voltage",
                "field.current": "battery_current",
                "field.percentage": "battery_percentage",
            }
            return self._extract_from_map(df, rename_map)

        if "mavros-global_position-rel_alt" in name:
            rename_map = {"field.data": "rel_altitude"}
            return self._extract_from_map(df, rename_map)

        if "mavros-global_position-compass_hdg" in name:
            rename_map = {"field.data": "compass_heading"}
            return self._extract_from_map(df, rename_map)

        if "mavros-global_position-global" in name:
            rename_map = {
                "field.latitude": "gps_latitude",
                "field.longitude": "gps_longitude",
                "field.altitude": "gps_altitude",
            }
            return self._extract_from_map(df, rename_map)

        return pd.DataFrame()

    def resample_to_frequency(self, df: pd.DataFrame) -> pd.DataFrame:
        """Resample a merged flight table to the target frequency."""
        if len(df) == 0:
            return df

        frame = df.copy()
        frame = frame.sort_values("timestamp")
        frame = frame.set_index("timestamp")

        interval_ms = int(round(1000 / self.target_freq))
        resampled = frame.resample(f"{interval_ms}ms").mean()
        resampled = resampled.ffill().bfill()
        resampled = resampled.reset_index()
        return resampled

    def load_failure_trigger_time(self, flight_folder: Path) -> Optional[pd.Timestamp]:
        """Use failure_status topic files when they exist."""
        status_files = sorted(flight_folder.glob("*failure_status*.csv"))

        for status_file in status_files:
            df = self.load_csv_data(status_file)
            if df is None or "field.data" not in df.columns:
                continue
            active = pd.to_numeric(df["field.data"], errors="coerce").fillna(0.0) > 0
            if not active.any():
                continue
            trigger_ts = df.loc[active, "timestamp"].iloc[0]
            if pd.notna(trigger_ts):
                return trigger_ts

        return None

    def create_failure_status(
        self,
        df: pd.DataFrame,
        is_failure: bool,
        failure_trigger_time: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """Create anomaly labels using trigger time if available."""
        frame = df.copy()

        if not is_failure:
            frame["Failure_Status"] = 0
            return frame

        if failure_trigger_time is None:
            middle_idx = len(frame) // 2
            failure_trigger_time = frame["timestamp"].iloc[middle_idx]

        frame["Failure_Status"] = (frame["timestamp"] >= failure_trigger_time).astype(int)
        return frame

    @staticmethod
    def _first_available_series(
        df: pd.DataFrame,
        candidates: List[str],
    ) -> pd.Series:
        for col in candidates:
            if col in df.columns:
                series = pd.to_numeric(df[col], errors="coerce")
                if not series.isna().all():
                    return series
        return pd.Series(np.nan, index=df.index, dtype=np.float64)

    def derive_phase_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive phase-rule variables from the merged raw flight table."""
        out = pd.DataFrame(index=df.index)

        altitude = self._first_available_series(
            df,
            ["rel_altitude", "vfr_hud_altitude", "gps_altitude", "odom_position_z"],
        )
        vertical_speed = self._first_available_series(
            df,
            ["vfr_hud_climb", "nav_velocity_meas_z", "odom_velocity_z"],
        )
        speed = self._first_available_series(
            df,
            ["nav_airspeed_measured", "vfr_hud_airspeed", "vfr_hud_groundspeed"],
        )
        if speed.isna().all():
            vx = self._first_available_series(df, ["odom_velocity_x", "nav_velocity_meas_x"])
            vy = self._first_available_series(df, ["odom_velocity_y", "nav_velocity_meas_y"])
            vz = self._first_available_series(df, ["odom_velocity_z", "nav_velocity_meas_z"])
            speed = np.sqrt(np.square(vx) + np.square(vy) + np.square(vz))
            speed = pd.Series(speed, index=df.index, dtype=np.float64)

        throttle = self._first_available_series(df, ["vfr_hud_throttle"])
        pitch = self._first_available_series(df, ["nav_pitch_measured", "vfr_hud_pitch"])
        roll = self._first_available_series(df, ["nav_roll_measured", "vfr_hud_roll"])
        heading = self._first_available_series(
            df,
            ["vfr_hud_heading", "compass_heading", "nav_yaw_measured"],
        )

        altitude = altitude.ffill().bfill().fillna(0.0)
        vertical_speed = vertical_speed.ffill().bfill().fillna(0.0)
        speed = speed.ffill().bfill().fillna(0.0)
        throttle = throttle.ffill().bfill().fillna(0.0)
        pitch = pitch.ffill().bfill().fillna(0.0)
        roll = roll.ffill().bfill().fillna(0.0)
        heading = heading.ffill().bfill().fillna(0.0)

        dt = df["timestamp"].diff().dt.total_seconds()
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

    def generate_phase_priors(self, phase_features: pd.DataFrame) -> pd.DataFrame:
        """Generate rule priors and smoothed weak phase priors."""
        z_altitude = self._robust_zscore(phase_features["phase_altitude"].to_numpy())
        z_delta_h = self._robust_zscore(phase_features["phase_delta_h"].to_numpy())
        z_vz = self._robust_zscore(phase_features["phase_vertical_speed"].to_numpy())
        z_speed = self._robust_zscore(phase_features["phase_speed"].to_numpy())
        z_throttle = self._robust_zscore(phase_features["phase_throttle"].to_numpy())
        z_pitch = self._robust_zscore(phase_features["phase_pitch"].to_numpy())
        z_roll = self._robust_zscore(phase_features["phase_roll"].to_numpy())
        z_heading_rate = self._robust_zscore(phase_features["phase_heading_rate"].to_numpy())

        scores_takeoff = (
            1.40 * z_vz
            + 1.10 * z_delta_h
            + 0.85 * z_throttle
            + 0.50 * z_pitch
            + 0.35 * z_speed
            - 0.20 * np.abs(z_roll)
        )
        scores_cruise = (
            1.00 * z_speed
            + 0.35 * z_altitude
            - 1.25 * np.abs(z_vz)
            - 1.00 * np.abs(z_delta_h)
            - 0.60 * np.abs(z_pitch)
            - 0.60 * np.abs(z_roll)
            - 0.50 * np.abs(z_heading_rate)
        )
        scores_landing = (
            -1.40 * z_vz
            - 1.10 * z_delta_h
            - 0.65 * z_throttle
            - 0.55 * z_speed
            - 0.45 * z_altitude
            - 0.20 * z_pitch
        )

        rule_scores = np.column_stack([scores_takeoff, scores_cruise, scores_landing])
        rule_probs = self._softmax(rule_scores)

        smooth_probs = np.empty_like(rule_probs)
        smooth_probs[0] = rule_probs[0]
        lam = self.phase_smooth_lambda
        for idx in range(1, len(rule_probs)):
            smooth_probs[idx] = lam * rule_probs[idx] + (1.0 - lam) * smooth_probs[idx - 1]
        smooth_probs = self._normalize_prob_rows(smooth_probs)

        eta = self.phase_rule_blend_eta
        phase_priors = eta * rule_probs + (1.0 - eta) * smooth_probs
        phase_priors = self._normalize_prob_rows(phase_priors)

        phase_id = np.argmax(phase_priors, axis=1)

        out = pd.DataFrame(
            {
                "rule_takeoff": rule_probs[:, 0],
                "rule_cruise": rule_probs[:, 1],
                "rule_landing": rule_probs[:, 2],
                "smooth_takeoff": smooth_probs[:, 0],
                "smooth_cruise": smooth_probs[:, 1],
                "smooth_landing": smooth_probs[:, 2],
                "phase_takeoff": phase_priors[:, 0],
                "phase_cruise": phase_priors[:, 1],
                "phase_landing": phase_priors[:, 2],
                "phase_id": phase_id.astype(np.int64),
            },
            index=phase_features.index,
        )
        out["phase_name"] = [PHASE_NAMES[idx] for idx in phase_id]
        return out

    def process_single_flight(self, flight_folder: Path) -> Optional[Dict[str, object]]:
        """Load, merge, resample, and annotate one flight folder."""
        flight_name = flight_folder.name
        flight_type, is_failure = self.get_flight_type(flight_name)

        if is_failure is None:
            self.stats["skipped_flights"] = int(self.stats["skipped_flights"]) + 1
            print(f"[SKIP] {flight_name} has no reliable ground-truth tag.")
            return None

        csv_files = sorted(flight_folder.glob("*.csv"))
        if not csv_files:
            self.stats["skipped_flights"] = int(self.stats["skipped_flights"]) + 1
            print(f"[SKIP] {flight_name} has no CSV files.")
            return None

        extracted_frames: List[pd.DataFrame] = []
        for csv_file in csv_files:
            df = self.load_csv_data(csv_file)
            if df is None or len(df) == 0:
                continue
            features = self.extract_core_features(df, csv_file.name)
            if len(features) > 0:
                extracted_frames.append(features)

        if not extracted_frames:
            self.stats["skipped_flights"] = int(self.stats["skipped_flights"]) + 1
            print(f"[SKIP] {flight_name} produced no usable features.")
            return None

        merged = extracted_frames[0]
        for idx, frame in enumerate(extracted_frames[1:], start=1):
            merged = pd.merge(
                merged,
                frame,
                on="timestamp",
                how="outer",
                suffixes=("", f"_dup{idx}"),
            )

        merged = merged.sort_values("timestamp").reset_index(drop=True)
        duplicate_cols = [col for col in merged.columns if "_dup" in col]
        if duplicate_cols:
            merged = merged.drop(columns=duplicate_cols)
        merged = merged.ffill().bfill()
        merged = self.resample_to_frequency(merged)

        failure_trigger_time = None
        if is_failure:
            failure_trigger_time = self.load_failure_trigger_time(flight_folder)
        merged = self.create_failure_status(merged, is_failure, failure_trigger_time)

        phase_features = self.derive_phase_features(merged)
        phase_outputs = self.generate_phase_priors(phase_features)

        sensor_feature_columns = [
            col for col in merged.columns if col not in {"timestamp", "Failure_Status"}
        ]

        self.stats["usable_flights"] = int(self.stats["usable_flights"]) + 1
        if is_failure:
            self.stats["failure_flights"] = int(self.stats["failure_flights"]) + 1
        else:
            self.stats["normal_flights"] = int(self.stats["normal_flights"]) + 1

        return {
            "flight_name": flight_name,
            "flight_type": flight_type,
            "is_failure": is_failure,
            "failure_trigger_time": (
                failure_trigger_time.isoformat() if failure_trigger_time is not None else None
            ),
            "data": merged,
            "phase_features": phase_features,
            "phase_outputs": phase_outputs,
            "feature_columns": sensor_feature_columns,
        }

    def select_common_features(self, flights: List[Dict[str, object]]) -> List[str]:
        """Select stable input features from the normal-flight pool."""
        feature_counts: Dict[str, int] = {}
        for flight in flights:
            for col in flight["feature_columns"]:
                feature_counts[col] = feature_counts.get(col, 0) + 1

        required_count = max(1, int(np.ceil(len(flights) * self.feature_presence_threshold)))
        selected = [
            col for col, count in feature_counts.items() if count >= required_count
        ]
        selected.sort()
        return selected

    def split_normal_flights(
        self,
        normal_flights: List[Dict[str, object]],
    ) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
        """Split normal flights into train/val at the flight level."""
        if len(normal_flights) <= 1:
            return normal_flights, []

        rng = np.random.default_rng(self.random_seed)
        indices = np.arange(len(normal_flights))
        rng.shuffle(indices)

        val_count = max(1, int(round(len(normal_flights) * self.val_ratio)))
        val_count = min(val_count, len(normal_flights) - 1)

        val_idx = set(indices[:val_count].tolist())
        train_flights = [flight for idx, flight in enumerate(normal_flights) if idx not in val_idx]
        val_flights = [flight for idx, flight in enumerate(normal_flights) if idx in val_idx]
        return train_flights, val_flights

    def align_feature_frame(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
    ) -> pd.DataFrame:
        """Align one flight to the shared feature schema."""
        aligned = pd.DataFrame(index=df.index)
        for col in feature_columns:
            if col in df.columns:
                aligned[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                aligned[col] = np.nan

        aligned = aligned.replace([np.inf, -np.inf], np.nan)
        aligned = aligned.ffill().bfill()
        return aligned

    def compute_feature_fill_values(
        self,
        train_flights: List[Dict[str, object]],
        feature_columns: List[str],
    ) -> Dict[str, float]:
        """Use training-normal medians to fill remaining missing values."""
        frames = []
        for flight in train_flights:
            frames.append(self.align_feature_frame(flight["data"], feature_columns))

        concat = pd.concat(frames, axis=0, ignore_index=True)
        fill_values = concat.median(axis=0, skipna=True).to_dict()
        for col in feature_columns:
            value = fill_values.get(col, 0.0)
            if not np.isfinite(value):
                fill_values[col] = 0.0
            else:
                fill_values[col] = float(value)
        return fill_values

    def fit_feature_scaler(
        self,
        train_flights: List[Dict[str, object]],
        feature_columns: List[str],
        fill_values: Dict[str, float],
    ) -> StandardScaler:
        """Fit a scaler using only training-normal raw features."""
        frames = []
        fill_series = pd.Series(fill_values)
        for flight in train_flights:
            aligned = self.align_feature_frame(flight["data"], feature_columns)
            aligned = aligned.fillna(fill_series).fillna(0.0)
            frames.append(aligned)

        concat = pd.concat(frames, axis=0, ignore_index=True)
        scaler = StandardScaler()
        scaler.fit(concat.to_numpy(dtype=np.float64))
        return scaler

    def prepare_flight_for_model(
        self,
        flight: Dict[str, object],
        feature_columns: List[str],
        fill_values: Dict[str, float],
        scaler: StandardScaler,
    ) -> Dict[str, object]:
        """Create standardized sensor frame plus aligned phase tables."""
        sensor_frame = self.align_feature_frame(flight["data"], feature_columns)
        fill_series = pd.Series(fill_values)
        sensor_frame = sensor_frame.fillna(fill_series).fillna(0.0)

        scaled_values = scaler.transform(sensor_frame.to_numpy(dtype=np.float64))
        scaled_frame = pd.DataFrame(scaled_values, columns=feature_columns, index=sensor_frame.index)

        timestamps = flight["data"]["timestamp"].astype("datetime64[ns]").reset_index(drop=True)
        labels = flight["data"]["Failure_Status"].astype(np.int64).reset_index(drop=True)
        phase_features = flight["phase_features"].reset_index(drop=True)
        phase_outputs = flight["phase_outputs"].reset_index(drop=True)

        return {
            "flight_name": flight["flight_name"],
            "flight_type": flight["flight_type"],
            "is_failure": flight["is_failure"],
            "failure_trigger_time": flight["failure_trigger_time"],
            "timestamps": timestamps,
            "sensor_frame": scaled_frame.reset_index(drop=True),
            "labels": labels,
            "phase_features": phase_features,
            "phase_outputs": phase_outputs,
        }

    def build_phase_window_dataset(
        self,
        prepared_flight: Dict[str, object],
    ) -> Dict[str, np.ndarray]:
        """Build single-window samples for phase-branch pretraining."""
        sensor_values = prepared_flight["sensor_frame"].to_numpy(dtype=np.float32)
        phase_values = prepared_flight["phase_outputs"][
            ["phase_takeoff", "phase_cruise", "phase_landing"]
        ].to_numpy(dtype=np.float32)
        rule_values = prepared_flight["phase_outputs"][
            ["rule_takeoff", "rule_cruise", "rule_landing"]
        ].to_numpy(dtype=np.float32)
        timestamps = prepared_flight["timestamps"].astype("int64").to_numpy()

        windows = []
        phase_targets = []
        rule_targets = []
        time_targets = []

        for end_idx in range(self.window_size - 1, len(sensor_values), self.stride):
            start_idx = end_idx - self.window_size + 1
            windows.append(sensor_values[start_idx : end_idx + 1])
            phase_targets.append(phase_values[end_idx])
            rule_targets.append(rule_values[end_idx])
            time_targets.append(timestamps[end_idx])

        if not windows:
            return {
                "phase_windows": np.empty((0, self.window_size, sensor_values.shape[1]), dtype=np.float32),
                "phase_priors": np.empty((0, 3), dtype=np.float32),
                "phase_rule_priors": np.empty((0, 3), dtype=np.float32),
                "phase_times": np.empty((0,), dtype=np.int64),
            }

        return {
            "phase_windows": np.asarray(windows, dtype=np.float32),
            "phase_priors": np.asarray(phase_targets, dtype=np.float32),
            "phase_rule_priors": np.asarray(rule_targets, dtype=np.float32),
            "phase_times": np.asarray(time_targets, dtype=np.int64),
        }

    def build_prediction_samples(
        self,
        prepared_flight: Dict[str, object],
    ) -> Dict[str, np.ndarray]:
        """Build [Lg, Lw, N] samples aligned to next-step prediction."""
        sensor_values = prepared_flight["sensor_frame"].to_numpy(dtype=np.float32)
        labels = prepared_flight["labels"].to_numpy(dtype=np.int64)
        timestamps = prepared_flight["timestamps"].astype("int64").to_numpy()

        phase_values = prepared_flight["phase_outputs"][
            ["phase_takeoff", "phase_cruise", "phase_landing"]
        ].to_numpy(dtype=np.float32)
        rule_values = prepared_flight["phase_outputs"][
            ["rule_takeoff", "rule_cruise", "rule_landing"]
        ].to_numpy(dtype=np.float32)

        sequences = []
        targets = []
        target_labels = []
        phase_priors = []
        phase_targets = []
        phase_rule_targets = []
        context_times = []
        target_times = []

        min_current_idx = self.window_size + self.graph_seq_len - 2
        max_current_idx = len(sensor_values) - 2

        for current_idx in range(min_current_idx, max_current_idx + 1, self.stride):
            context_windows = []
            context_phase = []
            context_time = []

            for tau in range(current_idx - self.graph_seq_len + 1, current_idx + 1):
                start_idx = tau - self.window_size + 1
                context_windows.append(sensor_values[start_idx : tau + 1])
                context_phase.append(phase_values[tau])
                context_time.append(timestamps[tau])

            next_idx = current_idx + 1

            sequences.append(context_windows)
            targets.append(sensor_values[next_idx])
            target_labels.append(labels[next_idx])
            phase_priors.append(context_phase)
            phase_targets.append(phase_values[next_idx])
            phase_rule_targets.append(rule_values[next_idx])
            context_times.append(context_time)
            target_times.append(timestamps[next_idx])

        feature_dim = sensor_values.shape[1]
        if not sequences:
            return {
                "sequences": np.empty(
                    (0, self.graph_seq_len, self.window_size, feature_dim),
                    dtype=np.float32,
                ),
                "targets": np.empty((0, feature_dim), dtype=np.float32),
                "labels": np.empty((0,), dtype=np.int64),
                "phase_priors": np.empty((0, self.graph_seq_len, 3), dtype=np.float32),
                "phase_targets": np.empty((0, 3), dtype=np.float32),
                "phase_rule_targets": np.empty((0, 3), dtype=np.float32),
                "context_times": np.empty((0, self.graph_seq_len), dtype=np.int64),
                "target_times": np.empty((0,), dtype=np.int64),
            }

        return {
            "sequences": np.asarray(sequences, dtype=np.float32),
            "targets": np.asarray(targets, dtype=np.float32),
            "labels": np.asarray(target_labels, dtype=np.int64),
            "phase_priors": np.asarray(phase_priors, dtype=np.float32),
            "phase_targets": np.asarray(phase_targets, dtype=np.float32),
            "phase_rule_targets": np.asarray(phase_rule_targets, dtype=np.float32),
            "context_times": np.asarray(context_times, dtype=np.int64),
            "target_times": np.asarray(target_times, dtype=np.int64),
        }

    def concat_sample_dicts(
        self,
        sample_dicts: List[Dict[str, np.ndarray]],
        sequence_shape: Tuple[int, ...],
    ) -> Dict[str, np.ndarray]:
        """Concatenate prediction datasets across flights."""
        if not sample_dicts:
            return {
                "sequences": np.empty(sequence_shape, dtype=np.float32),
                "targets": np.empty((0, sequence_shape[-1]), dtype=np.float32),
                "labels": np.empty((0,), dtype=np.int64),
                "phase_priors": np.empty((0, self.graph_seq_len, 3), dtype=np.float32),
                "phase_targets": np.empty((0, 3), dtype=np.float32),
                "phase_rule_targets": np.empty((0, 3), dtype=np.float32),
                "context_times": np.empty((0, self.graph_seq_len), dtype=np.int64),
                "target_times": np.empty((0,), dtype=np.int64),
            }

        keys = sample_dicts[0].keys()
        return {key: np.concatenate([item[key] for item in sample_dicts], axis=0) for key in keys}

    def concat_phase_dicts(
        self,
        phase_dicts: List[Dict[str, np.ndarray]],
        feature_dim: int,
    ) -> Dict[str, np.ndarray]:
        """Concatenate phase-window datasets across flights."""
        if not phase_dicts:
            return {
                "phase_windows": np.empty((0, self.window_size, feature_dim), dtype=np.float32),
                "phase_priors": np.empty((0, 3), dtype=np.float32),
                "phase_rule_priors": np.empty((0, 3), dtype=np.float32),
                "phase_times": np.empty((0,), dtype=np.int64),
            }

        keys = phase_dicts[0].keys()
        return {key: np.concatenate([item[key] for item in phase_dicts], axis=0) for key in keys}

    def export_feature_frame(
        self,
        prepared_flight: Dict[str, object],
    ) -> pd.DataFrame:
        """Export a human-readable table for one standardized flight."""
        frame = prepared_flight["sensor_frame"].copy()
        frame.insert(0, "timestamp", prepared_flight["timestamps"].astype("datetime64[ns]"))
        frame.insert(0, "flight_name", prepared_flight["flight_name"])
        frame["Failure_Status"] = prepared_flight["labels"].to_numpy()

        for col in self.phase_feature_columns:
            frame[col] = prepared_flight["phase_features"][col].to_numpy()

        for col in [
            "rule_takeoff",
            "rule_cruise",
            "rule_landing",
            "phase_takeoff",
            "phase_cruise",
            "phase_landing",
            "phase_id",
            "phase_name",
        ]:
            frame[col] = prepared_flight["phase_outputs"][col].to_numpy()

        return frame

    def split_and_prepare(self, flights: List[Dict[str, object]]) -> Dict[str, object]:
        """Prepare all train/val/test artifacts for PG-MGAT."""
        normal_flights = [flight for flight in flights if not flight["is_failure"]]
        failure_flights = [flight for flight in flights if flight["is_failure"]]

        if not normal_flights:
            raise ValueError("No normal flights available for training.")

        feature_columns = self.select_common_features(normal_flights)
        if not feature_columns:
            raise ValueError("No common feature columns were selected.")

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

    def save_main_split(self, prefix: str, data: Dict[str, np.ndarray]) -> None:
        """Save the main hierarchical prediction tensors for one split."""
        np.save(self.output_dir / f"{prefix}_sequences.npy", data["sequences"])
        np.save(self.output_dir / f"{prefix}_targets.npy", data["targets"])
        np.save(self.output_dir / f"{prefix}_labels.npy", data["labels"])
        np.save(self.output_dir / f"{prefix}_phase_priors.npy", data["phase_priors"])
        np.save(self.output_dir / f"{prefix}_phase_targets.npy", data["phase_targets"])
        np.save(self.output_dir / f"{prefix}_phase_rule_targets.npy", data["phase_rule_targets"])
        np.save(self.output_dir / f"{prefix}_context_times.npy", data["context_times"])
        np.save(self.output_dir / f"{prefix}_target_times.npy", data["target_times"])

    def save_phase_split(self, prefix: str, data: Dict[str, np.ndarray]) -> None:
        """Save flat window samples for the phase recognizer branch."""
        np.save(self.output_dir / f"{prefix}_phase_windows.npy", data["phase_windows"])
        np.save(self.output_dir / f"{prefix}_phase_window_priors.npy", data["phase_priors"])
        np.save(
            self.output_dir / f"{prefix}_phase_window_rule_priors.npy",
            data["phase_rule_priors"],
        )
        np.save(self.output_dir / f"{prefix}_phase_window_times.npy", data["phase_times"])

    def save_processed_data(self, data_dict: Dict[str, object]) -> None:
        """Persist all PG-MGAT preprocessing outputs."""
        feature_columns: List[str] = data_dict["feature_columns"]
        train_data = data_dict["train_data"]
        val_data = data_dict["val_data"]

        self.save_main_split("train", train_data)
        self.save_main_split("val", val_data)
        self.save_phase_split("train", data_dict["train_phase_data"])
        self.save_phase_split("val", data_dict["val_phase_data"])

        train_feature_frames = []
        for flight in data_dict["prepared_train"]:
            train_feature_frames.append(self.export_feature_frame(flight))
        if train_feature_frames:
            pd.concat(train_feature_frames, axis=0, ignore_index=True).to_csv(
                self.output_dir / "train_features.csv",
                index=False,
            )

        val_feature_frames = []
        for flight in data_dict["prepared_val"]:
            val_feature_frames.append(self.export_feature_frame(flight))
        if val_feature_frames:
            pd.concat(val_feature_frames, axis=0, ignore_index=True).to_csv(
                self.output_dir / "val_features.csv",
                index=False,
            )

        test_info = {"num_flights": 0, "flights": []}
        for flight_idx, (prepared_flight, sample_data) in enumerate(
            zip(data_dict["prepared_test"], data_dict["test_samples"])
        ):
            np.save(self.output_dir / f"test_sequences_flight_{flight_idx}.npy", sample_data["sequences"])
            np.save(self.output_dir / f"test_targets_flight_{flight_idx}.npy", sample_data["targets"])
            np.save(self.output_dir / f"test_labels_flight_{flight_idx}.npy", sample_data["labels"])
            np.save(
                self.output_dir / f"test_phase_priors_flight_{flight_idx}.npy",
                sample_data["phase_priors"],
            )
            np.save(
                self.output_dir / f"test_phase_targets_flight_{flight_idx}.npy",
                sample_data["phase_targets"],
            )
            np.save(
                self.output_dir / f"test_phase_rule_targets_flight_{flight_idx}.npy",
                sample_data["phase_rule_targets"],
            )
            np.save(
                self.output_dir / f"test_context_times_flight_{flight_idx}.npy",
                sample_data["context_times"],
            )
            np.save(
                self.output_dir / f"test_target_times_flight_{flight_idx}.npy",
                sample_data["target_times"],
            )

            export_df = self.export_feature_frame(prepared_flight)
            export_df.to_csv(self.output_dir / f"test_features_flight_{flight_idx}.csv", index=False)

            test_info["flights"].append(
                {
                    "flight_index": flight_idx,
                    "flight_name": prepared_flight["flight_name"],
                    "flight_type": prepared_flight["flight_type"],
                    "failure_trigger_time": prepared_flight["failure_trigger_time"],
                    "num_samples": int(sample_data["sequences"].shape[0]),
                }
            )

        test_info["num_flights"] = len(test_info["flights"])

        with open(self.output_dir / "feature_columns.json", "w", encoding="utf-8") as handle:
            json.dump(feature_columns, handle, indent=2, ensure_ascii=False)

        with open(self.output_dir / "phase_feature_columns.json", "w", encoding="utf-8") as handle:
            json.dump(data_dict["phase_feature_columns"], handle, indent=2, ensure_ascii=False)

        with open(self.output_dir / "feature_fill_values.json", "w", encoding="utf-8") as handle:
            json.dump(data_dict["fill_values"], handle, indent=2, ensure_ascii=False)

        split_info = {
            "train_flights": [flight["flight_name"] for flight in data_dict["train_flights"]],
            "val_flights": [flight["flight_name"] for flight in data_dict["val_flights"]],
            "test_flights": [flight["flight_name"] for flight in data_dict["failure_flights"]],
        }
        with open(self.output_dir / "flight_split.json", "w", encoding="utf-8") as handle:
            json.dump(split_info, handle, indent=2, ensure_ascii=False)

        with open(self.output_dir / "test_info.json", "w", encoding="utf-8") as handle:
            json.dump(test_info, handle, indent=2, ensure_ascii=False)

        preprocessing_config = {
            "processed_dir": str(self.processed_dir),
            "output_dir": str(self.output_dir),
            "target_freq": self.target_freq,
            "window_size": self.window_size,
            "graph_seq_len": self.graph_seq_len,
            "stride": self.stride,
            "val_ratio": self.val_ratio,
            "random_seed": self.random_seed,
            "feature_presence_threshold": self.feature_presence_threshold,
            "phase_smooth_lambda": self.phase_smooth_lambda,
            "phase_rule_blend_eta": self.phase_rule_blend_eta,
            "phase_names": PHASE_NAMES,
        }
        with open(self.output_dir / "preprocessing_config.json", "w", encoding="utf-8") as handle:
            json.dump(preprocessing_config, handle, indent=2, ensure_ascii=False)

        self.stats["preprocessing_time"] = datetime.now().isoformat()
        with open(self.output_dir / "preprocessing_stats.json", "w", encoding="utf-8") as handle:
            json.dump(self.stats, handle, indent=2, ensure_ascii=False)

        with open(self.output_dir / "feature_scaler.pkl", "wb") as handle:
            pickle.dump(data_dict["scaler"], handle)

        print("[OK] PG-MGAT preprocessing artifacts saved.")
        print(f"  output_dir: {self.output_dir}")
        print(f"  train_samples: {self.stats['train_samples']}")
        print(f"  val_samples: {self.stats['val_samples']}")
        print(f"  test_samples: {self.stats['test_samples']}")
        print(f"  feature_count: {self.stats['feature_count']}")

    def run_preprocessing(self) -> None:
        """Run the full PG-MGAT preprocessing pipeline."""
        if not self.processed_dir.exists():
            raise FileNotFoundError(f"processed_dir does not exist: {self.processed_dir}")

        print("[INFO] Starting PG-MGAT UAV preprocessing")
        print(f"[INFO] input_dir : {self.processed_dir}")
        print(f"[INFO] output_dir: {self.output_dir}")
        print("=" * 80)

        flight_folders = sorted([path for path in self.processed_dir.iterdir() if path.is_dir()])
        if not flight_folders:
            raise ValueError(f"No flight folders found in {self.processed_dir}")

        flights = []
        for flight_folder in tqdm(flight_folders, desc="processing flights"):
            result = self.process_single_flight(flight_folder)
            if result is not None:
                flights.append(result)

        if not flights:
            raise ValueError("No flights were processed successfully.")

        data_dict = self.split_and_prepare(flights)
        self.save_processed_data(data_dict)
        print("=" * 80)
        print("[INFO] Preprocessing complete.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PG-MGAT UAV data preprocessing")
    parser.add_argument("--processed_dir", type=str, default="processed", help="Raw processed flight folder")
    parser.add_argument("--output_dir", type=str, default="Data_PG_MGAT", help="New output directory")
    parser.add_argument("--target_freq", type=int, default=10, help="Target resample frequency in Hz")
    parser.add_argument("--window_size", type=int, default=25, help="History window length Lw")
    parser.add_argument("--graph_seq_len", type=int, default=8, help="Window-sequence length Lg")
    parser.add_argument("--stride", type=int, default=1, help="Stride for sample generation")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation ratio over normal flights")
    parser.add_argument("--random_seed", type=int, default=2024, help="Random seed")
    parser.add_argument(
        "--feature_presence_threshold",
        type=float,
        default=0.5,
        help="Feature presence threshold over normal flights",
    )
    parser.add_argument(
        "--phase_smooth_lambda",
        type=float,
        default=0.60,
        help="Causal smoothing weight for phase weak labels",
    )
    parser.add_argument(
        "--phase_rule_blend_eta",
        type=float,
        default=0.35,
        help="Blend weight between rule priors and smoothed priors",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    preprocessor = UAVDataPreprocessor(
        processed_dir=args.processed_dir,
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
    preprocessor.run_preprocessing()


if __name__ == "__main__":
    main()
