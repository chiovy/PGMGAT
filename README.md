# PGMGAT — Phase-Guided Multi-Graph GAT + Causal TCN (Anomaly Detection)

**[English README](README.md)**

This repository implements **multivariate time-series anomaly detection** built around **phase-guided multi-graph attention (PG-MGAT)** and a **causal temporal convolutional network (Causal TCN)**, with preprocessing, ablations, baselines, threshold tooling, and visualizations. It targets **UAV sensor / flight data** (ALFA, GPS, Raw16, etc.) but can extend to general multivariate series.

The repository includes:

- The **PGMGAT** model and **`pg_mgat_core.py`** at the repo root (multi-graph construction, phase-aware thresholds, scoring)
- **`baselines/`** with `model.py` for **MLP, BILSTM, LSTM, CNNLSTM, Transformer, BeatGAN, USAD, TranAD, OmniAnomaly**
- **`ablations/`** variants without GAT, without TCN, without phase prior, without weak phase labels in branches
- **`threshold/`** for cross-run threshold comparison and **`gpd_fit_from_scores.py`** (GPD tail visualization)
- **`Rada/`** radar charts for ALFA / GPSDATA / RAW16 from summary tables; **`util/`** for normalization and feature comparison plots

## Repository layout

The tree matches **files and directories present in this repository** (not listing every CSV under `dataset/`, `.git`, or caches).

```text
<repo-root>/                        # e.g. Project-PGMGAT after clone
├─ .gitignore
├─ requirements.txt
├─ README.md                        # This file (English)
├─ pg_mgat_core.py                 # Core: multi-graph, GAT branches, causal TCN, thresholds, phase helpers
├─ dataset/                         # Sample / packaged raw data for preprocessing
│  ├─ ALFA/
│  │  ├─ Train&val/                 # Flight CSVs for train+val splits
│  │  └─ test/                      # Held-out fault flights (CSV)
│  ├─ GPS/
│  │  ├─ Benign/                    # train.csv, val.csv
│  │  └─ test/                      # e.g. GPS Jamming.csv, GPS Spoofing.csv
│  └─ Raw16/
│     ├─ normal/                    # normal_01.csv … plus matching .mat
│     └─ abnormal/                  # abnormal_*.csv and matching .mat
├─ data_preprocessing/
│  ├─ data_preprocessing_ALFA.py    # ALFA multi-file UAV → tensor bundle (default dirs in script)
│  ├─ data_preprocessing_gpsdata.py # GPS wide tables (PX4/EKF-style cols, label) → tensor bundle
│  └─ data_preprocessing_dataset_raw_16.py  # Raw16-style single-table simulation CSV → tensor bundle
├─ PGMGAT/
│  ├─ train.py                      # Train PGMGAT
│  ├─ eval.py                       # Strict eval; load evaluation_report.json next to checkpoint
│  └─ model.py                      # Re-export PGMGAT
├─ ablations/
│  ├─ no_gat/model.py
│  ├─ no_tcn/model.py
│  ├─ no_phase/model.py
│  └─ no_weak_label/model.py
├─ baselines/
│  ├─ MLP/model.py
│  ├─ BILSTM/model.py               # folder name BILSTM (bidirectional LSTM baseline)
│  ├─ LSTM/model.py
│  ├─ CNNLSTM/model.py
│  ├─ Transformer/model.py
│  ├─ BeatGAN/model.py
│  ├─ USAD/model.py
│  ├─ TranAD/model.py
│  └─ OmniAnomaly/model.py
├─ Rada/
│  └─ build_radar_4metrics_by_dataset.py   # expects summary CSVs in the same folder (see below)
├─ threshold/
│  ├─ threshold_comparison.py
│  └─ gpd_fit_from_scores.py
└─ util/
   ├─ __init__.py
   ├─ normalization_utils.py
   └─ anomaly_visualization_utils.py
```

## Requirements

The stack is **PyTorch** plus **NumPy, SciPy, scikit-learn, pandas, matplotlib, tqdm**. Graph and TCN blocks are implemented with **`torch.nn` and `pg_mgat_core.py`** — **no torch-geometric**. **`minepy`** is optional (MIC-based graphs; a fallback is used if it is missing). Use **Python ≥ 3.10** (see `requirements.txt`).

```bash
cd <repo-root>
pip install -r requirements.txt
# Then install a torch build for your CUDA/CPU from https://pytorch.org/get-started/locally/
```

`PGMGAT/train.py` and `PGMGAT/eval.py` prepend the **repository root** (`Path(__file__).resolve().parents[1]`) to `sys.path` so **`pg_mgat_core.py`** can be imported. Keep **`PGMGAT/`** as a **direct child** of the repo root.

## Data preparation

### 1. `dataset/` layout in this repo

| Path | Contents |
|------|----------|
| `dataset/ALFA/Train&val/` | Multiple flight CSVs (normal + faults) for ALFA-style preprocessing and splits |
| `dataset/ALFA/test/` | Separate fault flights for testing |
| `dataset/GPS/Benign/` | `train.csv`, `val.csv` |
| `dataset/GPS/test/` | e.g. `GPS Jamming.csv`, `GPS Spoofing.csv` |
| `dataset/Raw16/normal/`, `dataset/Raw16/abnormal/` | Simulation series; **`.mat`** files alongside CSVs |

ALFA dataset: https://theairlab.org/alfa-dataset/ — respect each dataset’s license when using or redistributing.

### 2. Preprocessing → tensor bundle (example `Data_PG_MGAT`)

Run the matching script under **`data_preprocessing/`** to turn raw tables under **`dataset/`** into a **tensor directory** readable by **`PGMGAT/train.py`**. The **`UAVDataPreprocessor`** default is **`output_dir="Data_PG_MGAT"`** (override in CLI or code). **Train/val** files must include (see `PGMGATTrainer.load_data`):

- `feature_columns.json`
- `train_sequences.npy`, `train_targets.npy`, `train_phase_priors.npy`
- `val_sequences.npy`, `val_targets.npy`, `val_labels.npy`, `val_phase_priors.npy`, `val_phase_targets.npy`, `val_target_times.npy`

**Test / eval** (`PGMGAT/eval.py`) additionally expects, for example:

- `test_info.json` (or glob-based discovery per `test_sequences_flight_*.npy`)
- Per test flight: `test_sequences_flight_<idx>.npy`, `test_targets_flight_<idx>.npy`, `test_labels_flight_<idx>.npy`, `test_phase_priors_flight_<idx>.npy`, `test_phase_targets_flight_<idx>.npy`, `test_target_times_flight_<idx>.npy`

Exact naming follows what **`data_preprocessing_*.py`** writes and what **`eval.py`** loads.

### 3. Scripts vs. raw data

- **`data_preprocessing_ALFA.py`**: ALFA-style **multi-CSV flight folders** (example in this repo: `dataset/ALFA/`).
- **`data_preprocessing_gpsdata.py`**: **GPS wide tables** (docstring may mention `gpsdata/`; this repo uses **`dataset/GPS/`** — point **`--processed_dir`** / roots accordingly).
- **`data_preprocessing_dataset_raw_16.py`**: **`dataset/Raw16/`**-style single-table simulation CSV (includes parsing for Chinese time cells, etc.).

## Quick start

The examples assume a tensor folder **`Data_PG_MGAT`** exists **next to** `PGMGAT/` (i.e. under repo root). Change `--data_dir` if yours differs.

### 1. Train PGMGAT

```bash
cd <repo-root>/PGMGAT

python train.py \
  --data_dir ../Data_PG_MGAT \
  --output_dir ../models/pg_mgat_tcn \
  --batch_size 64 \
  --epochs 30 \
  --learning_rate 5e-4 \
  --device auto
```

On **Windows CMD**, replace trailing `\` with `^` or use a single line. **`--config path/to.json`** overrides fields from `get_default_config()`. Checkpoints and curves go under **`output_dir/<timestamp>/`**.

### 2. Evaluation

The checkpoint directory should contain **`evaluation_report.json`** from training (as expected by `eval.py`).

```bash
python eval.py \
  --model_path <path/to/best.pth> \
  --data_dir ../Data_PG_MGAT \
  --output_dir ../Images \
  --device auto \
  --threshold_policy phase
```

Optional: **`--recalibrate_on_validation`** and **`--recalibrate_method`** among `pot`, `mad`, `iqr`, `zscore`, `quantile`.

### 3. Threshold comparison (`threshold/`)

```bash
cd <repo-root>/threshold
python threshold_comparison.py --manifest my_thresholds.csv --out_dir out_thr
```

The manifest CSV needs columns **`dataset,model,report_json`**; **`--scan_root`** is also supported (see script help).

### 4. GPD tail fit

```bash
cd <repo-root>/threshold
python gpd_fit_from_scores.py --scores_npy path/to/val_scores.npy --tail_quantile 0.95 --out_dir out_gpd
```

### 5. Radar charts (`Rada/build_radar_4metrics_by_dataset.py`)

From the **`Rada/`** working directory, the script reads these **four CSV files** and writes **`radar_4metrics_alfa.png`**, **`radar_4metrics_gpsdata.png`**, **`radar_4metrics_raw16.png`**:

- `pre_dataset_avg_table.csv`
- `recall_dataset_avg_table.csv`
- `f1_dataset_avg_table.csv`
- `auc_dataset_avg_table.csv`

Place them under **`Rada/`**, then:

```bash
cd <repo-root>/Rada
python build_radar_4metrics_by_dataset.py
```

Tables must include a **`model`** column plus dataset columns matching script keys: **`alfa_avg`**, **`gpsdata_avg`**, **`raw16_avg`**.

## Main scripts

| Path | Role |
|------|------|
| `pg_mgat_core.py` | Multi-graph build, GAT branches, causal TCN, **`PGMGAT`**, EWMA / segmented EWMA, phase stats, threshold blend, phase-normalized residuals |
| `PGMGAT/train.py` | Load `*.npy` / `feature_columns.json` from `data_dir`, train, save checkpoints and reports |
| `PGMGAT/eval.py` | Load `.pth` and `evaluation_report.json`, score test flights, aggregate metrics |
| `PGMGAT/model.py` | Single import surface for **`PGMGAT`** |
| `data_preprocessing/*.py` | ALFA / GPS / Raw16 preprocessing pipelines |
| `ablations/*/model.py` | Ablation model definitions |
| `baselines/*/model.py` | Baseline model definitions |
| `threshold/threshold_comparison.py` | Bar comparison of thresholds from multiple `evaluation_report.json` files |
| `threshold/gpd_fit_from_scores.py` | GPD tail fit and plots for a 1-D score array |
| `Rada/build_radar_4metrics_by_dataset.py` | Four metric tables → three radar PNGs |
| `util/normalization_utils.py` | DataFrame min–max normalization |
| `util/anomaly_visualization_utils.py` | Normal vs. anomalous single-feature curves |
| `util/__init__.py` | Package marker |

## Contact

If you have any questions or suggestions, please submit an issue or contact the author by email: wubo@nchu.edu.cn.