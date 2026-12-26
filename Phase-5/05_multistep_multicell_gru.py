
# =============================================================================
# Phase 5: Multi-Step and Multi-Cell Generalization
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    November 2026
#
# Description:
#   Comprehensive generalization study with two dimensions:
#
#   Part A — Multi-Step Prediction (Cell 5161):
#     Evaluates GRU and Naive at 4 prediction horizons:
#     h=1 (10 min), h=6 (1 hour), h=18 (3 hours), h=36 (6 hours).
#     Demonstrates that DL models outperform Naive at longer horizons
#     where temporal autocorrelation diminishes.
#
#   Part B — Multi-Cell Generalization (Top 5 cells):
#     Trains GRU and Naive on the 5 highest-traffic cells to verify
#     that the single-cell findings generalize across the network.
#
#   All preprocessing (log+MinMax, feature engineering, sliding window,
#   chronological split) is performed inline for each cell/horizon
#   combination.
#
# Input:
#   - data/processed/milan_consolidated.parquet
#
# Output:
#   - results/tables/multistep_comparison.csv
#   - results/tables/multistep_comparison.tex
#   - results/tables/multicell_comparison.csv
#   - results/tables/multicell_comparison.tex
#   - results/figures/fig_32_multistep_comparison.png
#   - results/figures/fig_33_multistep_naive_vs_gru.png
#   - results/figures/fig_34_multicell_comparison.png
#   - results/figures/fig_35_multicell_scatter.png
#   - models/multistep_results.pkl
#   - models/multicell_results.pkl
# =============================================================================

# %% [markdown]
# # 1. Environment Setup

# %%
import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from math import sqrt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# TensorFlow setup
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

# Reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Figure configuration
fig_width_pt = 345
inches_per_pt = 1.0 / 72.27
golden_mean = (sqrt(5) - 1.0) / 2.0
fig_width = fig_width_pt * inches_per_pt
fig_height = fig_width * golden_mean

sns.set_style("ticks")
sns.set_context("paper")

# Project paths
PROJECT_ROOT = r'C:\Users\amrubior\Desktop\TFM\tfm-milan'
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'results', 'figures')
TABLES_DIR = os.path.join(PROJECT_ROOT, 'results', 'tables')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

print(f"{'='*70}")
print(f"PHASE 5: MULTI-STEP AND MULTI-CELL GENERALIZATION")
print(f"{'='*70}")
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

# %% [markdown]
# # 2. Configuration

# %%
# Multi-step horizons (in number of 10-min steps)
HORIZONS = {
    1:  '10 min',
    6:  '1 hour',
    18: '3 hours',
    36: '6 hours',
}

# Top 5 cells by cumulative traffic (from EDA Phase 1)
TOP_CELLS = [5161, 5059, 5259, 5061, 5258]

# Model hyperparameters (same as Phase 3 GRU)
LOOKBACK = 144          # 24 hours
EPOCHS = 200
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
PATIENCE = 20

# Train/Val/Test split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

print(f"\nConfiguration:")
print(f"  Horizons:  {list(HORIZONS.values())}")
print(f"  Cells:     {TOP_CELLS}")
print(f"  Lookback:  {LOOKBACK} steps ({LOOKBACK * 10 / 60:.0f} hours)")
print(f"  Split:     {TRAIN_RATIO:.0%} / {VAL_RATIO:.0%} / {1-TRAIN_RATIO-VAL_RATIO:.0%}")

# %% [markdown]
# # 3. Load Base Data

# %%
parquet_path = os.path.join(PROCESSED_DATA_DIR, 'milan_consolidated.parquet')
print(f"\nLoading data from: {parquet_path}")

df_all = pd.read_parquet(parquet_path, columns=['CellID', 'datetime', 'internet'])
df_all = df_all.rename(columns={'CellID': 'cell_id'})
print(f"  Total records: {len(df_all):,}")
print(f"  Cells available: {df_all['cell_id'].nunique():,}")
print(f"  Date range: {df_all['datetime'].min()} to {df_all['datetime'].max()}")

# %% [markdown]
# # 4. Helper Functions
#
# These functions encapsulate the full pipeline: preprocessing,
# feature engineering, sliding window creation, model building,
# training, and evaluation. They are reused for every cell/horizon
# combination.

# %%
def preprocess_cell(df_all, cell_id):
    """
    Extract and preprocess data for a single cell.

    Steps:
    1. Filter cell data and sort by datetime
    2. Fill temporal gaps with forward fill
    3. Apply log(1+x) transformation
    4. Add cyclical temporal features

    Returns
    -------
    df : pd.DataFrame
        Preprocessed dataframe with features.
    """
    df = df_all[df_all['cell_id'] == cell_id].copy()
    df = df.sort_values('datetime').reset_index(drop=True)

    # Ensure complete time index (10-min intervals)
    full_idx = pd.date_range(start=df['datetime'].min(),
                              end=df['datetime'].max(),
                              freq='10min')
    df = df.set_index('datetime').reindex(full_idx).rename_axis('datetime').reset_index()
    df['cell_id'] = cell_id
    df['internet'] = df['internet'].ffill().bfill()

    # Log transformation
    df['internet_log'] = np.log1p(df['internet'])

    # Cyclical temporal features
    hour = df['datetime'].dt.hour + df['datetime'].dt.minute / 60.0
    dow = df['datetime'].dt.dayofweek

    df['h_sin'] = np.sin(2 * np.pi * hour / 24.0)
    df['h_cos'] = np.cos(2 * np.pi * hour / 24.0)
    df['dow_sin'] = np.sin(2 * np.pi * dow / 7.0)
    df['dow_cos'] = np.cos(2 * np.pi * dow / 7.0)
    df['weekend'] = (dow >= 5).astype(float)
    df['holiday'] = df['datetime'].dt.date.isin(
        pd.to_datetime(['2013-11-01', '2013-12-08', '2013-12-25',
                         '2013-12-26', '2014-01-01', '2014-01-06']).date
    ).astype(float)

    return df


def create_datasets(df, horizon, lookback, train_ratio, val_ratio):
    """
    Create train/val/test datasets with sliding window for a given
    prediction horizon.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed cell data.
    horizon : int
        Number of steps ahead to predict (1=10min, 6=1h, etc.).
    lookback : int
        Number of past steps in the input window.
    train_ratio : float
        Fraction of data for training.
    val_ratio : float
        Fraction of data for validation.

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test : np.ndarray
    scaler : MinMaxScaler (fitted on training data)
    feature_cols : list of str
    """
    feature_cols = ['internet_log', 'h_sin', 'h_cos', 'dow_sin',
                    'dow_cos', 'weekend', 'holiday']

    data = df[feature_cols].values

    # Chronological split BEFORE scaling (prevent data leakage)
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    # Fit scaler on training data only
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)

    # Concatenate for sliding window creation
    all_scaled = np.vstack([train_scaled, val_scaled, test_scaled])

    # Create sliding windows with specified horizon
    X, y = [], []
    for i in range(lookback, len(all_scaled) - horizon + 1):
        X.append(all_scaled[i - lookback:i])
        y.append(all_scaled[i + horizon - 1, 0])  # internet_log (scaled)

    X = np.array(X)
    y = np.array(y)

    # Split windows back into train/val/test
    # Account for lookback offset
    train_windows = train_end - lookback
    val_windows = val_end - lookback - horizon + 1

    # Ensure non-negative indices
    train_windows = max(0, train_windows)

    X_train = X[:train_windows]
    y_train = y[:train_windows]

    X_val = X[train_windows:val_windows]
    y_val = y[train_windows:val_windows]

    X_test = X[val_windows:]
    y_test = y[val_windows:]

    return X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols


def build_gru(input_shape):
    """
    Build GRU model (same architecture as Phase 3).

    Architecture:
        GRU(128, seq) → Drop(0.3) → GRU(64) → Drop(0.2)
        → Dense(32, ReLU) → Dense(1)
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.GRU(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.GRU(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ], name='GRU')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae']
    )
    return model


def train_gru(X_train, y_train, X_val, y_val, model_name='gru'):
    """
    Train GRU model with early stopping and LR reduction.

    Returns
    -------
    model : keras.Model
    history : dict
    training_time : float
    """
    model = build_gru(input_shape=(X_train.shape[1], X_train.shape[2]))

    cb_list = [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=0
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-6,
            verbose=0
        ),
    ]

    start_time = time.time()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb_list,
        verbose=0
    )

    training_time = time.time() - start_time

    return model, history.history, training_time


def naive_predict(X_test, horizon):
    """
    Naive Persistence baseline: predict using the last known value
    in the input window, shifted by the horizon.

    For h=1:  y_pred = X[-1, 0] (last value)
    For h>1:  y_pred = X[-1, 0] (still last known value)
    """
    return X_test[:, -1, 0]


def inverse_transform_target(y_scaled, scaler, n_features):
    """Inverse transform scaled target to original CDR units."""
    dummy = np.zeros((len(y_scaled), n_features))
    dummy[:, 0] = y_scaled
    y_log = scaler.inverse_transform(dummy)[:, 0]
    y_original = np.expm1(y_log)
    return y_original


def compute_metrics(y_true, y_pred):
    """Compute MAE, RMSE, MAPE, R²."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true > 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    r2 = r2_score(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}


# %% [markdown]
# # 5. PART A — Multi-Step Prediction (Cell 5161)
#
# Train GRU at 4 different prediction horizons and compare with
# Naive Persistence. This demonstrates that DL models become
# increasingly valuable at longer prediction horizons.

# %%
print(f"\n{'='*70}")
print(f"PART A: MULTI-STEP PREDICTION — Cell 5161")
print(f"{'='*70}")

TARGET_CELL = 5161
multistep_results = []

# Preprocess cell data once
df_cell = preprocess_cell(df_all, TARGET_CELL)
print(f"\nCell {TARGET_CELL}: {len(df_cell)} timestamps")

for horizon, horizon_label in HORIZONS.items():
    print(f"\n{'─'*60}")
    print(f"  Horizon: h={horizon} ({horizon_label})")
    print(f"{'─'*60}")

    # Create datasets for this horizon
    X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols = \
        create_datasets(df_cell, horizon, LOOKBACK, TRAIN_RATIO, VAL_RATIO)

    n_features = len(feature_cols)

    print(f"  Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  Test: {X_test.shape[0]:,}")

    if X_train.shape[0] < 100 or X_val.shape[0] < 50 or X_test.shape[0] < 50:
        print(f"  WARNING: Insufficient data for h={horizon}. Skipping.")
        continue

    # --- Naive Persistence ---
    y_naive_scaled = naive_predict(X_test, horizon)
    y_naive_original = inverse_transform_target(y_naive_scaled, scaler, n_features)
    y_test_original = inverse_transform_target(y_test, scaler, n_features)
    naive_metrics = compute_metrics(y_test_original, y_naive_original)

    print(f"  Naive:  MAE={naive_metrics['MAE']:.2f}  RMSE={naive_metrics['RMSE']:.2f}  "
          f"R²={naive_metrics['R2']:.4f}")

    multistep_results.append({
        'cell_id': TARGET_CELL,
        'horizon': horizon,
        'horizon_label': horizon_label,
        'model': 'Naive',
        **naive_metrics,
        'parameters': 0,
        'training_time': 0.0,
    })

    # --- GRU ---
    print(f"  Training GRU...", end=' ', flush=True)

    # Reset TF state for clean training
    tf.keras.backend.clear_session()
    tf.random.set_seed(RANDOM_SEED)

    model, history, train_time = train_gru(X_train, y_train, X_val, y_val)

    y_gru_scaled = model.predict(X_test, verbose=0).flatten()
    y_gru_original = inverse_transform_target(y_gru_scaled, scaler, n_features)
    gru_metrics = compute_metrics(y_test_original, y_gru_original)

    n_params = model.count_params()
    epochs_trained = len(history['loss'])

    print(f"Done ({train_time:.0f}s, {epochs_trained} epochs)")
    print(f"  GRU:    MAE={gru_metrics['MAE']:.2f}  RMSE={gru_metrics['RMSE']:.2f}  "
          f"R²={gru_metrics['R2']:.4f}")

    # Improvement over Naive
    improvement = (1 - gru_metrics['MAE'] / naive_metrics['MAE']) * 100
    print(f"  GRU vs Naive: {improvement:+.1f}% MAE {'(GRU wins!)' if improvement > 0 else '(Naive wins)'}")

    multistep_results.append({
        'cell_id': TARGET_CELL,
        'horizon': horizon,
        'horizon_label': horizon_label,
        'model': 'GRU',
        **gru_metrics,
        'parameters': n_params,
        'training_time': train_time,
        'epochs_trained': epochs_trained,
        'best_val_loss': min(history['val_loss']),
        'y_test_original': y_test_original,
        'y_pred_original': y_gru_original,
        'y_naive_original': y_naive_original,
    })

# Build multi-step summary table
df_multistep = pd.DataFrame([
    {k: v for k, v in r.items()
     if k not in ['y_test_original', 'y_pred_original', 'y_naive_original']}
    for r in multistep_results
])

print(f"\n{'='*70}")
print(f"MULTI-STEP SUMMARY — Cell {TARGET_CELL}")
print(f"{'='*70}")
print(df_multistep[['horizon_label', 'model', 'MAE', 'RMSE', 'R2']].to_string(index=False))

# Save multi-step results
ms_path = os.path.join(MODELS_DIR, 'multistep_results.pkl')
with open(ms_path, 'wb') as f:
    pickle.dump(multistep_results, f)

csv_path = os.path.join(TABLES_DIR, 'multistep_comparison.csv')
df_multistep.to_csv(csv_path, index=False, float_format='%.4f')
print(f"\nResults saved: {ms_path}")
print(f"CSV saved: {csv_path}")


# %% [markdown]
# # 6. PART B — Multi-Cell Generalization (Top 5 Cells)
#
# Train GRU and evaluate Naive on the top 5 cells at the original
# h=1 (10-min) horizon. This verifies that the model ranking
# observed for Cell 5161 holds across different cells.

# %%
print(f"\n{'='*70}")
print(f"PART B: MULTI-CELL GENERALIZATION — Top 5 Cells")
print(f"{'='*70}")

HORIZON_MULTICELL = 1  # 10-min horizon (same as Phase 3)
multicell_results = []

for cell_id in TOP_CELLS:
    print(f"\n{'─'*60}")
    print(f"  Cell {cell_id}")
    print(f"{'─'*60}")

    # Preprocess
    df_cell = preprocess_cell(df_all, cell_id)
    print(f"  Timestamps: {len(df_cell):,}")

    # Create datasets
    X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols = \
        create_datasets(df_cell, HORIZON_MULTICELL, LOOKBACK, TRAIN_RATIO, VAL_RATIO)

    n_features = len(feature_cols)

    print(f"  Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  Test: {X_test.shape[0]:,}")

    if X_train.shape[0] < 100 or X_val.shape[0] < 50 or X_test.shape[0] < 50:
        print(f"  WARNING: Insufficient data for cell {cell_id}. Skipping.")
        continue

    # --- Naive Persistence ---
    y_naive_scaled = naive_predict(X_test, HORIZON_MULTICELL)
    y_naive_original = inverse_transform_target(y_naive_scaled, scaler, n_features)
    y_test_original = inverse_transform_target(y_test, scaler, n_features)
    naive_metrics = compute_metrics(y_test_original, y_naive_original)

    print(f"  Naive:  MAE={naive_metrics['MAE']:.2f}  RMSE={naive_metrics['RMSE']:.2f}  "
          f"R²={naive_metrics['R2']:.4f}")

    multicell_results.append({
        'cell_id': cell_id,
        'model': 'Naive',
        **naive_metrics,
        'parameters': 0,
        'training_time': 0.0,
    })

    # --- GRU ---
    print(f"  Training GRU...", end=' ', flush=True)

    tf.keras.backend.clear_session()
    tf.random.set_seed(RANDOM_SEED)

    model, history, train_time = train_gru(X_train, y_train, X_val, y_val)

    y_gru_scaled = model.predict(X_test, verbose=0).flatten()
    y_gru_original = inverse_transform_target(y_gru_scaled, scaler, n_features)
    gru_metrics = compute_metrics(y_test_original, y_gru_original)

    n_params = model.count_params()
    epochs_trained = len(history['loss'])

    print(f"Done ({train_time:.0f}s, {epochs_trained} epochs)")
    print(f"  GRU:    MAE={gru_metrics['MAE']:.2f}  RMSE={gru_metrics['RMSE']:.2f}  "
          f"R²={gru_metrics['R2']:.4f}")

    improvement = (1 - gru_metrics['MAE'] / naive_metrics['MAE']) * 100
    print(f"  GRU vs Naive: {improvement:+.1f}% MAE {'(GRU wins!)' if improvement > 0 else '(Naive wins)'}")

    multicell_results.append({
        'cell_id': cell_id,
        'model': 'GRU',
        **gru_metrics,
        'parameters': n_params,
        'training_time': train_time,
        'epochs_trained': epochs_trained,
        'best_val_loss': min(history['val_loss']),
    })

# Build multi-cell summary table
df_multicell = pd.DataFrame(multicell_results)

print(f"\n{'='*70}")
print(f"MULTI-CELL SUMMARY — h=1 (10 min)")
print(f"{'='*70}")
print(df_multicell[['cell_id', 'model', 'MAE', 'RMSE', 'R2']].to_string(index=False))

# Save multi-cell results
mc_path = os.path.join(MODELS_DIR, 'multicell_results.pkl')
with open(mc_path, 'wb') as f:
    pickle.dump(multicell_results, f)

csv_path = os.path.join(TABLES_DIR, 'multicell_comparison.csv')
df_multicell.to_csv(csv_path, index=False, float_format='%.4f')
print(f"\nResults saved: {mc_path}")
print(f"CSV saved: {csv_path}")


# %% [markdown]
# # 7. Figure 32: Multi-Step Comparison (Bar Chart)
#
# Side-by-side comparison of Naive vs GRU at each prediction horizon.
# This is the key figure showing that DL outperforms Naive at longer
# horizons.

# %%
fig, axes = plt.subplots(1, 3, figsize=(fig_width * 2.5, fig_height * 1.5))

horizons_list = list(HORIZONS.values())
naive_mae = [df_multistep[(df_multistep['horizon_label'] == h) &
              (df_multistep['model'] == 'Naive')]['MAE'].values[0]
              for h in horizons_list]
gru_mae = [df_multistep[(df_multistep['horizon_label'] == h) &
            (df_multistep['model'] == 'GRU')]['MAE'].values[0]
            for h in horizons_list]

naive_rmse = [df_multistep[(df_multistep['horizon_label'] == h) &
               (df_multistep['model'] == 'Naive')]['RMSE'].values[0]
               for h in horizons_list]
gru_rmse = [df_multistep[(df_multistep['horizon_label'] == h) &
             (df_multistep['model'] == 'GRU')]['RMSE'].values[0]
             for h in horizons_list]

naive_r2 = [df_multistep[(df_multistep['horizon_label'] == h) &
              (df_multistep['model'] == 'Naive')]['R2'].values[0]
              for h in horizons_list]
gru_r2 = [df_multistep[(df_multistep['horizon_label'] == h) &
            (df_multistep['model'] == 'GRU')]['R2'].values[0]
            for h in horizons_list]

x = np.arange(len(horizons_list))
width = 0.35

# MAE
bars1 = axes[0].bar(x - width/2, naive_mae, width, label='Naive', color='#7f7f7f')
bars2 = axes[0].bar(x + width/2, gru_mae, width, label='GRU', color='#2ca02c')
axes[0].set_title('MAE (CDR)', fontweight='bold')
axes[0].set_ylabel('MAE (CDR)')
axes[0].set_xticks(x)
axes[0].set_xticklabels(horizons_list, fontsize=7)
axes[0].legend(fontsize=7)
axes[0].grid(True, alpha=0.3, axis='y')

# RMSE
axes[1].bar(x - width/2, naive_rmse, width, label='Naive', color='#7f7f7f')
axes[1].bar(x + width/2, gru_rmse, width, label='GRU', color='#2ca02c')
axes[1].set_title('RMSE (CDR)', fontweight='bold')
axes[1].set_ylabel('RMSE (CDR)')
axes[1].set_xticks(x)
axes[1].set_xticklabels(horizons_list, fontsize=7)
axes[1].legend(fontsize=7)
axes[1].grid(True, alpha=0.3, axis='y')

# R²
axes[2].bar(x - width/2, naive_r2, width, label='Naive', color='#7f7f7f')
axes[2].bar(x + width/2, gru_r2, width, label='GRU', color='#2ca02c')
axes[2].set_title('R² Score', fontweight='bold')
axes[2].set_ylabel('R²')
axes[2].set_xticks(x)
axes[2].set_xticklabels(horizons_list, fontsize=7)
axes[2].legend(fontsize=7)
axes[2].grid(True, alpha=0.3, axis='y')
axes[2].set_ylim(0, 1.1)

sns.despine()
plt.suptitle(f'Multi-Step Prediction: Naive vs GRU — Cell {TARGET_CELL}',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_32_multistep_comparison.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_32_multistep_comparison.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 32 saved.")


# %% [markdown]
# # 8. Figure 33: Multi-Step — GRU Improvement Over Naive
#
# Line chart showing how the GRU's advantage over Naive grows
# as the prediction horizon increases.

# %%
fig, ax1 = plt.subplots(figsize=(fig_width * 1.5, fig_height * 1.3))

improvements = []
for h_label in horizons_list:
    n_mae = df_multistep[(df_multistep['horizon_label'] == h_label) &
                          (df_multistep['model'] == 'Naive')]['MAE'].values[0]
    g_mae = df_multistep[(df_multistep['horizon_label'] == h_label) &
                          (df_multistep['model'] == 'GRU')]['MAE'].values[0]
    improvements.append((1 - g_mae / n_mae) * 100)

color_mae = '#2ca02c'
ax1.plot(horizons_list, improvements, 'o-', color=color_mae, linewidth=2,
         markersize=8, label='GRU improvement over Naive (%)')
ax1.axhline(y=0, color='black', linewidth=0.5, linestyle='--')
ax1.set_xlabel('Prediction Horizon')
ax1.set_ylabel('GRU Improvement over Naive (% MAE reduction)')
ax1.set_title(f'GRU Advantage Grows with Prediction Horizon — Cell {TARGET_CELL}')
ax1.grid(True, alpha=0.3)

# Add value labels
for i, (h, imp) in enumerate(zip(horizons_list, improvements)):
    ax1.annotate(f'{imp:+.1f}%', (h, imp),
                  textcoords="offset points", xytext=(0, 12),
                  ha='center', fontsize=8, fontweight='bold')

# Add shading for regions
ax1.fill_between(range(len(horizons_list)), 0, [max(0, v) for v in improvements],
                  alpha=0.1, color='green', label='GRU wins')
ax1.fill_between(range(len(horizons_list)), 0, [min(0, v) for v in improvements],
                  alpha=0.1, color='red', label='Naive wins')

ax1.legend(fontsize=7, loc='best')
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_33_multistep_naive_vs_gru.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_33_multistep_naive_vs_gru.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 33 saved.")


# %% [markdown]
# # 9. Figure 34: Multi-Cell Comparison (Grouped Bar Chart)
#
# Compares Naive vs GRU across all 5 cells, showing whether the
# model ranking is consistent.

# %%
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2.5, fig_height * 1.5))

cells_str = [str(c) for c in TOP_CELLS]
x = np.arange(len(TOP_CELLS))
width = 0.35

naive_mae_cells = []
gru_mae_cells = []
naive_r2_cells = []
gru_r2_cells = []

for cell_id in TOP_CELLS:
    n_row = df_multicell[(df_multicell['cell_id'] == cell_id) &
                          (df_multicell['model'] == 'Naive')]
    g_row = df_multicell[(df_multicell['cell_id'] == cell_id) &
                          (df_multicell['model'] == 'GRU')]
    if len(n_row) > 0 and len(g_row) > 0:
        naive_mae_cells.append(n_row['MAE'].values[0])
        gru_mae_cells.append(g_row['MAE'].values[0])
        naive_r2_cells.append(n_row['R2'].values[0])
        gru_r2_cells.append(g_row['R2'].values[0])

# MAE
axes[0].bar(x - width/2, naive_mae_cells, width, label='Naive', color='#7f7f7f')
axes[0].bar(x + width/2, gru_mae_cells, width, label='GRU', color='#2ca02c')
axes[0].set_title('MAE by Cell (CDR)', fontweight='bold')
axes[0].set_ylabel('MAE (CDR)')
axes[0].set_xticks(x)
axes[0].set_xticklabels(cells_str, fontsize=8)
axes[0].set_xlabel('Cell ID')
axes[0].legend(fontsize=7)
axes[0].grid(True, alpha=0.3, axis='y')

# R²
axes[1].bar(x - width/2, naive_r2_cells, width, label='Naive', color='#7f7f7f')
axes[1].bar(x + width/2, gru_r2_cells, width, label='GRU', color='#2ca02c')
axes[1].set_title('R² by Cell', fontweight='bold')
axes[1].set_ylabel('R²')
axes[1].set_xticks(x)
axes[1].set_xticklabels(cells_str, fontsize=8)
axes[1].set_xlabel('Cell ID')
axes[1].legend(fontsize=7)
axes[1].grid(True, alpha=0.3, axis='y')
axes[1].set_ylim(0, 1.1)

sns.despine()
plt.suptitle('Multi-Cell Generalization: Naive vs GRU (h=1, 10 min)',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_34_multicell_comparison.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_34_multicell_comparison.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 34 saved.")


# %% [markdown]
# # 10. Figure 35: Multi-Cell — GRU vs Naive Scatter
#
# Scatter plot where each point is a cell. X-axis = Naive MAE,
# Y-axis = GRU MAE. Points below the diagonal mean GRU is worse.

# %%
fig, ax = plt.subplots(figsize=(fig_width * 1.2, fig_width * 1.2))

ax.scatter(naive_mae_cells, gru_mae_cells, s=100, color='#2ca02c',
           edgecolors='black', linewidth=0.5, zorder=5)

# Add cell labels
for i, cell_id in enumerate(TOP_CELLS):
    ax.annotate(str(cell_id), (naive_mae_cells[i], gru_mae_cells[i]),
                 textcoords="offset points", xytext=(8, 5), fontsize=8)

# Diagonal line (Naive = GRU)
max_val = max(max(naive_mae_cells), max(gru_mae_cells)) * 1.1
ax.plot([0, max_val], [0, max_val], 'k--', linewidth=0.8, alpha=0.5,
         label='GRU = Naive')

ax.set_xlabel('Naive MAE (CDR)')
ax.set_ylabel('GRU MAE (CDR)')
ax.set_title('Multi-Cell: GRU vs Naive MAE\n(below diagonal = Naive wins)')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)
ax.set_aspect('equal', adjustable='box')

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_35_multicell_scatter.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_35_multicell_scatter.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 35 saved.")


# %% [markdown]
# # 11. LaTeX Tables

# %%
# Multi-step LaTeX table
ms_latex = df_multistep[['horizon_label', 'model', 'MAE', 'RMSE', 'MAPE', 'R2']].copy()
ms_latex['MAE'] = ms_latex['MAE'].map('{:.2f}'.format)
ms_latex['RMSE'] = ms_latex['RMSE'].map('{:.2f}'.format)
ms_latex['MAPE'] = ms_latex['MAPE'].map('{:.2f}'.format)
ms_latex['R2'] = ms_latex['R2'].map('{:.4f}'.format)
ms_latex.columns = ['Horizon', 'Model', 'MAE (CDR)', 'RMSE (CDR)', 'MAPE (\\%)', 'R²']

latex_str = ms_latex.to_latex(
    index=False, escape=False,
    column_format='llrrrr',
    caption='Multi-step prediction performance: Naive vs GRU at different horizons (Cell 5161).',
    label='tab:multistep'
)
with open(os.path.join(TABLES_DIR, 'multistep_comparison.tex'), 'w') as f:
    f.write(latex_str)

# Multi-cell LaTeX table
mc_latex = df_multicell[['cell_id', 'model', 'MAE', 'RMSE', 'MAPE', 'R2']].copy()
mc_latex['MAE'] = mc_latex['MAE'].map('{:.2f}'.format)
mc_latex['RMSE'] = mc_latex['RMSE'].map('{:.2f}'.format)
mc_latex['MAPE'] = mc_latex['MAPE'].map('{:.2f}'.format)
mc_latex['R2'] = mc_latex['R2'].map('{:.4f}'.format)
mc_latex.columns = ['Cell ID', 'Model', 'MAE (CDR)', 'RMSE (CDR)', 'MAPE (\\%)', 'R²']

latex_str = mc_latex.to_latex(
    index=False, escape=False,
    column_format='rlrrrr',
    caption='Multi-cell generalization: Naive vs GRU across top 5 cells (h=1, 10 min).',
    label='tab:multicell'
)
with open(os.path.join(TABLES_DIR, 'multicell_comparison.tex'), 'w') as f:
    f.write(latex_str)

print("LaTeX tables saved.")


# %% [markdown]
# # 12. Final Summary

# %%
print(f"\n{'='*70}")
print(f"PHASE 5 COMPLETE — FINAL SUMMARY")
print(f"{'='*70}")

print(f"\n  PART A: MULTI-STEP (Cell {TARGET_CELL})")
print(f"  {'Horizon':<12} {'Naive MAE':>12} {'GRU MAE':>12} {'GRU vs Naive':>14}")
print(f"  {'-'*50}")
for h_label in horizons_list:
    n = df_multistep[(df_multistep['horizon_label'] == h_label) &
                      (df_multistep['model'] == 'Naive')]['MAE'].values[0]
    g = df_multistep[(df_multistep['horizon_label'] == h_label) &
                      (df_multistep['model'] == 'GRU')]['MAE'].values[0]
    imp = (1 - g / n) * 100
    winner = "GRU wins" if imp > 0 else "Naive wins"
    print(f"  {h_label:<12} {n:>12.2f} {g:>12.2f} {imp:>+12.1f}% ({winner})")

print(f"\n  PART B: MULTI-CELL (h=1, 10 min)")
print(f"  {'Cell':<12} {'Naive MAE':>12} {'GRU MAE':>12} {'GRU vs Naive':>14}")
print(f"  {'-'*50}")
for cell_id in TOP_CELLS:
    n_row = df_multicell[(df_multicell['cell_id'] == cell_id) &
                          (df_multicell['model'] == 'Naive')]
    g_row = df_multicell[(df_multicell['cell_id'] == cell_id) &
                          (df_multicell['model'] == 'GRU')]
    if len(n_row) > 0 and len(g_row) > 0:
        n = n_row['MAE'].values[0]
        g = g_row['MAE'].values[0]
        imp = (1 - g / n) * 100
        winner = "GRU wins" if imp > 0 else "Naive wins"
        print(f"  {cell_id:<12} {n:>12.2f} {g:>12.2f} {imp:>+12.1f}% ({winner})")

print(f"\n  FILES GENERATED:")
print(f"  Figures: fig_32 to fig_35 (in {FIGURES_DIR})")
print(f"  Tables:  multistep_comparison.csv/.tex")
print(f"           multicell_comparison.csv/.tex")
print(f"  Results: multistep_results.pkl, multicell_results.pkl")

print(f"\n{'='*70}")
print(f"Next step: Phase 6 — Congestion Anticipation System (Chapter 7)")
print(f"{'='*70}")

