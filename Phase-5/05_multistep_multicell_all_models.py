
# =============================================================================
# Phase 5C: Complete Evaluation — All Models × All Cells × All Horizons
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    November 2026
#
# Description:
#   Definitive evaluation combining multi-step and multi-cell analysis.
#   Trains all relevant DL models at all prediction horizons across
#   the top 5 highest-traffic cells.
#
#   Dimensions:
#     - Models:    Naive, LSTM, GRU, CNN-LSTM, Transformer (5)
#     - Cells:     5161, 5059, 5259, 5061, 5258 (5)
#     - Horizons:  h=1 (10min), h=6 (1h), h=18 (3h), h=36 (6h) (4)
#     - Total:     5 models × 5 cells × 4 horizons = 100 evaluations
#                  (80 DL trainings + 20 Naive evaluations)
#
#   This script provides the complete evidence base for Chapters 6-8
#   of the thesis, answering:
#     1. Does the model ranking change at longer horizons?
#     2. Are the findings consistent across different cells?
#     3. At what horizon does DL surpass Naive Persistence?
#
# Input:
#   - data/processed/milan_consolidated.parquet
#
# Output:
#   - results/tables/complete_evaluation.csv
#   - results/tables/complete_evaluation.tex
#   - results/tables/best_model_per_horizon.csv
#   - results/tables/best_model_per_horizon.tex
#   - results/figures/fig_39_complete_heatmap.png
#   - results/figures/fig_40_crossover_all_cells.png
#   - results/figures/fig_41_best_model_summary.png
#   - results/figures/fig_42_dl_vs_naive_improvement.png
#   - models/complete_evaluation_results.pkl
#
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

START_TIME = time.time()

print(f"{'='*70}")
print(f"PHASE 5C: COMPLETE EVALUATION")
print(f"All Models × All Cells × All Horizons")
print(f"{'='*70}")
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
print(f"Started at: {time.strftime('%H:%M:%S')}")

# %% [markdown]
# # 2. Configuration

# %%
HORIZONS = {
    1:  '10 min',
    6:  '1 hour',
    18: '3 hours',
    36: '6 hours',
}

TOP_CELLS = [5161, 5059, 5259, 5061, 5258]

LOOKBACK = 144
EPOCHS = 200
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
PATIENCE = 20

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

MODEL_COLORS = {
    'Naive':       '#7f7f7f',
    'LSTM':        '#1f77b4',
    'GRU':         '#2ca02c',
    'CNN-LSTM':    '#ff7f0e',
    'Transformer': '#9467bd',
}

MODEL_ORDER = ['Naive', 'LSTM', 'GRU', 'CNN-LSTM', 'Transformer']
DL_MODELS = ['LSTM', 'GRU', 'CNN-LSTM', 'Transformer']

total_dl_trainings = len(DL_MODELS) * len(TOP_CELLS) * len(HORIZONS)
total_evaluations = len(MODEL_ORDER) * len(TOP_CELLS) * len(HORIZONS)

print(f"\nConfiguration:")
print(f"  Cells:       {TOP_CELLS}")
print(f"  Horizons:    {list(HORIZONS.values())}")
print(f"  Models:      {MODEL_ORDER}")
print(f"  Lookback:    {LOOKBACK} steps ({LOOKBACK * 10 / 60:.0f} hours)")
print(f"  Split:       {TRAIN_RATIO:.0%} / {VAL_RATIO:.0%} / {1-TRAIN_RATIO-VAL_RATIO:.0%}")
print(f"\n  Total evaluations:  {total_evaluations}")
print(f"  DL trainings:       {total_dl_trainings}")
print(f"  Estimated runtime:  ~8-10 hours")

# %% [markdown]
# # 3. Load Base Data

# %%
parquet_path = os.path.join(PROCESSED_DATA_DIR, 'milan_consolidated.parquet')
print(f"\nLoading data from: {parquet_path}")

df_all = pd.read_parquet(parquet_path, columns=['CellID', 'datetime', 'internet'])
df_all.columns = ['cell_id', 'datetime', 'internet']

print(f"  Total records: {len(df_all):,}")
print(f"  Cells available: {df_all['cell_id'].nunique():,}")
print(f"  Date range: {df_all['datetime'].min()} to {df_all['datetime'].max()}")

# %% [markdown]
# # 4. Helper Functions

# %%
def preprocess_cell(df_all, cell_id):
    """Extract and preprocess data for a single cell."""
    df = df_all[df_all['cell_id'] == cell_id].copy()
    df = df.sort_values('datetime').reset_index(drop=True)

    full_idx = pd.date_range(start=df['datetime'].min(),
                              end=df['datetime'].max(),
                              freq='10min')
    df = df.set_index('datetime').reindex(full_idx).rename_axis('datetime').reset_index()
    df['cell_id'] = cell_id
    df['internet'] = df['internet'].ffill().bfill()

    df['internet_log'] = np.log1p(df['internet'])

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
    """Create train/val/test datasets with sliding window."""
    feature_cols = ['internet_log', 'h_sin', 'h_cos', 'dow_sin',
                    'dow_cos', 'weekend', 'holiday']

    data = df[feature_cols].values

    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)

    all_scaled = np.vstack([train_scaled, val_scaled, test_scaled])

    X, y = [], []
    for i in range(lookback, len(all_scaled) - horizon + 1):
        X.append(all_scaled[i - lookback:i])
        y.append(all_scaled[i + horizon - 1, 0])

    X = np.array(X)
    y = np.array(y)

    train_windows = max(0, train_end - lookback)
    val_windows = val_end - lookback - horizon + 1

    X_train = X[:train_windows]
    y_train = y[:train_windows]
    X_val = X[train_windows:val_windows]
    y_val = y[train_windows:val_windows]
    X_test = X[val_windows:]
    y_test = y[val_windows:]

    return X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols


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
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.sum() > 0 else np.nan
    r2 = r2_score(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}


# %% [markdown]
# # 5. Model Builders

# %%
def build_lstm(input_shape):
    """LSTM: LSTM(128,seq) → Drop(0.3) → LSTM(64) → Drop(0.2) → Dense(32) → Dense(1)"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ], name='LSTM')
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='mse', metrics=['mae'])
    return model


def build_gru(input_shape):
    """GRU: GRU(128,seq) → Drop(0.3) → GRU(64) → Drop(0.2) → Dense(32) → Dense(1)"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.GRU(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.GRU(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ], name='GRU')
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='mse', metrics=['mae'])
    return model


def build_cnn_lstm(input_shape):
    """CNN-LSTM: Conv1D(64) → Pool → Conv1D(128) → Pool → LSTM(64) → Drop → Dense(32) → Dense(1)"""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        layers.MaxPooling1D(pool_size=2),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ], name='CNN_LSTM')
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='mse', metrics=['mae'])
    return model


class TransformerBlock(layers.Layer):
    """Single Transformer encoder block with multi-head attention."""
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation='relu'),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=None):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim, 'num_heads': self.num_heads,
            'ff_dim': self.ff_dim, 'rate': self.rate,
        })
        return config


def build_transformer(input_shape):
    """Transformer: Dense(64) → PosEnc → 2×TransformerBlock → GAP → Dense(64) → Dense(1)"""
    embed_dim = 64
    num_heads = 4
    ff_dim = 128

    inputs = keras.Input(shape=input_shape)
    x = layers.Dense(embed_dim)(inputs)

    positions = tf.range(start=0, limit=input_shape[0], delta=1)
    pos_embedding = layers.Embedding(input_dim=input_shape[0],
                                      output_dim=embed_dim)(positions)
    x = x + pos_embedding

    x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
    x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1)(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name='Transformer')
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss='mse', metrics=['mae'])
    return model


MODEL_BUILDERS = {
    'LSTM':        build_lstm,
    'GRU':         build_gru,
    'CNN-LSTM':    build_cnn_lstm,
    'Transformer': build_transformer,
}


def train_model(model_name, X_train, y_train, X_val, y_val):
    """Train a DL model with early stopping and LR reduction."""
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = MODEL_BUILDERS[model_name](input_shape)

    cb_list = [
        callbacks.EarlyStopping(
            monitor='val_loss', patience=PATIENCE,
            restore_best_weights=True, verbose=0
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=10, min_lr=1e-6, verbose=0
        ),
    ]

    start_time = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=cb_list, verbose=0
    )
    training_time = time.time() - start_time

    return model, history.history, training_time


# %% [markdown]
# # 6. Main Training Loop
#
# Iterates over all cells, horizons, and models.
# Includes checkpoint saving so progress is not lost if interrupted.

# %%
all_results = []
current_eval = 0
checkpoint_path = os.path.join(MODELS_DIR, 'complete_evaluation_checkpoint.pkl')

# Check for existing checkpoint to resume from
if os.path.exists(checkpoint_path):
    with open(checkpoint_path, 'rb') as f:
        checkpoint_data = pickle.load(f)
    all_results = checkpoint_data['results']
    completed = {(r['cell_id'], r['horizon'], r['model']) for r in all_results}
    print(f"\n  Resuming from checkpoint: {len(all_results)} evaluations already done.")
else:
    completed = set()
    print(f"\n  Starting fresh (no checkpoint found).")

for cell_id in TOP_CELLS:
    print(f"\n{'='*70}")
    print(f"CELL {cell_id}")
    print(f"{'='*70}")

    # Preprocess cell data once per cell
    df_cell = preprocess_cell(df_all, cell_id)
    print(f"  Timestamps: {len(df_cell):,}")

    for horizon, horizon_label in HORIZONS.items():
        print(f"\n  {'─'*60}")
        print(f"  Horizon: h={horizon} ({horizon_label})")
        print(f"  {'─'*60}")

        # Create datasets for this cell+horizon combination
        X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols = \
            create_datasets(df_cell, horizon, LOOKBACK, TRAIN_RATIO, VAL_RATIO)

        n_features = len(feature_cols)

        print(f"  Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  Test: {X_test.shape[0]:,}")

        if X_train.shape[0] < 100 or X_val.shape[0] < 50 or X_test.shape[0] < 50:
            print(f"  WARNING: Insufficient data. Skipping.")
            continue

        # Inverse transform test targets (same for all models)
        y_test_original = inverse_transform_target(y_test, scaler, n_features)

        # --- Naive Persistence ---
        if (cell_id, horizon, 'Naive') not in completed:
            y_naive_scaled = X_test[:, -1, 0]
            y_naive_original = inverse_transform_target(y_naive_scaled, scaler, n_features)
            naive_metrics = compute_metrics(y_test_original, y_naive_original)

            current_eval += 1
            print(f"\n  [{current_eval}/{total_evaluations}] Naive"
                  f"           MAE={naive_metrics['MAE']:>8.2f}  R²={naive_metrics['R2']:>7.4f}")

            all_results.append({
                'cell_id': cell_id,
                'horizon': horizon,
                'horizon_label': horizon_label,
                'model': 'Naive',
                **naive_metrics,
                'parameters': 0,
                'training_time': 0.0,
                'epochs_trained': 0,
            })
        else:
            # Retrieve Naive metrics for comparison
            naive_metrics = next(r for r in all_results
                                 if r['cell_id'] == cell_id
                                 and r['horizon'] == horizon
                                 and r['model'] == 'Naive')
            print(f"\n  [skip] Naive (already done)")

        # --- DL Models ---
        for model_name in DL_MODELS:
            if (cell_id, horizon, model_name) in completed:
                current_eval += 1
                print(f"  [skip] {model_name} (already done)")
                continue

            current_eval += 1
            elapsed = time.time() - START_TIME
            elapsed_str = time.strftime('%H:%M:%S', time.gmtime(elapsed))

            print(f"\n  [{current_eval}/{total_evaluations}] {model_name}"
                  f"  (elapsed: {elapsed_str})...", end=' ', flush=True)

            tf.keras.backend.clear_session()
            tf.random.set_seed(RANDOM_SEED)
            np.random.seed(RANDOM_SEED)

            try:
                model, history, train_time = train_model(
                    model_name, X_train, y_train, X_val, y_val
                )

                y_pred_scaled = model.predict(X_test, verbose=0).flatten()
                y_pred_original = inverse_transform_target(y_pred_scaled, scaler, n_features)
                metrics = compute_metrics(y_test_original, y_pred_original)

                n_params = model.count_params()
                epochs_trained = len(history['loss'])

                print(f"Done ({train_time:.0f}s, {epochs_trained} ep)")
                print(f"  {'':<25} MAE={metrics['MAE']:>8.2f}  R²={metrics['R2']:>7.4f}", end='')

                improvement = (1 - metrics['MAE'] / naive_metrics['MAE']) * 100
                tag = "wins!" if improvement > 0 else "loses"
                print(f"  vs Naive: {improvement:+.1f}% ({tag})")

                all_results.append({
                    'cell_id': cell_id,
                    'horizon': horizon,
                    'horizon_label': horizon_label,
                    'model': model_name,
                    **metrics,
                    'parameters': n_params,
                    'training_time': train_time,
                    'epochs_trained': epochs_trained,
                    'best_val_loss': min(history['val_loss']),
                })

            except Exception as e:
                print(f"FAILED: {e}")
                all_results.append({
                    'cell_id': cell_id,
                    'horizon': horizon,
                    'horizon_label': horizon_label,
                    'model': model_name,
                    'MAE': np.nan, 'RMSE': np.nan, 'MAPE': np.nan, 'R2': np.nan,
                    'parameters': 0, 'training_time': 0, 'epochs_trained': 0,
                })

            # Save checkpoint after each training
            with open(checkpoint_path, 'wb') as f:
                pickle.dump({'results': all_results}, f)

    # Progress report after each cell
    elapsed = time.time() - START_TIME
    elapsed_str = time.strftime('%H:%M:%S', time.gmtime(elapsed))
    print(f"\n  Cell {cell_id} complete. Total elapsed: {elapsed_str}")


# %% [markdown]
# # 7. Build Results DataFrame

# %%
df_results = pd.DataFrame(all_results)

# Save complete results
results_path = os.path.join(MODELS_DIR, 'complete_evaluation_results.pkl')
with open(results_path, 'wb') as f:
    pickle.dump(all_results, f)

csv_path = os.path.join(TABLES_DIR, 'complete_evaluation.csv')
df_results.to_csv(csv_path, index=False, float_format='%.4f')

print(f"\n{'='*70}")
print(f"ALL TRAININGS COMPLETE")
print(f"{'='*70}")
total_time = time.time() - START_TIME
print(f"  Total time: {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
print(f"  Results saved: {results_path}")
print(f"  CSV saved: {csv_path}")


# %% [markdown]
# # 8. Summary Tables

# %%
# --- Table 1: Complete results ---
print(f"\n{'='*70}")
print(f"COMPLETE RESULTS — ALL MODELS × ALL CELLS × ALL HORIZONS")
print(f"{'='*70}")

for cell_id in TOP_CELLS:
    print(f"\n  Cell {cell_id}:")
    for horizon_label in HORIZONS.values():
        subset = df_results[(df_results['cell_id'] == cell_id) &
                             (df_results['horizon_label'] == horizon_label)]
        if len(subset) == 0:
            continue
        best = subset.loc[subset['MAE'].idxmin()]
        print(f"    {horizon_label:<10}", end='')
        for _, row in subset.sort_values('MAE').iterrows():
            marker = " ★" if row['model'] == best['model'] else ""
            print(f"  {row['model']}={row['MAE']:.0f}{marker}", end='')
        print()

# --- Table 2: Best model per horizon (averaged across cells) ---
print(f"\n{'='*70}")
print(f"BEST MODEL PER HORIZON (averaged across all cells)")
print(f"{'='*70}")

best_per_horizon = []

print(f"\n  {'Horizon':<12} {'Best DL':<15} {'Avg MAE':>10} {'Avg R²':>10} {'vs Naive':>12}")
print(f"  {'-'*60}")

for horizon, horizon_label in HORIZONS.items():
    subset = df_results[df_results['horizon'] == horizon]

    # Average metrics across cells for each model
    avg_metrics = subset.groupby('model')[['MAE', 'R2']].mean()

    naive_avg_mae = avg_metrics.loc['Naive', 'MAE']
    dl_avg = avg_metrics.drop('Naive')
    best_dl_name = dl_avg['MAE'].idxmin()
    best_dl_mae = dl_avg.loc[best_dl_name, 'MAE']
    best_dl_r2 = dl_avg.loc[best_dl_name, 'R2']

    improvement = (1 - best_dl_mae / naive_avg_mae) * 100
    winner = "DL wins!" if improvement > 0 else "Naive wins"

    print(f"  {horizon_label:<12} {best_dl_name:<15} {best_dl_mae:>10.2f} "
          f"{best_dl_r2:>10.4f} {improvement:>+10.1f}% ({winner})")

    best_per_horizon.append({
        'horizon': horizon,
        'horizon_label': horizon_label,
        'best_dl_model': best_dl_name,
        'best_dl_mae': best_dl_mae,
        'best_dl_r2': best_dl_r2,
        'naive_mae': naive_avg_mae,
        'improvement_pct': improvement,
    })

df_best = pd.DataFrame(best_per_horizon)
df_best.to_csv(os.path.join(TABLES_DIR, 'best_model_per_horizon.csv'),
               index=False, float_format='%.4f')

# --- Table 3: Average ranking per model across all cells ---
print(f"\n{'='*70}")
print(f"AVERAGE RANKING PER MODEL (across all cells)")
print(f"{'='*70}")

for horizon_label in HORIZONS.values():
    subset = df_results[df_results['horizon_label'] == horizon_label]

    # Compute rank per cell
    ranks = subset.groupby('cell_id').apply(
        lambda g: g.sort_values('MAE')['model'].reset_index(drop=True)
    )

    # Average rank per model
    rank_data = {}
    for cell_id in TOP_CELLS:
        cell_subset = subset[subset['cell_id'] == cell_id].sort_values('MAE')
        for rank, (_, row) in enumerate(cell_subset.iterrows(), 1):
            if row['model'] not in rank_data:
                rank_data[row['model']] = []
            rank_data[row['model']].append(rank)

    print(f"\n  {horizon_label}:")
    sorted_models = sorted(rank_data.items(), key=lambda x: np.mean(x[1]))
    for model_name, ranks_list in sorted_models:
        avg_rank = np.mean(ranks_list)
        print(f"    {model_name:<15} avg rank: {avg_rank:.1f}  "
              f"(ranks: {ranks_list})")


# %% [markdown]
# # 9. Figure 39: R² Heatmap (Models × Horizons, averaged across cells)

# %%
# Average R² across all cells
avg_r2 = df_results.groupby(['model', 'horizon_label'])['R2'].mean().reset_index()
pivot_r2 = avg_r2.pivot(index='model', columns='horizon_label', values='R2')
pivot_r2 = pivot_r2.reindex(MODEL_ORDER)
pivot_r2 = pivot_r2[list(HORIZONS.values())]

fig, ax = plt.subplots(figsize=(fig_width * 1.8, fig_height * 1.8))

sns.heatmap(pivot_r2, annot=True, fmt='.3f', cmap='RdYlGn',
            center=0.5, vmin=-1.5, vmax=1.0,
            linewidths=0.5, ax=ax, cbar_kws={'label': 'R²'})

ax.set_title('Average R² Score: Models × Horizons\n(averaged across Top 5 cells)',
             fontweight='bold')
ax.set_xlabel('Prediction Horizon')
ax.set_ylabel('Model')

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_39_complete_heatmap.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_39_complete_heatmap.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 39 saved.")


# %% [markdown]
# # 10. Figure 40: MAE Crossover Lines (per cell)

# %%
fig, axes = plt.subplots(2, 3, figsize=(fig_width * 3, fig_height * 3))
axes_flat = axes.flatten()

horizons_list = list(HORIZONS.values())

# One subplot per cell + one for average
for idx, cell_id in enumerate(TOP_CELLS):
    ax = axes_flat[idx]
    cell_data = df_results[df_results['cell_id'] == cell_id]

    for model_name in MODEL_ORDER:
        mae_vals = []
        for h_label in horizons_list:
            row = cell_data[(cell_data['horizon_label'] == h_label) &
                             (cell_data['model'] == model_name)]
            mae_vals.append(row['MAE'].values[0] if len(row) > 0 else np.nan)

        linestyle = '--' if model_name == 'Naive' else '-'
        linewidth = 2.0 if model_name == 'Naive' else 1.5
        marker = 's' if model_name == 'Naive' else 'o'

        ax.plot(horizons_list, mae_vals, marker=marker, linestyle=linestyle,
                linewidth=linewidth, color=MODEL_COLORS[model_name],
                label=model_name, markersize=5)

    ax.set_title(f'Cell {cell_id}', fontweight='bold', fontsize=9)
    ax.set_ylabel('MAE (CDR)', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', labelsize=6)
    ax.tick_params(axis='y', labelsize=7)

# Average across all cells
ax = axes_flat[5]
for model_name in MODEL_ORDER:
    mae_vals = []
    for h_label in horizons_list:
        avg_mae = df_results[(df_results['horizon_label'] == h_label) &
                              (df_results['model'] == model_name)]['MAE'].mean()
        mae_vals.append(avg_mae)

    linestyle = '--' if model_name == 'Naive' else '-'
    linewidth = 2.0 if model_name == 'Naive' else 1.5
    marker = 's' if model_name == 'Naive' else 'o'

    ax.plot(horizons_list, mae_vals, marker=marker, linestyle=linestyle,
            linewidth=linewidth, color=MODEL_COLORS[model_name],
            label=model_name, markersize=5)

ax.set_title('Average (All Cells)', fontweight='bold', fontsize=9)
ax.set_ylabel('MAE (CDR)', fontsize=8)
ax.grid(True, alpha=0.3)
ax.tick_params(axis='x', labelsize=6)
ax.tick_params(axis='y', labelsize=7)
ax.legend(fontsize=6, loc='upper left')

sns.despine()
plt.suptitle('MAE Crossover: All Models × All Cells',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_40_crossover_all_cells.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_40_crossover_all_cells.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 40 saved.")


# %% [markdown]
# # 11. Figure 41: Best Model Summary (which model wins at each horizon)

# %%
fig, ax = plt.subplots(figsize=(fig_width * 1.8, fig_height * 1.5))

# Count how many cells each model wins at each horizon
win_data = {}
for model_name in MODEL_ORDER:
    win_data[model_name] = []

for horizon_label in horizons_list:
    subset = df_results[df_results['horizon_label'] == horizon_label]
    for cell_id in TOP_CELLS:
        cell_subset = subset[subset['cell_id'] == cell_id]
        if len(cell_subset) > 0:
            best_model = cell_subset.loc[cell_subset['MAE'].idxmin(), 'model']
            for model_name in MODEL_ORDER:
                if model_name not in win_data:
                    win_data[model_name] = []

    # Count wins per model at this horizon
    for model_name in MODEL_ORDER:
        wins = 0
        for cell_id in TOP_CELLS:
            cell_subset = subset[subset['cell_id'] == cell_id]
            if len(cell_subset) > 0:
                best = cell_subset.loc[cell_subset['MAE'].idxmin(), 'model']
                if best == model_name:
                    wins += 1
        win_data[model_name].append(wins)

x = np.arange(len(horizons_list))
bottom = np.zeros(len(horizons_list))

for model_name in MODEL_ORDER:
    values = win_data[model_name]
    ax.bar(x, values, bottom=bottom, label=model_name,
           color=MODEL_COLORS[model_name], alpha=0.85)
    # Add count labels
    for i, v in enumerate(values):
        if v > 0:
            ax.text(i, bottom[i] + v/2, str(v), ha='center', va='center',
                    fontsize=9, fontweight='bold', color='white')
    bottom += np.array(values)

ax.set_xticks(x)
ax.set_xticklabels(horizons_list)
ax.set_xlabel('Prediction Horizon')
ax.set_ylabel('Number of Cells Won (out of 5)')
ax.set_title('Best Model per Horizon: How Many Cells Does Each Model Win?',
             fontweight='bold')
ax.legend(fontsize=7, loc='upper right')
ax.set_ylim(0, 5.5)
ax.grid(True, alpha=0.3, axis='y')

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_41_best_model_summary.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_41_best_model_summary.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 41 saved.")


# %% [markdown]
# # 12. Figure 42: DL vs Naive Improvement by Horizon

# %%
fig, ax = plt.subplots(figsize=(fig_width * 1.8, fig_height * 1.5))

for model_name in DL_MODELS:
    improvements = []
    for h_label in horizons_list:
        model_avg_mae = df_results[(df_results['horizon_label'] == h_label) &
                                    (df_results['model'] == model_name)]['MAE'].mean()
        naive_avg_mae = df_results[(df_results['horizon_label'] == h_label) &
                                    (df_results['model'] == 'Naive')]['MAE'].mean()
        imp = (1 - model_avg_mae / naive_avg_mae) * 100
        improvements.append(imp)

    ax.plot(horizons_list, improvements, 'o-', color=MODEL_COLORS[model_name],
            linewidth=2, markersize=7, label=model_name)

ax.axhline(y=0, color='black', linewidth=1, linestyle='--', alpha=0.5)
ax.fill_between(range(len(horizons_list)), 0,
                [50] * len(horizons_list),
                alpha=0.05, color='green')
ax.fill_between(range(len(horizons_list)), 0,
                [-300] * len(horizons_list),
                alpha=0.05, color='red')

ax.text(0.02, 0.95, 'DL wins', transform=ax.transAxes,
        fontsize=8, color='green', alpha=0.7, va='top')
ax.text(0.02, 0.05, 'Naive wins', transform=ax.transAxes,
        fontsize=8, color='red', alpha=0.7, va='bottom')

ax.set_xlabel('Prediction Horizon')
ax.set_ylabel('Improvement over Naive (% MAE reduction)')
ax.set_title('DL Models vs Naive: Improvement by Horizon\n(averaged across Top 5 cells)',
             fontweight='bold')
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_42_dl_vs_naive_improvement.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_42_dl_vs_naive_improvement.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 42 saved.")


# %% [markdown]
# # 13. LaTeX Tables

# %%
# Table 1: Complete results
latex_df = df_results[['cell_id', 'horizon_label', 'model', 'MAE', 'RMSE', 'R2']].copy()
latex_df['MAE'] = latex_df['MAE'].map('{:.2f}'.format)
latex_df['RMSE'] = latex_df['RMSE'].map('{:.2f}'.format)
latex_df['R2'] = latex_df['R2'].map('{:.4f}'.format)
latex_df.columns = ['Cell', 'Horizon', 'Model', 'MAE (CDR)', 'RMSE (CDR)', 'R²']

latex_str = latex_df.to_latex(
    index=False, escape=False,
    column_format='rllrrr',
    caption='Complete evaluation: all models across all cells and prediction horizons.',
    label='tab:complete_eval'
)
with open(os.path.join(TABLES_DIR, 'complete_evaluation.tex'), 'w') as f:
    f.write(latex_str)

# Table 2: Best model per horizon
best_latex = df_best[['horizon_label', 'best_dl_model', 'best_dl_mae',
                       'naive_mae', 'improvement_pct']].copy()
best_latex['best_dl_mae'] = best_latex['best_dl_mae'].map('{:.2f}'.format)
best_latex['naive_mae'] = best_latex['naive_mae'].map('{:.2f}'.format)
best_latex['improvement_pct'] = best_latex['improvement_pct'].map('{:+.1f}\\%'.format)
best_latex.columns = ['Horizon', 'Best DL Model', 'DL MAE', 'Naive MAE', 'Improvement']

latex_str = best_latex.to_latex(
    index=False, escape=False,
    column_format='llrrr',
    caption='Best DL model per prediction horizon (averaged across top 5 cells).',
    label='tab:best_per_horizon'
)
with open(os.path.join(TABLES_DIR, 'best_model_per_horizon.tex'), 'w') as f:
    f.write(latex_str)

print("LaTeX tables saved.")


# %% [markdown]
# # 14. Final Summary

# %%
total_time = time.time() - START_TIME

print(f"\n{'='*70}")
print(f"PHASE 5C COMPLETE — DEFINITIVE RESULTS")
print(f"{'='*70}")
print(f"  Total runtime: {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
print(f"  Evaluations completed: {len(all_results)}")

print(f"\n  KEY FINDINGS:")
print(f"  {'─'*50}")
for _, row in df_best.iterrows():
    tag = "DL wins!" if row['improvement_pct'] > 0 else "Naive wins"
    print(f"  {row['horizon_label']:<12} Best DL: {row['best_dl_model']:<15} "
          f"({row['improvement_pct']:+.1f}% vs Naive) [{tag}]")

print(f"\n  FILES GENERATED:")
print(f"  Figures: fig_39 to fig_42 (in {FIGURES_DIR})")
print(f"  Tables:  complete_evaluation.csv/.tex")
print(f"           best_model_per_horizon.csv/.tex")
print(f"  Results: complete_evaluation_results.pkl")

# Clean up checkpoint file
if os.path.exists(checkpoint_path):
    os.remove(checkpoint_path)
    print(f"\n  Checkpoint file cleaned up.")

print(f"\n{'='*70}")
print(f"Next step: Phase 6 — Congestion Anticipation System (Chapter 7)")
print(f"{'='*70}")

