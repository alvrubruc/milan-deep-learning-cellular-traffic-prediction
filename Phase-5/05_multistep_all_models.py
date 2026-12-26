
# =============================================================================
# Phase 5B: Multi-Step Prediction — All DL Models
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    November 2026
#
# Description:
#   Complete multi-step evaluation of all relevant DL models at 4
#   prediction horizons: h=1 (10 min), h=6 (1 hour), h=18 (3 hours),
#   h=36 (6 hours).
#
#   Models evaluated:
#     - Naive Persistence (baseline)
#     - LSTM
#     - GRU
#     - CNN-LSTM
#     - Transformer
#
#   MLP is excluded as it demonstrated no temporal modeling capability
#   in Phase 3 (MAE = 439 CDR, R² = 0.56).
#
#   This script answers the key question: does the model ranking
#   change at longer prediction horizons?
#
# Input:
#   - data/processed/milan_consolidated.parquet
#
# Output:
#   - results/tables/multistep_all_models.csv
#   - results/tables/multistep_all_models.tex
#   - results/figures/fig_36_multistep_all_models.png
#   - results/figures/fig_37_multistep_r2_heatmap.png
#   - results/figures/fig_38_multistep_crossover.png
#   - models/multistep_all_models_results.pkl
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
print(f"PHASE 5B: MULTI-STEP PREDICTION — ALL DL MODELS")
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

# Target cell
TARGET_CELL = 5161

# Model hyperparameters (consistent with Phase 3)
LOOKBACK = 144          # 24 hours
EPOCHS = 200
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
PATIENCE = 20

# Train/Val/Test split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# Model colors for figures (consistent with Phase 4)
MODEL_COLORS = {
    'Naive':       '#7f7f7f',
    'LSTM':        '#1f77b4',
    'GRU':         '#2ca02c',
    'CNN-LSTM':    '#ff7f0e',
    'Transformer': '#9467bd',
}

MODEL_ORDER = ['Naive', 'LSTM', 'GRU', 'CNN-LSTM', 'Transformer']

print(f"\nConfiguration:")
print(f"  Target cell: {TARGET_CELL}")
print(f"  Horizons:    {list(HORIZONS.values())}")
print(f"  Models:      {MODEL_ORDER}")
print(f"  Lookback:    {LOOKBACK} steps ({LOOKBACK * 10 / 60:.0f} hours)")
print(f"  Split:       {TRAIN_RATIO:.0%} / {VAL_RATIO:.0%} / {1-TRAIN_RATIO-VAL_RATIO:.0%}")
print(f"\n  Estimated time: ~3-4 hours (16 model trainings)")
print(f"  Started at: {time.strftime('%H:%M:%S')}")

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
    """
    Extract and preprocess data for a single cell.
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
    Create train/val/test datasets with sliding window.
    """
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
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    r2 = r2_score(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}


# %% [markdown]
# # 5. Model Builders
#
# Each function builds one model architecture, consistent with
# the architectures used in Phase 3.

# %%
def build_lstm(input_shape):
    """
    LSTM architecture (same as Phase 3).
    LSTM(128,seq) → Drop(0.3) → LSTM(64) → Drop(0.2) → Dense(32) → Dense(1)
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ], name='LSTM')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='mse', metrics=['mae']
    )
    return model


def build_gru(input_shape):
    """
    GRU architecture (same as Phase 3).
    GRU(128,seq) → Drop(0.3) → GRU(64) → Drop(0.2) → Dense(32) → Dense(1)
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
        loss='mse', metrics=['mae']
    )
    return model


def build_cnn_lstm(input_shape):
    """
    CNN-LSTM hybrid architecture (same as Phase 3).
    Conv1D(64,k3) → Pool(2) → Conv1D(128,k3) → Pool(2) → LSTM(64)
    → Drop(0.3) → Dense(32) → Dense(1)
    """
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

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='mse', metrics=['mae']
    )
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
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'ff_dim': self.ff_dim,
            'rate': self.rate,
        })
        return config


def build_transformer(input_shape):
    """
    Transformer architecture (same as Phase 3).
    Dense(64) → PosEnc → [2x TransformerBlock(h=4,ff=128)]
    → GAP → Drop(0.3) → Dense(64) → Drop(0.2) → Dense(1)
    """
    embed_dim = 64
    num_heads = 4
    ff_dim = 128

    inputs = keras.Input(shape=input_shape)

    # Project to embedding dimension
    x = layers.Dense(embed_dim)(inputs)

    # Positional encoding (learnable)
    positions = tf.range(start=0, limit=input_shape[0], delta=1)
    pos_embedding = layers.Embedding(input_dim=input_shape[0],
                                      output_dim=embed_dim)(positions)
    x = x + pos_embedding

    # Transformer blocks
    x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
    x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)

    # Global average pooling
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1)(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name='Transformer')
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='mse', metrics=['mae']
    )
    return model


# Model builder registry
MODEL_BUILDERS = {
    'LSTM':        build_lstm,
    'GRU':         build_gru,
    'CNN-LSTM':    build_cnn_lstm,
    'Transformer': build_transformer,
}


def train_model(model_name, X_train, y_train, X_val, y_val):
    """
    Train a model with early stopping and LR reduction.

    Returns
    -------
    model : keras.Model
    history : dict
    training_time : float
    """
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = MODEL_BUILDERS[model_name](input_shape)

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


# %% [markdown]
# # 6. Main Training Loop
#
# For each horizon, train all 4 DL models + evaluate Naive.
# Total: 4 horizons × 4 DL models = 16 trainings + 4 Naive evals.

# %%
# Preprocess cell data once
df_cell = preprocess_cell(df_all, TARGET_CELL)
print(f"\nCell {TARGET_CELL}: {len(df_cell)} timestamps")

all_results = []
total_trainings = len(HORIZONS) * len(MODEL_BUILDERS)
current_training = 0

for horizon, horizon_label in HORIZONS.items():
    print(f"\n{'='*70}")
    print(f"HORIZON: h={horizon} ({horizon_label})")
    print(f"{'='*70}")

    # Create datasets for this horizon
    X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols = \
        create_datasets(df_cell, horizon, LOOKBACK, TRAIN_RATIO, VAL_RATIO)

    n_features = len(feature_cols)

    print(f"  Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  Test: {X_test.shape[0]:,}")

    if X_train.shape[0] < 100 or X_val.shape[0] < 50 or X_test.shape[0] < 50:
        print(f"  WARNING: Insufficient data for h={horizon}. Skipping.")
        continue

    # Inverse transform test targets (same for all models at this horizon)
    y_test_original = inverse_transform_target(y_test, scaler, n_features)

    # --- Naive Persistence ---
    y_naive_scaled = X_test[:, -1, 0]  # Last known value
    y_naive_original = inverse_transform_target(y_naive_scaled, scaler, n_features)
    naive_metrics = compute_metrics(y_test_original, y_naive_original)

    print(f"\n  {'Naive':<15} MAE={naive_metrics['MAE']:>8.2f}  "
          f"RMSE={naive_metrics['RMSE']:>8.2f}  R²={naive_metrics['R2']:>7.4f}")

    all_results.append({
        'horizon': horizon,
        'horizon_label': horizon_label,
        'model': 'Naive',
        **naive_metrics,
        'parameters': 0,
        'training_time': 0.0,
        'epochs_trained': 0,
    })

    # --- DL Models ---
    for model_name, builder_fn in MODEL_BUILDERS.items():
        current_training += 1
        print(f"\n  Training {model_name} [{current_training}/{total_trainings}]...",
              end=' ', flush=True)

        # Reset TF state for clean training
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
            best_val_loss = min(history['val_loss'])

            print(f"Done ({train_time:.0f}s, {epochs_trained} ep)")
            print(f"  {model_name:<15} MAE={metrics['MAE']:>8.2f}  "
                  f"RMSE={metrics['RMSE']:>8.2f}  R²={metrics['R2']:>7.4f}")

            # Compare with Naive
            improvement = (1 - metrics['MAE'] / naive_metrics['MAE']) * 100
            winner = "wins!" if improvement > 0 else "loses"
            print(f"  {'':<15} vs Naive: {improvement:+.1f}% ({model_name} {winner})")

            all_results.append({
                'horizon': horizon,
                'horizon_label': horizon_label,
                'model': model_name,
                **metrics,
                'parameters': n_params,
                'training_time': train_time,
                'epochs_trained': epochs_trained,
                'best_val_loss': best_val_loss,
            })

        except Exception as e:
            print(f"FAILED: {e}")
            all_results.append({
                'horizon': horizon,
                'horizon_label': horizon_label,
                'model': model_name,
                'MAE': np.nan, 'RMSE': np.nan, 'MAPE': np.nan, 'R2': np.nan,
                'parameters': 0, 'training_time': 0, 'epochs_trained': 0,
            })

# %% [markdown]
# # 7. Results Summary

# %%
df_results = pd.DataFrame(all_results)

print(f"\n{'='*70}")
print(f"COMPLETE RESULTS — ALL MODELS × ALL HORIZONS")
print(f"{'='*70}")

for horizon_label in HORIZONS.values():
    print(f"\n  Horizon: {horizon_label}")
    print(f"  {'Model':<15} {'MAE':>10} {'RMSE':>10} {'MAPE':>10} {'R²':>10}")
    print(f"  {'-'*55}")
    subset = df_results[df_results['horizon_label'] == horizon_label]
    for _, row in subset.iterrows():
        print(f"  {row['model']:<15} {row['MAE']:>10.2f} {row['RMSE']:>10.2f} "
              f"{row['MAPE']:>10.2f} {row['R2']:>10.4f}")

# Best model per horizon
print(f"\n{'='*70}")
print(f"BEST MODEL PER HORIZON")
print(f"{'='*70}")
print(f"  {'Horizon':<12} {'Best Model':<15} {'MAE':>10} {'R²':>10} {'vs Naive':>12}")
print(f"  {'-'*60}")

for horizon, horizon_label in HORIZONS.items():
    subset = df_results[df_results['horizon_label'] == horizon_label]
    best_dl = subset[subset['model'] != 'Naive'].loc[subset[subset['model'] != 'Naive']['MAE'].idxmin()]
    naive_row = subset[subset['model'] == 'Naive'].iloc[0]
    imp = (1 - best_dl['MAE'] / naive_row['MAE']) * 100
    winner = "DL wins!" if imp > 0 else "Naive wins"
    print(f"  {horizon_label:<12} {best_dl['model']:<15} {best_dl['MAE']:>10.2f} "
          f"{best_dl['R2']:>10.4f} {imp:>+10.1f}% ({winner})")

# Save results
results_path = os.path.join(MODELS_DIR, 'multistep_all_models_results.pkl')
with open(results_path, 'wb') as f:
    pickle.dump(all_results, f)

csv_path = os.path.join(TABLES_DIR, 'multistep_all_models.csv')
df_results.to_csv(csv_path, index=False, float_format='%.4f')
print(f"\nResults saved: {results_path}")
print(f"CSV saved: {csv_path}")


# %% [markdown]
# # 8. Figure 36: Multi-Step All Models (Grouped Bar Chart)
#
# MAE comparison of all models at each prediction horizon.

# %%
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2.5, fig_height * 1.8))

horizons_list = list(HORIZONS.values())
x = np.arange(len(horizons_list))
n_models = len(MODEL_ORDER)
total_width = 0.75
bar_width = total_width / n_models

# MAE bars
for i, model_name in enumerate(MODEL_ORDER):
    mae_vals = []
    for h_label in horizons_list:
        row = df_results[(df_results['horizon_label'] == h_label) &
                          (df_results['model'] == model_name)]
        mae_vals.append(row['MAE'].values[0] if len(row) > 0 else 0)

    offset = (i - n_models / 2 + 0.5) * bar_width
    axes[0].bar(x + offset, mae_vals, bar_width,
                label=model_name, color=MODEL_COLORS[model_name], alpha=0.85)

axes[0].set_title('MAE by Model and Horizon', fontweight='bold')
axes[0].set_ylabel('MAE (CDR)')
axes[0].set_xticks(x)
axes[0].set_xticklabels(horizons_list, fontsize=8)
axes[0].set_xlabel('Prediction Horizon')
axes[0].legend(fontsize=6, ncol=2)
axes[0].grid(True, alpha=0.3, axis='y')

# R² bars
for i, model_name in enumerate(MODEL_ORDER):
    r2_vals = []
    for h_label in horizons_list:
        row = df_results[(df_results['horizon_label'] == h_label) &
                          (df_results['model'] == model_name)]
        r2_vals.append(row['R2'].values[0] if len(row) > 0 else 0)

    offset = (i - n_models / 2 + 0.5) * bar_width
    axes[1].bar(x + offset, r2_vals, bar_width,
                label=model_name, color=MODEL_COLORS[model_name], alpha=0.85)

axes[1].set_title('R² by Model and Horizon', fontweight='bold')
axes[1].set_ylabel('R²')
axes[1].set_xticks(x)
axes[1].set_xticklabels(horizons_list, fontsize=8)
axes[1].set_xlabel('Prediction Horizon')
axes[1].legend(fontsize=6, ncol=2)
axes[1].grid(True, alpha=0.3, axis='y')
axes[1].axhline(y=0, color='black', linewidth=0.5, linestyle='--')

sns.despine()
plt.suptitle(f'Multi-Step Prediction: All Models — Cell {TARGET_CELL}',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_36_multistep_all_models.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_36_multistep_all_models.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 36 saved.")


# %% [markdown]
# # 9. Figure 37: R² Heatmap (Models × Horizons)
#
# Heatmap showing R² for each model-horizon combination.
# Makes it easy to see which model excels at which horizon.

# %%
# Build pivot table for heatmap
pivot_r2 = df_results.pivot_table(values='R2', index='model', columns='horizon_label')
pivot_r2 = pivot_r2.reindex(MODEL_ORDER)
pivot_r2 = pivot_r2[horizons_list]

fig, ax = plt.subplots(figsize=(fig_width * 1.5, fig_height * 1.5))

sns.heatmap(pivot_r2, annot=True, fmt='.3f', cmap='RdYlGn',
            center=0.5, vmin=-1.5, vmax=1.0,
            linewidths=0.5, ax=ax, cbar_kws={'label': 'R²'})

ax.set_title(f'R² Score: Models × Prediction Horizons — Cell {TARGET_CELL}',
             fontweight='bold')
ax.set_xlabel('Prediction Horizon')
ax.set_ylabel('Model')

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_37_multistep_r2_heatmap.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_37_multistep_r2_heatmap.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 37 saved.")


# %% [markdown]
# # 10. Figure 38: MAE Crossover Lines
#
# Line chart showing MAE evolution across horizons for each model.
# Reveals the crossover point where DL models surpass Naive.

# %%
fig, ax = plt.subplots(figsize=(fig_width * 1.8, fig_height * 1.5))

for model_name in MODEL_ORDER:
    mae_vals = []
    for h_label in horizons_list:
        row = df_results[(df_results['horizon_label'] == h_label) &
                          (df_results['model'] == model_name)]
        mae_vals.append(row['MAE'].values[0] if len(row) > 0 else np.nan)

    linestyle = '--' if model_name == 'Naive' else '-'
    linewidth = 2.5 if model_name == 'Naive' else 1.8
    marker = 's' if model_name == 'Naive' else 'o'

    ax.plot(horizons_list, mae_vals, marker=marker, linestyle=linestyle,
            linewidth=linewidth, color=MODEL_COLORS[model_name],
            label=model_name, markersize=7)

ax.set_xlabel('Prediction Horizon')
ax.set_ylabel('MAE (CDR)')
ax.set_title(f'MAE Evolution Across Horizons — Cell {TARGET_CELL}\n'
             f'(Crossover: where DL models surpass Naive)',
             fontweight='bold')
ax.legend(fontsize=7, loc='upper left')
ax.grid(True, alpha=0.3)

# Add annotation for crossover region
ax.axvspan(1.5, 2.5, alpha=0.08, color='green', label='_nolegend_')
ax.text(2, ax.get_ylim()[1] * 0.85, 'Crossover\nregion',
        ha='center', fontsize=7, style='italic', color='green',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_38_multistep_crossover.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_38_multistep_crossover.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 38 saved.")


# %% [markdown]
# # 11. LaTeX Table

# %%
latex_df = df_results[['horizon_label', 'model', 'MAE', 'RMSE', 'MAPE', 'R2']].copy()
latex_df['MAE'] = latex_df['MAE'].map('{:.2f}'.format)
latex_df['RMSE'] = latex_df['RMSE'].map('{:.2f}'.format)
latex_df['MAPE'] = latex_df['MAPE'].map('{:.2f}'.format)
latex_df['R2'] = latex_df['R2'].map('{:.4f}'.format)
latex_df.columns = ['Horizon', 'Model', 'MAE (CDR)', 'RMSE (CDR)', 'MAPE (\\%)', 'R²']

latex_str = latex_df.to_latex(
    index=False, escape=False,
    column_format='llrrrr',
    caption='Multi-step prediction: all models at all horizons (Cell 5161).',
    label='tab:multistep_all'
)
with open(os.path.join(TABLES_DIR, 'multistep_all_models.tex'), 'w') as f:
    f.write(latex_str)

print("LaTeX table saved.")


# %% [markdown]
# # 12. Final Summary

# %%
print(f"\n{'='*70}")
print(f"PHASE 5B COMPLETE — FINAL SUMMARY")
print(f"{'='*70}")
print(f"  Finished at: {time.strftime('%H:%M:%S')}")

print(f"\n  COMPLETE RANKING BY HORIZON:")
for horizon_label in horizons_list:
    subset = df_results[df_results['horizon_label'] == horizon_label].sort_values('MAE')
    print(f"\n  {horizon_label}:")
    for rank, (_, row) in enumerate(subset.iterrows(), 1):
        marker = " ← BEST" if rank == 1 else ""
        print(f"    {rank}. {row['model']:<15} MAE={row['MAE']:>8.2f}  "
              f"R²={row['R2']:>7.4f}{marker}")

print(f"\n  KEY QUESTION: Does the ranking change at longer horizons?")
print(f"  Check the table above to find out!")

print(f"\n  FILES GENERATED:")
print(f"  Figures: fig_36, fig_37, fig_38 (in {FIGURES_DIR})")
print(f"  Tables:  multistep_all_models.csv/.tex (in {TABLES_DIR})")
print(f"  Results: multistep_all_models_results.pkl (in {MODELS_DIR})")

print(f"\n{'='*70}")
print(f"Next step: Phase 6 — Congestion Anticipation System (Chapter 7)")
print(f"{'='*70}")

