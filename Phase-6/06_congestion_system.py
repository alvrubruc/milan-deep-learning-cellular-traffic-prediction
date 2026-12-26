
# =============================================================================
# Phase 6: Congestion Anticipation System (Chapter 7)
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    November 2026
#
# Description:
#   Level 2 architecture: converts traffic predictions into actionable
#   congestion alerts for network operators.
#
#   For each cell and prediction horizon, the system:
#     1. Computes congestion thresholds from training data (P85, P90, P95)
#     2. Generates alerts when predicted traffic exceeds thresholds
#     3. Compares alert quality across models (Naive vs DL)
#     4. Evaluates using classification metrics (Precision, Recall, F1)
#
#   Key hypothesis: DL models may generate better congestion alerts
#   than Naive even when Naive has lower overall MAE, because
#   congestion detection depends on peak prediction, not average error.
#
#   Dimensions:
#     - Cells:      5161, 5059, 5259, 5061, 5258 (Top 5)
#     - Horizons:   h=18 (3 hours), h=36 (6 hours)
#     - Thresholds:  P85, P90, P95
#     - Models:     Naive + LSTM + GRU + CNN-LSTM + Transformer
#
# Input:
#   - data/processed/milan_consolidated.parquet
#
# Output:
#   - results/tables/congestion_results.csv
#   - results/tables/congestion_results.tex
#   - results/tables/congestion_summary.csv
#   - results/figures/fig_43_congestion_confusion.png
#   - results/figures/fig_44_congestion_timeline.png
#   - results/figures/fig_45_congestion_f1_heatmap.png
#   - results/figures/fig_46_congestion_precision_recall.png
#   - results/figures/fig_47_congestion_lead_time.png
#   - models/congestion_system_results.pkl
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
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             precision_score, recall_score, f1_score,
                             confusion_matrix, precision_recall_curve,
                             average_precision_score)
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
print(f"PHASE 6: CONGESTION ANTICIPATION SYSTEM")
print(f"Level 2 Architecture — Chapter 7")
print(f"{'='*70}")
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
print(f"Started at: {time.strftime('%H:%M:%S')}")

# %% [markdown]
# # 2. Configuration

# %%
# Prediction horizons for congestion anticipation (3h and 6h)
HORIZONS = {
    18: '3 hours',
    36: '6 hours',
}

TOP_CELLS = [5161, 5059, 5259, 5061, 5258]

# Congestion thresholds (percentiles computed from training data)
THRESHOLD_PERCENTILES = {
    'P85': 85,
    'P90': 90,
    'P95': 95,
}

# Model hyperparameters (consistent with Phase 3-5)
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

total_trainings = len(DL_MODELS) * len(TOP_CELLS) * len(HORIZONS)

print(f"\nConfiguration:")
print(f"  Cells:       {TOP_CELLS}")
print(f"  Horizons:    {list(HORIZONS.values())}")
print(f"  Thresholds:  {list(THRESHOLD_PERCENTILES.keys())}")
print(f"  Models:      {MODEL_ORDER}")
print(f"  Lookback:    {LOOKBACK} steps ({LOOKBACK * 10 / 60:.0f} hours)")
print(f"  Split:       {TRAIN_RATIO:.0%} / {VAL_RATIO:.0%} / {1-TRAIN_RATIO-VAL_RATIO:.0%}")
print(f"\n  DL trainings:       {total_trainings}")
print(f"  Estimated runtime:  ~4-6 hours")

# %% [markdown]
# # 3. Load Base Data

# %%
parquet_path = os.path.join(PROCESSED_DATA_DIR, 'milan_consolidated.parquet')
print(f"\nLoading data from: {parquet_path}")

df_all = pd.read_parquet(parquet_path, columns=['CellID', 'datetime', 'internet'])
df_all.columns = ['cell_id', 'datetime', 'internet']

print(f"  Total records: {len(df_all):,}")
print(f"  Cells available: {df_all['cell_id'].nunique():,}")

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


def compute_congestion_thresholds(df, train_ratio):
    """
    Compute congestion thresholds from training data only.
    Uses raw internet traffic values (CDR).
    """
    n = len(df)
    train_end = int(n * train_ratio)
    train_traffic = df['internet'].iloc[:train_end].values

    thresholds = {}
    for name, percentile in THRESHOLD_PERCENTILES.items():
        thresholds[name] = np.percentile(train_traffic, percentile)

    return thresholds


def evaluate_congestion_alerts(y_true, y_pred, threshold):
    """
    Evaluate congestion alert quality.

    Parameters
    ----------
    y_true : array — actual traffic values (CDR)
    y_pred : array — predicted traffic values (CDR)
    threshold : float — congestion threshold (CDR)

    Returns
    -------
    dict with Precision, Recall, F1, TP, FP, FN, TN, alert counts
    """
    # Binary labels: 1 = congested, 0 = normal
    actual_congestion = (y_true >= threshold).astype(int)
    predicted_congestion = (y_pred >= threshold).astype(int)

    # Handle edge cases
    n_actual = actual_congestion.sum()
    n_predicted = predicted_congestion.sum()

    if n_actual == 0 and n_predicted == 0:
        # No congestion events at all
        return {
            'precision': 1.0, 'recall': 1.0, 'f1': 1.0,
            'TP': 0, 'FP': 0, 'FN': 0, 'TN': len(y_true),
            'n_actual': 0, 'n_predicted': 0,
            'congestion_rate': 0.0,
        }

    if n_actual == 0:
        return {
            'precision': 0.0, 'recall': 1.0, 'f1': 0.0,
            'TP': 0, 'FP': n_predicted, 'FN': 0,
            'TN': len(y_true) - n_predicted,
            'n_actual': 0, 'n_predicted': int(n_predicted),
            'congestion_rate': 0.0,
        }

    precision = precision_score(actual_congestion, predicted_congestion,
                                 zero_division=0)
    recall = recall_score(actual_congestion, predicted_congestion,
                           zero_division=0)
    f1 = f1_score(actual_congestion, predicted_congestion,
                   zero_division=0)

    tn, fp, fn, tp = confusion_matrix(actual_congestion, predicted_congestion,
                                       labels=[0, 1]).ravel()

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'TP': int(tp),
        'FP': int(fp),
        'FN': int(fn),
        'TN': int(tn),
        'n_actual': int(n_actual),
        'n_predicted': int(n_predicted),
        'congestion_rate': float(n_actual) / len(y_true),
    }


def compute_lead_time(y_true, y_pred, threshold, timestep_minutes=10):
    """
    Compute average lead time: how far in advance does the model
    detect congestion events?

    For each actual congestion event, find the earliest predicted
    alert within a window before the event.

    Returns average lead time in minutes.
    """
    actual_congestion = (y_true >= threshold).astype(int)
    predicted_congestion = (y_pred >= threshold).astype(int)

    # Find congestion event starts (transitions from 0 to 1)
    event_starts = []
    for i in range(1, len(actual_congestion)):
        if actual_congestion[i] == 1 and actual_congestion[i-1] == 0:
            event_starts.append(i)

    if len(event_starts) == 0:
        return 0.0, 0

    lead_times = []
    for start in event_starts:
        # Look back up to 36 steps (6 hours) for earliest prediction
        window_start = max(0, start - 36)
        for j in range(window_start, start):
            if predicted_congestion[j] == 1:
                lead_time = (start - j) * timestep_minutes
                lead_times.append(lead_time)
                break

    if len(lead_times) == 0:
        return 0.0, len(event_starts)

    return np.mean(lead_times), len(event_starts)


# %% [markdown]
# # 5. Model Builders (same as Phase 5C)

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
    """CNN-LSTM hybrid architecture."""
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
    """Single Transformer encoder block."""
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
    """Transformer architecture."""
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
# # 6. Main Loop: Train Models + Evaluate Congestion Alerts
#
# For each cell and horizon:
#   1. Train all DL models + compute Naive predictions
#   2. Compute congestion thresholds from training data
#   3. Evaluate alert quality for each model × threshold combination

# %%
all_congestion_results = []
all_predictions = {}  # Store predictions for figures
current_training = 0
checkpoint_path = os.path.join(MODELS_DIR, 'congestion_checkpoint.pkl')

# Check for existing checkpoint
if os.path.exists(checkpoint_path):
    with open(checkpoint_path, 'rb') as f:
        checkpoint_data = pickle.load(f)
    all_congestion_results = checkpoint_data['results']
    all_predictions = checkpoint_data.get('predictions', {})
    completed = {(r['cell_id'], r['horizon'], r['model']) for r in all_congestion_results}
    print(f"\n  Resuming from checkpoint: {len(completed)} model-evaluations done.")
else:
    completed = set()
    print(f"\n  Starting fresh.")

for cell_id in TOP_CELLS:
    print(f"\n{'='*70}")
    print(f"CELL {cell_id}")
    print(f"{'='*70}")

    # Preprocess cell data
    df_cell = preprocess_cell(df_all, cell_id)
    print(f"  Timestamps: {len(df_cell):,}")

    # Compute congestion thresholds from training data
    thresholds = compute_congestion_thresholds(df_cell, TRAIN_RATIO)
    print(f"  Congestion thresholds (from training data):")
    for name, value in thresholds.items():
        print(f"    {name}: {value:,.1f} CDR")

    for horizon, horizon_label in HORIZONS.items():
        print(f"\n  {'─'*60}")
        print(f"  Horizon: h={horizon} ({horizon_label})")
        print(f"  {'─'*60}")

        # Create datasets
        X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_cols = \
            create_datasets(df_cell, horizon, LOOKBACK, TRAIN_RATIO, VAL_RATIO)

        n_features = len(feature_cols)

        print(f"  Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  Test: {X_test.shape[0]:,}")

        if X_train.shape[0] < 100 or X_test.shape[0] < 50:
            print(f"  WARNING: Insufficient data. Skipping.")
            continue

        # Inverse transform test targets
        y_test_original = inverse_transform_target(y_test, scaler, n_features)

        # Store test timestamps for timeline figures
        n_total = len(df_cell)
        val_end = int(n_total * (TRAIN_RATIO + VAL_RATIO))
        test_start_idx = val_end + LOOKBACK + horizon - 1
        test_timestamps = df_cell['datetime'].iloc[test_start_idx:test_start_idx + len(y_test_original)].values

        # --- Naive Persistence ---
        if (cell_id, horizon, 'Naive') not in completed:
            y_naive_scaled = X_test[:, -1, 0]
            y_naive_original = inverse_transform_target(y_naive_scaled, scaler, n_features)

            mae = mean_absolute_error(y_test_original, y_naive_original)
            print(f"\n  Naive: MAE={mae:.2f}")

            # Store predictions
            pred_key = (cell_id, horizon, 'Naive')
            all_predictions[pred_key] = {
                'y_true': y_test_original,
                'y_pred': y_naive_original,
                'timestamps': test_timestamps,
            }

            # Evaluate congestion alerts at each threshold
            for thresh_name, thresh_value in thresholds.items():
                alert_metrics = evaluate_congestion_alerts(
                    y_test_original, y_naive_original, thresh_value
                )
                lead_time, n_events = compute_lead_time(
                    y_test_original, y_naive_original, thresh_value
                )

                all_congestion_results.append({
                    'cell_id': cell_id,
                    'horizon': horizon,
                    'horizon_label': horizon_label,
                    'model': 'Naive',
                    'threshold': thresh_name,
                    'threshold_value': thresh_value,
                    'MAE': mae,
                    **alert_metrics,
                    'lead_time_min': lead_time,
                    'n_congestion_events': n_events,
                })

            print(f"    P90 alerts: Prec={alert_metrics['precision']:.3f}  "
                  f"Rec={alert_metrics['recall']:.3f}  F1={alert_metrics['f1']:.3f}  "
                  f"({alert_metrics['n_actual']} actual events)")

        # --- DL Models ---
        for model_name in DL_MODELS:
            if (cell_id, horizon, model_name) in completed:
                current_training += 1
                print(f"  [skip] {model_name} (already done)")
                continue

            current_training += 1
            elapsed = time.time() - START_TIME
            elapsed_str = time.strftime('%H:%M:%S', time.gmtime(elapsed))

            print(f"\n  [{current_training}/{total_trainings}] {model_name}"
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

                mae = mean_absolute_error(y_test_original, y_pred_original)
                epochs_trained = len(history['loss'])

                print(f"Done ({train_time:.0f}s, {epochs_trained} ep)  MAE={mae:.2f}")

                # Store predictions
                pred_key = (cell_id, horizon, model_name)
                all_predictions[pred_key] = {
                    'y_true': y_test_original,
                    'y_pred': y_pred_original,
                    'timestamps': test_timestamps,
                }

                # Evaluate congestion alerts at each threshold
                for thresh_name, thresh_value in thresholds.items():
                    alert_metrics = evaluate_congestion_alerts(
                        y_test_original, y_pred_original, thresh_value
                    )
                    lead_time, n_events = compute_lead_time(
                        y_test_original, y_pred_original, thresh_value
                    )

                    all_congestion_results.append({
                        'cell_id': cell_id,
                        'horizon': horizon,
                        'horizon_label': horizon_label,
                        'model': model_name,
                        'threshold': thresh_name,
                        'threshold_value': thresh_value,
                        'MAE': mae,
                        **alert_metrics,
                        'lead_time_min': lead_time,
                        'n_congestion_events': n_events,
                    })

                print(f"    P90 alerts: Prec={alert_metrics['precision']:.3f}  "
                      f"Rec={alert_metrics['recall']:.3f}  F1={alert_metrics['f1']:.3f}")

            except Exception as e:
                print(f"FAILED: {e}")

            # Save checkpoint
            with open(checkpoint_path, 'wb') as f:
                pickle.dump({
                    'results': all_congestion_results,
                    'predictions': all_predictions,
                }, f)

    elapsed = time.time() - START_TIME
    print(f"\n  Cell {cell_id} complete. Elapsed: {time.strftime('%H:%M:%S', time.gmtime(elapsed))}")


# %% [markdown]
# # 7. Build Results DataFrame

# %%
df_cong = pd.DataFrame(all_congestion_results)

# Save raw results
results_path = os.path.join(MODELS_DIR, 'congestion_system_results.pkl')
with open(results_path, 'wb') as f:
    pickle.dump({
        'results': all_congestion_results,
        'predictions': all_predictions,
    }, f)

csv_path = os.path.join(TABLES_DIR, 'congestion_results.csv')
df_cong.to_csv(csv_path, index=False, float_format='%.4f')

print(f"\n{'='*70}")
print(f"ALL TRAININGS COMPLETE")
print(f"{'='*70}")
total_time = time.time() - START_TIME
print(f"  Total time: {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
print(f"  Results saved: {results_path}")


# %% [markdown]
# # 8. Summary Tables

# %%
print(f"\n{'='*70}")
print(f"CONGESTION ALERT RESULTS — P90 THRESHOLD")
print(f"{'='*70}")

for cell_id in TOP_CELLS:
    print(f"\n  Cell {cell_id}:")
    for horizon_label in HORIZONS.values():
        subset = df_cong[(df_cong['cell_id'] == cell_id) &
                          (df_cong['horizon_label'] == horizon_label) &
                          (df_cong['threshold'] == 'P90')]
        if len(subset) == 0:
            continue
        print(f"    {horizon_label}:")
        print(f"      {'Model':<15} {'Prec':>8} {'Recall':>8} {'F1':>8} "
              f"{'TP':>5} {'FP':>5} {'FN':>5} {'MAE':>8}")
        print(f"      {'-'*65}")
        for _, row in subset.sort_values('f1', ascending=False).iterrows():
            print(f"      {row['model']:<15} {row['precision']:>8.3f} "
                  f"{row['recall']:>8.3f} {row['f1']:>8.3f} "
                  f"{row['TP']:>5} {row['FP']:>5} {row['FN']:>5} "
                  f"{row['MAE']:>8.1f}")

# Best model per cell/horizon for congestion detection
print(f"\n{'='*70}")
print(f"BEST CONGESTION DETECTOR (by F1 at P90)")
print(f"{'='*70}")

summary_rows = []
print(f"\n  {'Cell':<8} {'Horizon':<10} {'Best Model':<15} {'F1':>8} "
      f"{'Prec':>8} {'Recall':>8} {'MAE':>8}")
print(f"  {'-'*70}")

for cell_id in TOP_CELLS:
    for horizon, horizon_label in HORIZONS.items():
        subset = df_cong[(df_cong['cell_id'] == cell_id) &
                          (df_cong['horizon'] == horizon) &
                          (df_cong['threshold'] == 'P90')]
        if len(subset) == 0:
            continue
        best = subset.loc[subset['f1'].idxmax()]
        naive = subset[subset['model'] == 'Naive'].iloc[0]

        print(f"  {cell_id:<8} {horizon_label:<10} {best['model']:<15} "
              f"{best['f1']:>8.3f} {best['precision']:>8.3f} "
              f"{best['recall']:>8.3f} {best['MAE']:>8.1f}")

        summary_rows.append({
            'cell_id': cell_id,
            'horizon_label': horizon_label,
            'best_model': best['model'],
            'best_f1': best['f1'],
            'best_precision': best['precision'],
            'best_recall': best['recall'],
            'naive_f1': naive['f1'],
            'naive_precision': naive['precision'],
            'naive_recall': naive['recall'],
            'f1_improvement': best['f1'] - naive['f1'],
        })

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv(os.path.join(TABLES_DIR, 'congestion_summary.csv'),
                   index=False, float_format='%.4f')


# %% [markdown]
# # 9. Figure 43: Confusion Matrices (Cell 5161, 6h, P90)
#
# Shows confusion matrices for all models side by side.

# %%
fig, axes = plt.subplots(1, 5, figsize=(fig_width * 3.5, fig_height * 1.5))

target_cell = 5161
target_horizon = 36
target_thresh = 'P90'

for idx, model_name in enumerate(MODEL_ORDER):
    ax = axes[idx]
    row = df_cong[(df_cong['cell_id'] == target_cell) &
                   (df_cong['horizon'] == target_horizon) &
                   (df_cong['threshold'] == target_thresh) &
                   (df_cong['model'] == model_name)]

    if len(row) == 0:
        continue
    row = row.iloc[0]

    cm = np.array([[row['TN'], row['FP']],
                    [row['FN'], row['TP']]])

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Congested'],
                yticklabels=['Normal', 'Congested'],
                ax=ax, cbar=False)
    ax.set_title(f"{model_name}\nF1={row['f1']:.3f}", fontsize=8, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=7)
    ax.set_ylabel('Actual', fontsize=7)
    ax.tick_params(labelsize=6)

plt.suptitle(f'Confusion Matrices — Cell {target_cell}, 6h horizon, P90 threshold',
             fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_43_congestion_confusion.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_43_congestion_confusion.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 43 saved.")


# %% [markdown]
# # 10. Figure 44: Congestion Timeline (Cell 5161, 6h)
#
# Shows actual traffic, predictions, and congestion alerts over time.

# %%
fig, axes = plt.subplots(3, 1, figsize=(fig_width * 2.5, fig_height * 4),
                          sharex=True)

target_cell = 5161
target_horizon = 36

# Get threshold value
thresh_value = df_cong[(df_cong['cell_id'] == target_cell) &
                        (df_cong['threshold'] == 'P90')]['threshold_value'].iloc[0]

# Get predictions for Naive and best DL
pred_naive = all_predictions.get((target_cell, target_horizon, 'Naive'))
pred_transformer = all_predictions.get((target_cell, target_horizon, 'Transformer'))

if pred_naive is not None and pred_transformer is not None:
    raw_timestamps = pred_naive['timestamps']
n_points = len(pred_naive['y_true'])
if len(raw_timestamps) >= n_points:
    timestamps = raw_timestamps[:n_points]
else:
    timestamps = np.arange(n_points)
    y_true = pred_naive['y_true']
    y_naive = pred_naive['y_pred']
    y_trans = pred_transformer['y_pred']

    # Panel 1: Actual traffic with threshold
    axes[0].plot(timestamps, y_true, 'b-', linewidth=0.8, alpha=0.8, label='Actual')
    axes[0].axhline(y=thresh_value, color='red', linestyle='--',
                     linewidth=1.5, label=f'P90 = {thresh_value:.0f}')
    axes[0].fill_between(timestamps, thresh_value, y_true,
                          where=(y_true >= thresh_value),
                          alpha=0.3, color='red', label='Congestion')
    axes[0].set_ylabel('CDR', fontsize=8)
    axes[0].set_title('Actual Traffic', fontweight='bold', fontsize=9)
    axes[0].legend(fontsize=6, loc='upper right')
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Naive predictions
    axes[1].plot(timestamps, y_true, 'b-', linewidth=0.5, alpha=0.3, label='Actual')
    axes[1].plot(timestamps, y_naive, color=MODEL_COLORS['Naive'],
                  linewidth=0.8, label='Naive')
    axes[1].axhline(y=thresh_value, color='red', linestyle='--', linewidth=1)

    # Mark false negatives (missed congestion)
    actual_cong = y_true >= thresh_value
    naive_cong = y_naive >= thresh_value
    fn_mask = actual_cong & ~naive_cong
    if fn_mask.any():
        axes[1].scatter(timestamps[fn_mask], y_true[fn_mask],
                         color='red', s=8, zorder=5, label='Missed (FN)')

    naive_f1 = df_cong[(df_cong['cell_id'] == target_cell) &
                        (df_cong['horizon'] == target_horizon) &
                        (df_cong['threshold'] == 'P90') &
                        (df_cong['model'] == 'Naive')]['f1'].iloc[0]
    axes[1].set_ylabel('CDR', fontsize=8)
    axes[1].set_title(f'Naive Persistence (F1={naive_f1:.3f})',
                       fontweight='bold', fontsize=9)
    axes[1].legend(fontsize=6, loc='upper right')
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Transformer predictions
    axes[2].plot(timestamps, y_true, 'b-', linewidth=0.5, alpha=0.3, label='Actual')
    axes[2].plot(timestamps, y_trans, color=MODEL_COLORS['Transformer'],
                  linewidth=0.8, label='Transformer')
    axes[2].axhline(y=thresh_value, color='red', linestyle='--', linewidth=1)

    # Mark false negatives
    trans_cong = y_trans >= thresh_value
    fn_mask_t = actual_cong & ~trans_cong
    if fn_mask_t.any():
        axes[2].scatter(timestamps[fn_mask_t], y_true[fn_mask_t],
                         color='red', s=8, zorder=5, label='Missed (FN)')

    trans_f1 = df_cong[(df_cong['cell_id'] == target_cell) &
                        (df_cong['horizon'] == target_horizon) &
                        (df_cong['threshold'] == 'P90') &
                        (df_cong['model'] == 'Transformer')]['f1'].iloc[0]
    axes[2].set_ylabel('CDR', fontsize=8)
    axes[2].set_title(f'Transformer (F1={trans_f1:.3f})',
                       fontweight='bold', fontsize=9)
    axes[2].legend(fontsize=6, loc='upper right')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xlabel('Date', fontsize=8)

plt.suptitle(f'Congestion Timeline — Cell {target_cell}, 6h horizon, P90',
             fontweight='bold', y=1.02)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_44_congestion_timeline.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_44_congestion_timeline.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 44 saved.")


# %% [markdown]
# # 11. Figure 45: F1 Score Heatmap (Models × Cells, P90, 6h)

# %%
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2.5, fig_height * 2))

for idx, (horizon, horizon_label) in enumerate(HORIZONS.items()):
    ax = axes[idx]

    subset = df_cong[(df_cong['horizon'] == horizon) &
                      (df_cong['threshold'] == 'P90')]

    pivot = subset.pivot_table(values='f1', index='model', columns='cell_id')
    pivot = pivot.reindex(MODEL_ORDER)
    pivot = pivot[TOP_CELLS]

    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn',
                vmin=0, vmax=1, linewidths=0.5, ax=ax,
                cbar_kws={'label': 'F1 Score'})

    ax.set_title(f'F1 Score — {horizon_label} (P90)',
                 fontweight='bold', fontsize=9)
    ax.set_xlabel('Cell ID', fontsize=8)
    ax.set_ylabel('Model', fontsize=8)
    ax.tick_params(labelsize=7)

plt.suptitle('Congestion Detection F1 Score: Models × Cells',
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_45_congestion_f1_heatmap.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_45_congestion_f1_heatmap.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 45 saved.")


# %% [markdown]
# # 12. Figure 46: Precision vs Recall Scatter (all models, P90)

# %%
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2.5, fig_height * 1.8))

for idx, (horizon, horizon_label) in enumerate(HORIZONS.items()):
    ax = axes[idx]

    for model_name in MODEL_ORDER:
        subset = df_cong[(df_cong['horizon'] == horizon) &
                          (df_cong['threshold'] == 'P90') &
                          (df_cong['model'] == model_name)]

        prec_vals = subset['precision'].values
        rec_vals = subset['recall'].values

        marker = 's' if model_name == 'Naive' else 'o'
        size = 60 if model_name == 'Naive' else 40

        ax.scatter(rec_vals, prec_vals, color=MODEL_COLORS[model_name],
                   marker=marker, s=size, label=model_name, alpha=0.8,
                   edgecolors='black', linewidth=0.5)

    ax.set_xlabel('Recall (Congestion Detection Rate)', fontsize=8)
    ax.set_ylabel('Precision (Alert Accuracy)', fontsize=8)
    ax.set_title(f'{horizon_label} — P90', fontweight='bold', fontsize=9)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.2, linewidth=0.5)
    ax.legend(fontsize=6, loc='lower left')
    ax.grid(True, alpha=0.3)

plt.suptitle('Precision vs Recall: Congestion Detection',
             fontweight='bold', y=1.02)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_46_congestion_precision_recall.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_46_congestion_precision_recall.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 46 saved.")


# %% [markdown]
# # 13. Figure 47: F1 Comparison — Naive vs Best DL per Cell

# %%
fig, ax = plt.subplots(figsize=(fig_width * 2, fig_height * 1.5))

x = np.arange(len(TOP_CELLS))
bar_width = 0.35

# Use 6h horizon, P90 threshold
horizon = 36
thresh = 'P90'

naive_f1 = []
best_dl_f1 = []
best_dl_names = []

for cell_id in TOP_CELLS:
    subset = df_cong[(df_cong['cell_id'] == cell_id) &
                      (df_cong['horizon'] == horizon) &
                      (df_cong['threshold'] == thresh)]

    naive_row = subset[subset['model'] == 'Naive']
    dl_subset = subset[subset['model'] != 'Naive']

    naive_f1.append(naive_row['f1'].values[0] if len(naive_row) > 0 else 0)

    if len(dl_subset) > 0:
        best_dl = dl_subset.loc[dl_subset['f1'].idxmax()]
        best_dl_f1.append(best_dl['f1'])
        best_dl_names.append(best_dl['model'])
    else:
        best_dl_f1.append(0)
        best_dl_names.append('N/A')

bars1 = ax.bar(x - bar_width/2, naive_f1, bar_width,
               label='Naive', color=MODEL_COLORS['Naive'], alpha=0.85)
bars2 = ax.bar(x + bar_width/2, best_dl_f1, bar_width,
               label='Best DL', color='#2ca02c', alpha=0.85)

# Add model name labels on DL bars
for i, (bar, name) in enumerate(zip(bars2, best_dl_names)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            name, ha='center', va='bottom', fontsize=6, style='italic')

ax.set_xlabel('Cell ID')
ax.set_ylabel('F1 Score')
ax.set_title(f'Congestion Detection: Naive vs Best DL\n(6h horizon, P90 threshold)',
             fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(TOP_CELLS)
ax.legend(fontsize=8)
ax.set_ylim(0, 1.1)
ax.grid(True, alpha=0.3, axis='y')

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_47_congestion_lead_time.png'),
            dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_47_congestion_lead_time.pdf'),
            dpi=300, bbox_inches='tight')
plt.show()
print("Figure 47 saved.")


# %% [markdown]
# # 14. LaTeX Tables

# %%
# Table 1: Complete congestion results (P90 only for readability)
latex_subset = df_cong[df_cong['threshold'] == 'P90'][
    ['cell_id', 'horizon_label', 'model', 'precision', 'recall', 'f1',
     'TP', 'FP', 'FN', 'MAE']
].copy()

latex_subset['precision'] = latex_subset['precision'].map('{:.3f}'.format)
latex_subset['recall'] = latex_subset['recall'].map('{:.3f}'.format)
latex_subset['f1'] = latex_subset['f1'].map('{:.3f}'.format)
latex_subset['MAE'] = latex_subset['MAE'].map('{:.1f}'.format)
latex_subset.columns = ['Cell', 'Horizon', 'Model', 'Precision', 'Recall',
                         'F1', 'TP', 'FP', 'FN', 'MAE']

latex_str = latex_subset.to_latex(
    index=False, escape=False,
    column_format='rllrrrrrrl',
    caption='Congestion detection results at P90 threshold for all models and cells.',
    label='tab:congestion_p90'
)
with open(os.path.join(TABLES_DIR, 'congestion_results.tex'), 'w') as f:
    f.write(latex_str)

# Table 2: Summary — best model per cell
summary_latex = df_summary[['cell_id', 'horizon_label', 'best_model',
                             'best_f1', 'naive_f1', 'f1_improvement']].copy()
summary_latex['best_f1'] = summary_latex['best_f1'].map('{:.3f}'.format)
summary_latex['naive_f1'] = summary_latex['naive_f1'].map('{:.3f}'.format)
summary_latex['f1_improvement'] = summary_latex['f1_improvement'].map('{:+.3f}'.format)
summary_latex.columns = ['Cell', 'Horizon', 'Best Model', 'Best F1',
                          'Naive F1', '$\\Delta$ F1']

latex_str = summary_latex.to_latex(
    index=False, escape=False,
    column_format='rllrrr',
    caption='Best congestion detection model per cell and horizon (P90 threshold).',
    label='tab:congestion_summary'
)
with open(os.path.join(TABLES_DIR, 'congestion_summary.tex'), 'w') as f:
    f.write(latex_str)

print("LaTeX tables saved.")


# %% [markdown]
# # 15. Final Summary

# %%
total_time = time.time() - START_TIME

print(f"\n{'='*70}")
print(f"PHASE 6 COMPLETE — CONGESTION ANTICIPATION SYSTEM")
print(f"{'='*70}")
print(f"  Total runtime: {time.strftime('%H:%M:%S', time.gmtime(total_time))}")

print(f"\n  KEY FINDINGS (P90 threshold):")
print(f"  {'─'*60}")
print(f"  {'Cell':<8} {'Horizon':<10} {'Best Detector':<15} {'F1':>8} "
      f"{'Naive F1':>10} {'Δ F1':>8}")
print(f"  {'─'*60}")

for _, row in df_summary.iterrows():
    delta = row['f1_improvement']
    tag = "DL better" if delta > 0 else "Naive better" if delta < 0 else "Tie"
    print(f"  {row['cell_id']:<8} {row['horizon_label']:<10} "
          f"{row['best_model']:<15} {row['best_f1']:>8.3f} "
          f"{row['naive_f1']:>10.3f} {delta:>+8.3f} ({tag})")

# Count wins
dl_wins = (df_summary['f1_improvement'] > 0).sum()
naive_wins = (df_summary['f1_improvement'] < 0).sum()
ties = (df_summary['f1_improvement'] == 0).sum()

print(f"\n  OVERALL: DL wins {dl_wins}/{len(df_summary)} scenarios, "
      f"Naive wins {naive_wins}/{len(df_summary)}, Ties {ties}/{len(df_summary)}")

print(f"\n  HYPOTHESIS TEST:")
print(f"  'DL models generate better congestion alerts than Naive'")
if dl_wins > naive_wins:
    print(f"  → SUPPORTED: DL wins in {dl_wins}/{len(df_summary)} scenarios")
elif dl_wins == naive_wins:
    print(f"  → INCONCLUSIVE: Equal wins ({dl_wins} each)")
else:
    print(f"  → NOT SUPPORTED: Naive wins in {naive_wins}/{len(df_summary)} scenarios")

print(f"\n  FILES GENERATED:")
print(f"  Figures: fig_43 to fig_47 (in {FIGURES_DIR})")
print(f"  Tables:  congestion_results.csv/.tex")
print(f"           congestion_summary.csv/.tex")
print(f"  Results: congestion_system_results.pkl")

# Clean up checkpoint
if os.path.exists(checkpoint_path):
    os.remove(checkpoint_path)
    print(f"\n  Checkpoint file cleaned up.")

print(f"\n{'='*70}")
print(f"ALL PHASES COMPLETE")
print(f"{'='*70}")

