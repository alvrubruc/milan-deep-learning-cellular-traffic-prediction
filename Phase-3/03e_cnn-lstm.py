
# =============================================================================
# Phase 3d: CNN-LSTM Hybrid Model
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    November 2026
#
# Description:
#   Implements a CNN-LSTM hybrid model for single-step traffic prediction.
#   The architecture uses 1D convolutional layers to extract local
#   temporal patterns (short-term trends, spikes, transitions) from
#   the input window, followed by LSTM layers that capture longer-term
#   temporal dependencies from the CNN feature maps.
#
#   This hybrid approach combines the strengths of both architectures:
#   - CNN: efficient local feature extraction (e.g., detecting a
#     traffic spike or a day-night transition within the window)
#   - LSTM: sequential memory for modeling how these local patterns
#     evolve over time
#
# Architecture:
#   Input (144, 7) → Conv1D(64, kernel=3) → ReLU → MaxPool(2)
#   → Conv1D(128, kernel=3) → ReLU → MaxPool(2)
#   → LSTM(64) → Dropout(0.3) → Dense(32, ReLU) → Dense(1)
#
# Input:
#   - data/processed/cell_5161_train.npz
#   - data/processed/cell_5161_val.npz
#   - data/processed/cell_5161_test.npz
#   - data/processed/cell_5161_scalers.pkl
#
# Output:
#   - models/cnn_lstm_model.keras
#   - models/cnn_lstm_results.pkl
#   - models/cnn_lstm_history.pkl
#   - results/figures/fig_22_cnn_lstm_training.png
#   - results/figures/fig_23_cnn_lstm_predictions.png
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

os.makedirs(MODELS_DIR, exist_ok=True)

TARGET_CELL = 5161

print(f"{'='*60}")
print(f"MODEL: CNN-LSTM HYBRID")
print(f"{'='*60}")
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

# %% [markdown]
# # 2. Load Data

# %%
train_data = np.load(os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_train.npz'))
val_data = np.load(os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_val.npz'))
test_data = np.load(os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_test.npz'))

X_train, y_train = train_data['X'], train_data['y']
X_val, y_val = val_data['X'], val_data['y']
X_test, y_test = test_data['X'], test_data['y']

with open(os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_scalers.pkl'), 'rb') as f:
    config = pickle.load(f)

scaler = config['scaler']
feature_cols = config['feature_cols']
n_features = len(feature_cols)

print(f"\nData loaded:")
print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")
print(f"  X_val:   {X_val.shape}  y_val:   {y_val.shape}")
print(f"  X_test:  {X_test.shape}  y_test:  {y_test.shape}")
print(f"  Features: {n_features}")

LOOKBACK = X_train.shape[1]
print(f"  Lookback: {LOOKBACK} steps ({LOOKBACK * 10 / 60:.0f} hours)")

# %% [markdown]
# # 3. Model Architecture
#
# The CNN-LSTM hybrid processes the input in two stages:
#
# Stage 1 — CNN Feature Extraction:
#   Two 1D convolutional layers with max pooling scan the input
#   sequence with small kernels (size 3), detecting local patterns
#   such as traffic spikes, gradual increases, or day-night
#   transitions. Max pooling reduces the sequence length, creating
#   a compressed representation of the most salient local features.
#
#   Input: (144, 7) → Conv1D → Pool → Conv1D → Pool → (34, 128)
#
# Stage 2 — LSTM Temporal Modeling:
#   The compressed CNN feature maps are fed into an LSTM layer that
#   processes them sequentially, learning how the local patterns
#   detected by the CNN evolve over time.
#
#   (34, 128) → LSTM(64) → Dense(32) → Dense(1)

# %%
# Hyperparameters. These values have been chosen based on prior experimentation and validation performance.
EPOCHS = 200
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
PATIENCE = 20

def build_cnn_lstm(input_shape):
    """
    Build a CNN-LSTM hybrid model for time series forecasting.

    Architecture:
        Conv1D(64, k=3, ReLU) → MaxPool(2)
        → Conv1D(128, k=3, ReLU) → MaxPool(2)
        → LSTM(64) → Dropout(0.3)
        → Dense(32, ReLU) → Dense(1)

    Parameters
    ----------
    input_shape : tuple
        Shape of input samples (lookback, n_features).

    Returns
    -------
    model : keras.Model
        Compiled CNN-LSTM model.
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # CNN Stage: local feature extraction
        layers.Conv1D(filters=64, kernel_size=3, activation='relu',
                      padding='same'),
        layers.MaxPooling1D(pool_size=2),

        layers.Conv1D(filters=128, kernel_size=3, activation='relu',
                      padding='same'),
        layers.MaxPooling1D(pool_size=2),

        # LSTM Stage: temporal modeling on CNN features
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),

        # Dense head for regression
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ], name='CNN_LSTM')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae']
    )
    return model

model = build_cnn_lstm(input_shape=(LOOKBACK, n_features))
model.summary()

n_params = model.count_params()
print(f"\nTotal parameters: {n_params:,}")

# %% [markdown]
# # 4. Training

# %%
cb_list = [
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=1e-6,
        verbose=1
    ),
    callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, 'cnn_lstm_model_best.keras'),
        monitor='val_loss',
        save_best_only=True,
        verbose=0
    )
]

print(f"\n{'='*60}")
print(f"TRAINING")
print(f"{'='*60}")
print(f"Epochs:         {EPOCHS} (max)")
print(f"Batch size:     {BATCH_SIZE}")
print(f"Learning rate:  {LEARNING_RATE}")
print(f"Early stopping: patience = {PATIENCE}")
print(f"\nNote: CNN-LSTM combines convolutional feature extraction")
print(f"      with LSTM temporal modeling. The CNN reduces the")
print(f"      sequence length before the LSTM, making it faster")
print(f"      than a pure LSTM on long sequences.")
print(f"")

start_time = time.time()

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=cb_list,
    verbose=1
)

training_time = time.time() - start_time

print(f"\nTraining completed in {training_time:.1f} seconds ({training_time/60:.1f} minutes)")
print(f"Epochs trained: {len(history.history['loss'])}")
print(f"Best val_loss:  {min(history.history['val_loss']):.6f}")

# Save model
model_path = os.path.join(MODELS_DIR, 'cnn_lstm_model.keras')
model.save(model_path)
print(f"Model saved: {model_path}")

# Save training history
history_path = os.path.join(MODELS_DIR, 'cnn_lstm_history.pkl')
with open(history_path, 'wb') as f:
    pickle.dump(history.history, f)

# %% [markdown]
# # 5. Evaluation

# %%
def inverse_transform_target(y_scaled, scaler, n_features): # This function is used to convert the scaled predictions back to the original CDR units for evaluation.
    """Inverse transform scaled target to original CDR units."""
    dummy = np.zeros((len(y_scaled), n_features))
    dummy[:, 0] = y_scaled
    y_log = scaler.inverse_transform(dummy)[:, 0]
    y_original = np.expm1(y_log)
    return y_original

def compute_metrics(y_true, y_pred): # This function computes the evaluation metrics (MAE, RMSE, MAPE, R²) for the predictions against the true values.
    """Compute MAE, RMSE, MAPE, R²."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    r2 = r2_score(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}

# Generate predictions
y_pred_scaled = model.predict(X_test, verbose=0).flatten()

# Convert to original CDR units
y_test_original = inverse_transform_target(y_test, scaler, n_features)
y_pred_original = inverse_transform_target(y_pred_scaled, scaler, n_features)

# Compute metrics
metrics = compute_metrics(y_test_original, y_pred_original)
metrics_scaled = compute_metrics(y_test, y_pred_scaled)

print(f"\n{'='*60}")
print(f"CNN-LSTM — TEST SET RESULTS (Original CDR units)")
print(f"{'='*60}")
print(f"  MAE:   {metrics['MAE']:>10.2f} CDR")
print(f"  RMSE:  {metrics['RMSE']:>10.2f} CDR")
print(f"  MAPE:  {metrics['MAPE']:>10.2f} %")
print(f"  R²:    {metrics['R2']:>10.4f}")
print(f"\nMetrics in scaled space [0,1]:")
print(f"  MAE:   {metrics_scaled['MAE']:>10.6f}")
print(f"  RMSE:  {metrics_scaled['RMSE']:>10.6f}")
print(f"\nModel complexity:")
print(f"  Parameters:    {n_params:,}")
print(f"  Training time: {training_time:.1f} s ({training_time/60:.1f} min)")
# Compare with all previous models
print(f"\n{'='*60}")
print(f"COMPARISON WITH ALL MODELS")
print(f"{'='*60}")
print(f"{'Model':<20} {'MAE (CDR)':>10} {'RMSE (CDR)':>12} {'R²':>8} {'Params':>10} {'Time (s)':>10}")
print(f"{'-'*70}")

for name, filename in [('Naive Persistence', 'baseline_naive_results.pkl'),
                        ('MLP', 'mlp_results.pkl'),
                        ('LSTM', 'lstm_results.pkl'),
                        ('GRU', 'gru_results.pkl')]:
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            prev = pickle.load(f)
        m = prev['metrics_original']
        print(f"{name:<20} {m['MAE']:>10.2f} {m['RMSE']:>12.2f} {m['R2']:>8.4f} "
              f"{prev['n_parameters']:>10,} {prev['training_time']:>10.1f}")

print(f"{'CNN-LSTM':<20} {metrics['MAE']:>10.2f} {metrics['RMSE']:>12.2f} {metrics['R2']:>8.4f} "
      f"{n_params:>10,} {training_time:>10.1f}")

# %% [markdown]
# # 6. Visualizations

# %% [markdown]
# ## 6.1 Training History

# %%
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2, fig_height * 1.2))

axes[0].plot(history.history['loss'], label='Train', linewidth=1.2)
axes[0].plot(history.history['val_loss'], label='Validation', linewidth=1.2)
axes[0].set_title('CNN-LSTM — Training Loss (MSE)')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss (MSE)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['mae'], label='Train', linewidth=1.2)
axes[1].plot(history.history['val_mae'], label='Validation', linewidth=1.2)
axes[1].set_title('CNN-LSTM — Training MAE')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('MAE (scaled)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_22_cnn_lstm_training.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_22_cnn_lstm_training.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 6.2 Predictions vs Actual

# %%
fig, axes = plt.subplots(2, 1, figsize=(fig_width * 2, fig_height * 2.5),
                          gridspec_kw={'height_ratios': [3, 1]})

n_plot = min(500, len(y_test_original))
x_axis = np.arange(n_plot)

axes[0].plot(x_axis, y_test_original[:n_plot],
             linewidth=0.8, color='steelblue', alpha=0.9, label='Actual')
axes[0].plot(x_axis, y_pred_original[:n_plot],
             linewidth=0.8, color='coral', alpha=0.7, label='CNN-LSTM Prediction')
axes[0].set_title(f'CNN-LSTM Predictions — Cell {TARGET_CELL} (Test Set)')
axes[0].set_ylabel('Internet Activity (CDR)')
axes[0].legend(loc='upper right')
axes[0].grid(True, alpha=0.3)

residuals = y_test_original[:n_plot] - y_pred_original[:n_plot]
axes[1].bar(x_axis, residuals, color='gray', alpha=0.5, width=1.0)
axes[1].axhline(y=0, color='black', linewidth=0.5)
axes[1].set_title('Prediction Residuals')
axes[1].set_xlabel('Test Sample Index')
axes[1].set_ylabel('Error (CDR)')
axes[1].grid(True, alpha=0.3)

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_23_cnn_lstm_predictions.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_23_cnn_lstm_predictions.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# # 7. Save Results

# %%
results = {
    'model_name': 'CNN-LSTM',
    'target_cell': TARGET_CELL,
    'metrics_original': metrics,
    'metrics_scaled': metrics_scaled,
    'y_test_original': y_test_original,
    'y_pred_original': y_pred_original,
    'y_test_scaled': y_test,
    'y_pred_scaled': y_pred_scaled,
    'training_time': training_time,
    'n_parameters': n_params,
    'epochs_trained': len(history.history['loss']),
    'best_val_loss': min(history.history['val_loss']),
    'hyperparameters': {
        'epochs_max': EPOCHS,
        'batch_size': BATCH_SIZE,
        'learning_rate': LEARNING_RATE,
        'patience': PATIENCE,
        'architecture': 'Conv1D(64,k3) → Pool(2) → Conv1D(128,k3) → Pool(2) → LSTM(64) → Drop(0.3) → Dense(32) → Dense(1)',
    }
}

results_path = os.path.join(MODELS_DIR, 'cnn_lstm_results.pkl')
with open(results_path, 'wb') as f:
    pickle.dump(results, f)

print(f"\nResults saved: {results_path}")

print(f"\n{'='*60}")
print(f"CNN-LSTM MODEL COMPLETE")
print(f"{'='*60}")

