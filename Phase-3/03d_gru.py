
# =============================================================================
# Phase 3c: GRU (Gated Recurrent Unit) Model
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    November 2026
#
# Description:
#   Implements a GRU model for single-step traffic prediction.
#   The GRU is a simplified variant of the LSTM that merges the cell
#   state and hidden state into a single state vector, using two gates
#   (reset and update) instead of three (input, forget, output).
#   This typically results in fewer parameters and faster training
#   while achieving comparable or sometimes superior performance.
#
# Architecture:
#   Input (144, 7) → GRU(128, return_sequences=True) → Dropout(0.3)
#   → GRU(64) → Dropout(0.2) → Dense(32, ReLU) → Dense(1)
#
# Input:
#   - data/processed/cell_5161_train.npz
#   - data/processed/cell_5161_val.npz
#   - data/processed/cell_5161_test.npz
#   - data/processed/cell_5161_scalers.pkl
#
# Output:
#   - models/gru_model.keras
#   - models/gru_results.pkl
#   - models/gru_history.pkl
#   - results/figures/Phase-3/fig_20_gru_training.png
#   - results/figures/Phase-3/fig_21_gru_predictions.png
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
print(f"MODEL: GATED RECURRENT UNIT (GRU)")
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
# The GRU simplifies the LSTM by combining the forget and input gates
# into a single "update gate" and merging the cell state with the
# hidden state. This results in:
#   - Fewer parameters per unit (3 gate matrices vs 4 in LSTM)
#   - Faster training per epoch
#   - Often comparable performance to LSTM on many tasks
#
# The architecture mirrors the LSTM model for fair comparison:
# same number of layers, same unit counts, same dropout rates.

# %%
# Hyperparameters (identical to LSTM for fair comparison)
EPOCHS = 200
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
PATIENCE = 20

def build_gru(input_shape):
    """
    Build a stacked GRU model for time series forecasting.

    Architecture:
        GRU(128, return_sequences) → Dropout(0.3)
        → GRU(64) → Dropout(0.2)
        → Dense(32, ReLU) → Dense(1)

    Parameters
    ----------
    input_shape : tuple
        Shape of input samples (lookback, n_features).

    Returns
    -------
    model : keras.Model
        Compiled GRU model.
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # First GRU layer: returns full sequence for stacking
        layers.GRU(128, return_sequences=True),
        layers.Dropout(0.3),

        # Second GRU layer: returns only final hidden state
        layers.GRU(64, return_sequences=False),
        layers.Dropout(0.2),

        # Dense head for regression
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ], name='GRU')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae']
    )
    return model

model = build_gru(input_shape=(LOOKBACK, n_features))
model.summary()

n_params = model.count_params()
print(f"\nTotal parameters: {n_params:,}")

# Compare with LSTM parameter count
lstm_params = 121153  # From previous run
print(f"LSTM parameters: {lstm_params:,}")
print(f"GRU reduction:   {(1 - n_params/lstm_params)*100:.1f}% fewer parameters")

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
        filepath=os.path.join(MODELS_DIR, 'gru_model_best.keras'),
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
print(f"\nNote: GRU should train faster than LSTM due to simpler")
print(f"      gate structure (2 gates vs 3 in LSTM).")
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
model_path = os.path.join(MODELS_DIR, 'gru_model.keras')
model.save(model_path)
print(f"Model saved: {model_path}")

# Save training history
history_path = os.path.join(MODELS_DIR, 'gru_history.pkl')
with open(history_path, 'wb') as f:
    pickle.dump(history.history, f)

# %% [markdown]
# # 5. Evaluation

# %%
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
print(f"GRU — TEST SET RESULTS (Original CDR units)")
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

# Load previous results
for name, filename in [('Naive Persistence', 'baseline_naive_results.pkl'),
                        ('MLP', 'mlp_results.pkl'),
                        ('LSTM', 'lstm_results.pkl')]:
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            prev = pickle.load(f)
        m = prev['metrics_original']
        print(f"{name:<20} {m['MAE']:>10.2f} {m['RMSE']:>12.2f} {m['R2']:>8.4f} "
              f"{prev['n_parameters']:>10,} {prev['training_time']:>10.1f}")

# Current model
print(f"{'GRU':<20} {metrics['MAE']:>10.2f} {metrics['RMSE']:>12.2f} {metrics['R2']:>8.4f} "
      f"{n_params:>10,} {training_time:>10.1f}")

# %% [markdown]
# # 6. Visualizations

# %% [markdown]
# ## 6.1 Training History

# %%
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2, fig_height * 1.2))

axes[0].plot(history.history['loss'], label='Train', linewidth=1.2)
axes[0].plot(history.history['val_loss'], label='Validation', linewidth=1.2)
axes[0].set_title('GRU — Training Loss (MSE)')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss (MSE)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['mae'], label='Train', linewidth=1.2)
axes[1].plot(history.history['val_mae'], label='Validation', linewidth=1.2)
axes[1].set_title('GRU — Training MAE')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('MAE (scaled)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_20_gru_training.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_20_gru_training.pdf'), dpi=300, bbox_inches='tight')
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
             linewidth=0.8, color='coral', alpha=0.7, label='GRU Prediction')
axes[0].set_title(f'GRU Predictions — Cell {TARGET_CELL} (Test Set)')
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
plt.savefig(os.path.join(FIGURES_DIR, 'fig_21_gru_predictions.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_21_gru_predictions.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# # 7. Save Results

# %%
results = {
    'model_name': 'GRU',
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
        'architecture': 'GRU(128,seq) → Drop(0.3) → GRU(64) → Drop(0.2) → Dense(32) → Dense(1)',
    }
}

results_path = os.path.join(MODELS_DIR, 'gru_results.pkl')
with open(results_path, 'wb') as f:
    pickle.dump(results, f)

print(f"\nResults saved: {results_path}")

print(f"\n{'='*60}")
print(f"GRU MODEL COMPLETE")
print(f"{'='*60}")

