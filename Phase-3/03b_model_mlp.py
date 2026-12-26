
# =============================================================================
# Phase 3b: Multi-Layer Perceptron (MLP) — Baseline Deep Learning Model
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    October 2026
#
# Description:
#   Trains an MLP model on cell 5161 for single-step prediction (h=1).
#   The MLP serves as the simplest Deep Learning baseline — it has no
#   recurrence or convolution, treating the input window as a flat vector.
#   This establishes whether temporal structure (captured by LSTM/GRU)
#   provides additional value over a purely feedforward approach.
#
#
# Inputs:
#   - data/processed/cell_5161_train.npz
#   - data/processed/cell_5161_val.npz
#   - data/processed/cell_5161_test.npz
#   - data/processed/cell_5161_scalers.pkl
#
# Output:
#   - models/mlp_model.keras              (final trained model)
#   - models/mlp_model_best.keras         (best checkpoint)
#   - models/mlp_history.pkl              (training history)
#   - models/mlp_results.pkl              (evaluation metrics + predictions)
# =============================================================================

# %%
import os
import pickle
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# ── Configuration ──
PROJECT_ROOT = r'C:\Users\amrubior\Desktop\TFM\tfm-milan'
PROCESSED_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

TARGET_CELL = 5161 # Cell ID for Milan's Porta Romana area (high traffic)
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

print(f"{'='*60}")
print(f"MODEL: MULTI-LAYER PERCEPTRON (MLP)")
print(f"{'='*60}")
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

# ── 1. Load the Data ──
print(f"\n{'─'*60}")
print(f"1. LOADING DATA")
print(f"{'─'*60}")

train = np.load(os.path.join(PROCESSED_DIR, f'cell_{TARGET_CELL}_train.npz')) # Load training data. This is used to fit the model.
val = np.load(os.path.join(PROCESSED_DIR, f'cell_{TARGET_CELL}_val.npz')) # Load validation data. This is used for early stopping and hyperparameter tuning.
test = np.load(os.path.join(PROCESSED_DIR, f'cell_{TARGET_CELL}_test.npz')) # Load test data. This is used for final evaluation of the model's performance.

X_train, y_train = train['X'], train['y']
X_val, y_val = val['X'], val['y']
X_test, y_test = test['X'], test['y']

print(f"X_train: {X_train.shape}  y_train: {y_train.shape}")
print(f"X_val:   {X_val.shape}  y_val:   {y_val.shape}")
print(f"X_test:  {X_test.shape}  y_test:  {y_test.shape}")

LOOKBACK = X_train.shape[1]
N_FEATURES = X_train.shape[2]
print(f"\nLookback: {LOOKBACK} steps ({LOOKBACK * 10 / 60:.0f} hours)")
print(f"Features: {N_FEATURES}")

# ── 2. Load Scaler for Inverse Transform ──
# The scaler is used to inverse transform the predictions back to the original CDR units for evaluation. The scaler was fitted on the training data and saved during preprocessing.
with open(os.path.join(PROCESSED_DIR, f'cell_{TARGET_CELL}_scalers.pkl'), 'rb') as f:
    config = pickle.load(f)
scaler = config['scaler']

def inverse_transform(y_scaled):
    """Convert scaled predictions back to original CDR values."""
    dummy = np.zeros((len(y_scaled), N_FEATURES))
    dummy[:, 0] = y_scaled.flatten()
    y_log = scaler.inverse_transform(dummy)[:, 0]
    y_original = np.expm1(y_log)
    return y_original

# ── 3. Build MLP Model ──
print(f"\n{'─'*60}")
print(f"2. MODEL ARCHITECTURE")
print(f"{'─'*60}")

def build_mlp(lookback, n_features):
    """
    Multi-Layer Perceptron for time series forecasting.

    Architecture:
      - Flatten: converts (144, 7) → (1008,) flat vector
      - Dense layers with decreasing width: 256 → 128 → 64
      - Dropout for regularization
      - No recurrence — treats input as independent features

    This is intentionally simple to serve as a DL baseline.
    If LSTM/GRU outperform MLP, it confirms that temporal
    structure matters for traffic prediction.
    """
    model = keras.Sequential([
        layers.Input(shape=(lookback, n_features)),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dense(1)
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss='mse', metrics=['mae'])
    return model

model = build_mlp(LOOKBACK, N_FEATURES)
model.summary()

total_params = model.count_params()
print(f"\nTotal parameters: {total_params:,}")

# ── 4. Training ──
print(f"\n{'─'*60}")
print(f"3. TRAINING")
print(f"{'─'*60}")

EPOCHS = 200 # Set a high number of epochs; early stopping will stop training when validation loss stops improving.
BATCH_SIZE = 64 # Batch size for training. A moderate size balances convergence speed and stability.

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=15, restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        os.path.join(MODELS_DIR, 'mlp_model_best.keras'),
        monitor='val_loss', save_best_only=True, verbose=0
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6, verbose=1
    )
]

start_time = time.time()

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

train_time = time.time() - start_time
stopped_epoch = len(history.history['loss'])

print(f"\nTraining completed:")
print(f"  Epochs:     {stopped_epoch} / {EPOCHS}")
print(f"  Time:       {train_time:.1f}s ({train_time/60:.1f} min)")
print(f"  Best val_loss: {min(history.history['val_loss']):.6f}")

# ── 5. Evaluation ──
print(f"\n{'─'*60}")
print(f"4. EVALUATION ON TEST SET")
print(f"{'─'*60}")

# Predictions in scaled space
y_pred_scaled = model.predict(X_test, verbose=0).flatten()

# Inverse transform to original CDR scale
y_test_original = inverse_transform(y_test)
y_pred_original = inverse_transform(y_pred_scaled)

# Compute metrics in original scale
mae = mean_absolute_error(y_test_original, y_pred_original)
rmse = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
r2 = r2_score(y_test_original, y_pred_original)

# MAPE (avoiding division by zero)
mask = y_test_original > 0
mape = np.mean(np.abs((y_test_original[mask] - y_pred_original[mask])
                       / y_test_original[mask])) * 100

print(f"Test set metrics (original CDR scale):")
print(f"  MAE:   {mae:.2f} CDR")
print(f"  RMSE:  {rmse:.2f} CDR")
print(f"  MAPE:  {mape:.2f}%")
print(f"  R²:    {r2:.4f}")

# Also evaluate on validation set for comparison
y_val_pred_scaled = model.predict(X_val, verbose=0).flatten()
y_val_original = inverse_transform(y_val)
y_val_pred_original = inverse_transform(y_val_pred_scaled)

mae_val = mean_absolute_error(y_val_original, y_val_pred_original)
rmse_val = np.sqrt(mean_squared_error(y_val_original, y_val_pred_original))
r2_val = r2_score(y_val_original, y_val_pred_original)
mask_val = y_val_original > 0
mape_val = np.mean(np.abs((y_val_original[mask_val] - y_val_pred_original[mask_val])
                           / y_val_original[mask_val])) * 100

print(f"\nValidation set metrics (original CDR scale):")
print(f"  MAE:   {mae_val:.2f} CDR")
print(f"  RMSE:  {rmse_val:.2f} CDR")
print(f"  MAPE:  {mape_val:.2f}%")
print(f"  R²:    {r2_val:.4f}")

# ── 6. Save Results ──
print(f"\n{'─'*60}")
print(f"5. SAVING RESULTS")
print(f"{'─'*60}")

# Save model
model_path = os.path.join(MODELS_DIR, 'mlp_model.keras')
model.save(model_path)
print(f"Model saved: {model_path}")
print(f"  Size: {os.path.getsize(model_path) / 1e3:.0f} KB")

# Save training history
history_path = os.path.join(MODELS_DIR, 'mlp_history.pkl')
with open(history_path, 'wb') as f:
    pickle.dump(history.history, f)
print(f"History saved: {history_path}")

# Save results (metrics + predictions for later comparison)
results = {
    'model_name': 'MLP',
    'cell_id': TARGET_CELL,
    'horizon': 1,
    'metrics': {
        'test': {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2},
        'val': {'MAE': mae_val, 'RMSE': rmse_val, 'MAPE': mape_val, 'R2': r2_val},
    },
    'predictions': {
        'y_test_original': y_test_original,
        'y_pred_original': y_pred_original,
        'y_val_original': y_val_original,
        'y_val_pred_original': y_val_pred_original,
    },
    'training': {
        'epochs': stopped_epoch,
        'time_seconds': train_time,
        'total_params': total_params,
        'best_val_loss': min(history.history['val_loss']),
    },
}

results_path = os.path.join(MODELS_DIR, 'mlp_results.pkl')
with open(results_path, 'wb') as f:
    pickle.dump(results, f)
print(f"Results saved: {results_path}")

# ── 7. Summary ── 
# For clarity, we print a concise summary of the training and evaluation results.
print(f"\n{'='*60}")
print(f"MLP TRAINING COMPLETE — SUMMARY")
print(f"{'='*60}")
print(f"  Architecture:  Flatten → 256 → 128 → 64 → 1")
print(f"  Parameters:    {total_params:,}")
print(f"  Epochs:        {stopped_epoch} (early stopping)")
print(f"  Training time: {train_time:.1f}s")
print(f"")
print(f"  Test Metrics:")
print(f"    MAE:   {mae:.2f} CDR")
print(f"    RMSE:  {rmse:.2f} CDR")
print(f"    MAPE:  {mape:.2f}%")
print(f"    R²:    {r2:.4f}")
print(f"")
print(f"  Files saved:")
print(f"    {model_path}")
print(f"    {results_path}")
print(f"    {history_path}")
print(f"{'='*60}")

