
# =============================================================================
# Phase 3a: Baseline Model — Naive Persistence
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    October 2026
#
# Description:
#   Implements the Naive Persistence baseline: y_pred(t+1) = y(t).
#   This is the simplest possible forecasting method and serves as
#   the minimum performance reference for all subsequent models.
#   No training required.
#
# Input:
#   - data/processed/cell_5161_test.npz
#   - data/processed/cell_5161_scalers.pkl
#
# Output:
#   - models/baseline_naive_results.pkl
#   - results/figures/fig_15_naive_baseline.png
# =============================================================================

# %% [markdown]
# # 1. Environment Setup

# %%
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from math import sqrt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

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
print(f"BASELINE MODEL: NAIVE PERSISTENCE")
print(f"{'='*60}")

# %% [markdown]
# # 2. Load Data and Configuration

# %%
# Load scaler and config. The scaler is used to inverse transform the predictions back to original CDR units for evaluation.
with open(os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_scalers.pkl'), 'rb') as f:
    config = pickle.load(f)

scaler = config['scaler']
feature_cols = config['feature_cols']

# Load test data
test_data = np.load(os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_test.npz'))
X_test = test_data['X']
y_test = test_data['y']

# Also load train and val for complete evaluation
train_data = np.load(os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_train.npz'))
val_data = np.load(os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_val.npz'))
y_train = train_data['y']
y_val = val_data['y']

print(f"Test samples:  {len(y_test):,}")
print(f"Target cell:   {TARGET_CELL}")

# %% [markdown]
# # 3. Inverse Transform Function
#
# Converts scaled predictions back to original CDR units for
# interpretable metric computation.

# %%
def inverse_transform_target(y_scaled, scaler, n_features):
    """
    Inverse transform the target variable from scaled space back to
    original CDR units. This is because the model was trained on normalized data, 
    and we need to evaluate the predictions in the original scale for meaningful metrics.

    Steps:
    1. Create a dummy array with the correct number of features
    2. Place the scaled target in column 0 (internet_log position)
    3. Apply inverse MinMaxScaler
    4. Apply inverse log transform: exp(x) - 1

    Parameters
    ----------
    y_scaled : np.ndarray
        Scaled target values (1D array).
    scaler : MinMaxScaler
        Fitted scaler from preprocessing.
    n_features : int
        Number of features used during scaling.

    Returns
    -------
    y_original : np.ndarray
        Target values in original CDR units.
    """
    dummy = np.zeros((len(y_scaled), n_features))
    dummy[:, 0] = y_scaled
    y_log = scaler.inverse_transform(dummy)[:, 0]
    y_original = np.expm1(y_log)  # inverse of log(1+x)
    return y_original

n_features = len(feature_cols)

# %% [markdown]
# # 4. Naive Persistence Prediction
#
# The naive persistence model predicts y(t+1) = y(t).
# In the sliding window framework, the last value of the input
# window (X[i, -1, 0]) is the most recent internet traffic value,
# which becomes the prediction.

# %%
# Prediction: last known value in each input window (column 0 = internet)
y_pred_scaled = X_test[:, -1, 0] # The last value in the input window is used as the prediction for the next time step.

# Convert to original CDR units
y_test_original = inverse_transform_target(y_test, scaler, n_features)
y_pred_original = inverse_transform_target(y_pred_scaled, scaler, n_features)

print(f"\nPrediction method: y_pred(t+1) = y(t)")
print(f"Predictions generated: {len(y_pred_original):,}")

# %% [markdown]
# # 5. Evaluation Metrics

# %%
def compute_metrics(y_true, y_pred, prefix=""):
    """Compute standard regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # MAPE: avoid division by zero
    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    r2 = r2_score(y_true, y_pred)

    metrics = {
        f'{prefix}MAE': mae,
        f'{prefix}RMSE': rmse,
        f'{prefix}MAPE': mape,
        f'{prefix}R2': r2,
    }
    return metrics

# Metrics in original CDR units
metrics = compute_metrics(y_test_original, y_pred_original)

print(f"\n{'='*60}")
print(f"NAIVE PERSISTENCE — TEST SET RESULTS")
print(f"{'='*60}")
print(f"  MAE:   {metrics['MAE']:>10.2f} CDR")
print(f"  RMSE:  {metrics['RMSE']:>10.2f} CDR")
print(f"  MAPE:  {metrics['MAPE']:>10.2f} %")
print(f"  R²:    {metrics['R2']:>10.4f}")

# Also compute metrics in scaled space (for comparison with DL models
# that operate in normalized space during training)
metrics_scaled = compute_metrics(y_test, y_pred_scaled, prefix="scaled_")

print(f"\nMetrics in scaled space [0,1]:")
print(f"  MAE:   {metrics_scaled['scaled_MAE']:>10.6f}")
print(f"  RMSE:  {metrics_scaled['scaled_RMSE']:>10.6f}")

# %% [markdown]
# # 6. Visualization

# %%
# Here we visualize the predictions against the actual values for a subset of the test set.
fig, axes = plt.subplots(2, 1, figsize=(fig_width * 2, fig_height * 2.5),
                          gridspec_kw={'height_ratios': [3, 1]})

# 6.1 Predicted vs Actual (first 500 samples, for clarity)
n_plot = min(500, len(y_test_original))
x_axis = np.arange(n_plot)

axes[0].plot(x_axis, y_test_original[:n_plot],
             linewidth=0.8, color='steelblue', alpha=0.9, label='Actual')
axes[0].plot(x_axis, y_pred_original[:n_plot],
             linewidth=0.8, color='coral', alpha=0.7, linestyle='--', label='Naive Persistence')
axes[0].set_title(f'Naive Persistence Baseline — Cell {TARGET_CELL} (Test Set)')
axes[0].set_ylabel('Internet Activity (CDR)')
axes[0].legend(loc='upper right')
axes[0].grid(True, alpha=0.3)

# 6.2 Residuals. The residuals are the differences between the actual and predicted values, which help to assess the model's performance.
residuals = y_test_original[:n_plot] - y_pred_original[:n_plot]
axes[1].bar(x_axis, residuals, color='gray', alpha=0.5, width=1.0)
axes[1].axhline(y=0, color='black', linewidth=0.5)
axes[1].set_title('Prediction Residuals')
axes[1].set_xlabel('Test Sample Index')
axes[1].set_ylabel('Error (CDR)')
axes[1].grid(True, alpha=0.3)

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_15_naive_baseline.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_15_naive_baseline.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# # 7. Save Results

# %%
results = {
    'model_name': 'Naive Persistence',
    'target_cell': TARGET_CELL,
    'metrics_original': metrics,
    'metrics_scaled': metrics_scaled,
    'y_test_original': y_test_original,
    'y_pred_original': y_pred_original,
    'y_test_scaled': y_test,
    'y_pred_scaled': y_pred_scaled,
    'training_time': 0.0,
    'n_parameters': 0,
}

results_path = os.path.join(MODELS_DIR, 'baseline_naive_results.pkl')
with open(results_path, 'wb') as f:
    pickle.dump(results, f)

print(f"\nResults saved: {results_path}")

print(f"\n{'='*60}")
print(f"BASELINE COMPLETE")
print(f"{'='*60}")
print(f"This baseline will be used as the minimum performance")
print(f"reference for all Deep Learning models.")

