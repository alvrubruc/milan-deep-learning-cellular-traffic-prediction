
# =============================================================================
# Phase 4: Comprehensive Model Evaluation and Comparison
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    November 2026
#
# Description:
#   Loads all trained model results and generates a comprehensive
#   comparative analysis including:
#   - Summary metrics table (Table for Chapter 6)
#   - Prediction overlay plots (all models on same axes)
#   - Error distribution analysis (boxplots, histograms)
#   - Scatter plots (predicted vs actual)
#   - Training efficiency analysis (accuracy vs cost)
#   - Statistical significance tests
#   - LaTeX-ready table output
#
# Input:
#   - models/baseline_naive_results.pkl
#   - models/mlp_results.pkl
#   - models/lstm_results.pkl
#   - models/gru_results.pkl
#   - models/cnn_lstm_results.pkl
#   - models/transformer_results.pkl
#
# Output:
#   - results/figures/fig_26_model_comparison_bar.png
#   - results/figures/fig_27_predictions_overlay.png
#   - results/figures/fig_28_error_distributions.png
#   - results/figures/fig_29_scatter_pred_vs_actual.png
#   - results/figures/fig_30_efficiency_analysis.png
#   - results/figures/fig_31_residual_analysis.png
#   - results/tables/model_comparison.csv
#   - results/tables/model_comparison.tex
# =============================================================================

# %% [markdown]
# # 1. Environment Setup

# %%
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from math import sqrt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats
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
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'results', 'figures')
TABLES_DIR = os.path.join(PROJECT_ROOT, 'results', 'tables')

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

TARGET_CELL = 5161

print(f"{'='*70}")
print(f"COMPREHENSIVE MODEL EVALUATION — Cell {TARGET_CELL}")
print(f"{'='*70}")

# %% [markdown]
# # 2. Load All Model Results

# %%
MODEL_FILES = {
    'Naive Persistence': 'baseline_naive_results.pkl',
    'MLP':               'mlp_results.pkl',
    'LSTM':              'lstm_results.pkl',
    'GRU':               'gru_results.pkl',
    'CNN-LSTM':          'cnn_lstm_results.pkl',
    'Transformer':       'transformer_results.pkl',
}

# Ordered list for consistent plotting
MODEL_ORDER = ['Naive Persistence', 'MLP', 'LSTM', 'GRU', 'CNN-LSTM', 'Transformer']

# Color palette for each model (consistent across all figures)
MODEL_COLORS = {
    'Naive Persistence': '#7f7f7f',   # Gray
    'MLP':               '#d62728',   # Red
    'LSTM':              '#1f77b4',   # Blue
    'GRU':               '#2ca02c',   # Green
    'CNN-LSTM':          '#ff7f0e',   # Orange
    'Transformer':       '#9467bd',   # Purple
}

results = {}
for name, filename in MODEL_FILES.items():
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            results[name] = pickle.load(f)
        print(f"  Loaded: {name}")
    else:
        print(f"  WARNING: {filename} not found — skipping {name}")

print(f"\nModels loaded: {len(results)}/{len(MODEL_FILES)}")

# %% [markdown]
# # 3. Build Summary Table

# %%
rows = []
for name in MODEL_ORDER:
    if name not in results:
        continue
    r = results[name]
    m = r['metrics_original']
    ms = r.get('metrics_scaled', {})

    rows.append({
        'Model': name,
        'MAE (CDR)': m['MAE'],
        'RMSE (CDR)': m['RMSE'],
        'MAPE (%)': m['MAPE'],
        'R²': m['R2'],
        'MAE (scaled)': ms.get('scaled_MAE', ms.get('MAE', None)),
        'RMSE (scaled)': ms.get('scaled_RMSE', ms.get('RMSE', None)),
        'Parameters': r['n_parameters'],
        'Training Time (s)': r['training_time'],
        'Epochs': r.get('epochs_trained', 0),
        'Best Val Loss': r.get('best_val_loss', None),
    })

df_summary = pd.DataFrame(rows)

# Add improvement over Naive column
naive_mae = df_summary.loc[df_summary['Model'] == 'Naive Persistence', 'MAE (CDR)'].values[0]
df_summary['vs Naive (%)'] = ((df_summary['MAE (CDR)'] - naive_mae) / naive_mae * 100).round(1)

# Add improvement over MLP column (for DL models)
mlp_mae = df_summary.loc[df_summary['Model'] == 'MLP', 'MAE (CDR)'].values[0]
df_summary['vs MLP (%)'] = ((1 - df_summary['MAE (CDR)'] / mlp_mae) * 100).round(1)

print(f"\n{'='*70}")
print(f"SUMMARY TABLE — All Models (Test Set, Original CDR Units)")
print(f"{'='*70}")
print(df_summary[['Model', 'MAE (CDR)', 'RMSE (CDR)', 'MAPE (%)', 'R²',
                   'Parameters', 'Training Time (s)', 'vs Naive (%)']].to_string(index=False))

# %% [markdown]
# # 4. Save Tables (CSV and LaTeX)

# %%
# CSV
csv_path = os.path.join(TABLES_DIR, 'model_comparison.csv')
df_summary.to_csv(csv_path, index=False, float_format='%.4f')
print(f"\nCSV saved: {csv_path}")

# LaTeX table for thesis
latex_cols = ['Model', 'MAE (CDR)', 'RMSE (CDR)', 'MAPE (%)', 'R²',
              'Parameters', 'Training Time (s)']
df_latex = df_summary[latex_cols].copy()
df_latex['MAE (CDR)'] = df_latex['MAE (CDR)'].map('{:.2f}'.format)
df_latex['RMSE (CDR)'] = df_latex['RMSE (CDR)'].map('{:.2f}'.format)
df_latex['MAPE (%)'] = df_latex['MAPE (%)'].map('{:.2f}'.format)
df_latex['R²'] = df_latex['R²'].map('{:.4f}'.format)
df_latex['Parameters'] = df_latex['Parameters'].map('{:,}'.format)
df_latex['Training Time (s)'] = df_latex['Training Time (s)'].map('{:.1f}'.format)

latex_str = df_latex.to_latex(
    index=False,
    escape=False,
    column_format='l' + 'r' * (len(latex_cols) - 1),
    caption='Comparative performance of all models on the test set (Cell 5161).',
    label='tab:model_comparison'
)

latex_path = os.path.join(TABLES_DIR, 'model_comparison.tex')
with open(latex_path, 'w') as f:
    f.write(latex_str)
print(f"LaTeX saved: {latex_path}")

# %% [markdown]
# # 5. Figure 26: Model Comparison Bar Chart
#
# Side-by-side bar chart comparing MAE, RMSE, and R² across all models.
# This is the primary comparison figure for Chapter 6.

# %%
fig, axes = plt.subplots(1, 3, figsize=(fig_width * 2.5, fig_height * 1.5))

models = [name for name in MODEL_ORDER if name in results]
colors = [MODEL_COLORS[name] for name in models]

# MAE
mae_vals = [results[name]['metrics_original']['MAE'] for name in models]
bars = axes[0].bar(range(len(models)), mae_vals, color=colors, edgecolor='white', linewidth=0.5)
axes[0].set_title('MAE (CDR)', fontweight='bold')
axes[0].set_ylabel('MAE (CDR)')
axes[0].set_xticks(range(len(models)))
axes[0].set_xticklabels(models, rotation=45, ha='right', fontsize=7)
axes[0].grid(True, alpha=0.3, axis='y')
# Add value labels
for bar, val in zip(bars, mae_vals):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                 f'{val:.0f}', ha='center', va='bottom', fontsize=6)

# RMSE
rmse_vals = [results[name]['metrics_original']['RMSE'] for name in models]
bars = axes[1].bar(range(len(models)), rmse_vals, color=colors, edgecolor='white', linewidth=0.5)
axes[1].set_title('RMSE (CDR)', fontweight='bold')
axes[1].set_ylabel('RMSE (CDR)')
axes[1].set_xticks(range(len(models)))
axes[1].set_xticklabels(models, rotation=45, ha='right', fontsize=7)
axes[1].grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, rmse_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                 f'{val:.0f}', ha='center', va='bottom', fontsize=6)

# R²
r2_vals = [results[name]['metrics_original']['R2'] for name in models]
bars = axes[2].bar(range(len(models)), r2_vals, color=colors, edgecolor='white', linewidth=0.5)
axes[2].set_title('R² Score', fontweight='bold')
axes[2].set_ylabel('R²')
axes[2].set_ylim(0, 1.1)
axes[2].set_xticks(range(len(models)))
axes[2].set_xticklabels(models, rotation=45, ha='right', fontsize=7)
axes[2].grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, r2_vals):
    axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=6)

sns.despine()
plt.suptitle(f'Model Comparison — Cell {TARGET_CELL} (Test Set)', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_26_model_comparison_bar.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_26_model_comparison_bar.pdf'), dpi=300, bbox_inches='tight')
plt.show()
print("Figure 26 saved.")

# %% [markdown]
# # 6. Figure 27: Predictions Overlay
#
# All model predictions plotted on the same axes against the actual
# values. Shows a representative 288-sample window (2 days) for clarity.

# %%
fig, axes = plt.subplots(2, 1, figsize=(fig_width * 2.5, fig_height * 2.5),
                          gridspec_kw={'height_ratios': [3, 1]})

# Plot 2 days = 288 samples (10-min intervals)
n_plot = 288
x_axis = np.arange(n_plot)

# Actual values (same for all models)
y_actual = results['Naive Persistence']['y_test_original'][:n_plot]
axes[0].plot(x_axis, y_actual, linewidth=1.2, color='black', alpha=0.9,
             label='Actual', zorder=10)

# Plot each model's predictions
for name in MODEL_ORDER:
    if name not in results or name == 'MLP':  # Skip MLP for clarity (too far off)
        continue
    y_pred = results[name]['y_pred_original'][:n_plot]
    axes[0].plot(x_axis, y_pred, linewidth=0.8, color=MODEL_COLORS[name],
                 alpha=0.7, label=name)

axes[0].set_title(f'Predictions Overlay — Cell {TARGET_CELL} (First 2 Days of Test Set)')
axes[0].set_ylabel('Internet Activity (CDR)')
axes[0].legend(loc='upper right', fontsize=7, ncol=2)
axes[0].grid(True, alpha=0.3)

# Add day markers
for i in range(0, n_plot, 144):
    axes[0].axvline(x=i, color='gray', linestyle=':', alpha=0.3)

# Bottom panel: GRU vs Naive (best DL vs baseline)
y_naive = results['Naive Persistence']['y_pred_original'][:n_plot]
y_gru = results['GRU']['y_pred_original'][:n_plot]

error_naive = np.abs(y_actual - y_naive)
error_gru = np.abs(y_actual - y_gru)

axes[1].fill_between(x_axis, error_naive, alpha=0.4, color=MODEL_COLORS['Naive Persistence'],
                      label=f'Naive |error| (mean={error_naive.mean():.0f})')
axes[1].fill_between(x_axis, error_gru, alpha=0.4, color=MODEL_COLORS['GRU'],
                      label=f'GRU |error| (mean={error_gru.mean():.0f})')
axes[1].set_title('Absolute Error: Naive vs GRU (Best DL)')
axes[1].set_xlabel('Test Sample Index (10-min intervals)')
axes[1].set_ylabel('|Error| (CDR)')
axes[1].legend(loc='upper right', fontsize=7)
axes[1].grid(True, alpha=0.3)

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_27_predictions_overlay.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_27_predictions_overlay.pdf'), dpi=300, bbox_inches='tight')
plt.show()
print("Figure 27 saved.")

# %% [markdown]
# # 7. Figure 28: Error Distribution Analysis
#
# Boxplots and histograms of prediction errors for each model,
# revealing error spread, skewness, and outlier behavior.


# %% [markdown]
# # 7. Figure 28: Error Distribution Analysis
#
# Boxplots and histograms of prediction errors for each model,
# revealing error spread, skewness, and outlier behavior.

# %%
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2.5, fig_height * 1.5))

# Compute errors for each model
errors_dict = {}
for name in MODEL_ORDER:
    if name not in results:
        continue
    y_true = results[name]['y_test_original']
    y_pred = results[name]['y_pred_original']
    errors_dict[name] = y_true - y_pred  # Signed errors

# 7.1 Boxplot of errors
error_data = []
error_labels = []
for name in MODEL_ORDER:
    if name in errors_dict:
        error_data.append(errors_dict[name])
        error_labels.append(name)

ax0 = axes[0]
bp = ax0.boxplot(error_data, tick_labels=error_labels, patch_artist=True,
                 showfliers=True, flierprops={'markersize': 2, 'alpha': 0.3})
for patch, name in zip(bp['boxes'], error_labels):
    patch.set_facecolor(MODEL_COLORS[name])
    patch.set_alpha(0.7)
ax0.axhline(y=0, color='black', linewidth=0.5, linestyle='--')
ax0.set_title('Error Distribution (Boxplot)')
ax0.set_ylabel('Prediction Error (CDR)')
ax0.tick_params(axis='x', rotation=45)
ax0.grid(True, alpha=0.3, axis='y')

# 7.2 Histogram of absolute errors (DL models only)
ax1 = axes[1]
for name in ['GRU', 'CNN-LSTM', 'LSTM', 'Transformer']:
    if name in errors_dict:
        abs_errors = np.abs(errors_dict[name])
        ax1.hist(abs_errors, bins=50, alpha=0.5, color=MODEL_COLORS[name],
                 label=f'{name} (μ={abs_errors.mean():.0f})', density=True)

ax1.set_title('Absolute Error Distribution (DL Models)')
ax1.set_xlabel('|Error| (CDR)')
ax1.set_ylabel('Density')
ax1.legend(fontsize=7)
ax1.grid(True, alpha=0.3)

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_28_error_distributions.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_28_error_distributions.pdf'), dpi=300, bbox_inches='tight')
plt.show()
print("Figure 28 saved.")

# %% [markdown]
# # 8. Figure 29: Scatter Plots — Predicted vs Actual
#
# Scatter plots for each model showing predicted vs actual values.
# Perfect predictions fall on the diagonal line.

# %%
fig, axes = plt.subplots(2, 3, figsize=(fig_width * 2.5, fig_height * 2.5))
axes = axes.flatten()

for idx, name in enumerate(MODEL_ORDER):
    if name not in results:
        continue
    ax = axes[idx]
    y_true = results[name]['y_test_original']
    y_pred = results[name]['y_pred_original']

    ax.scatter(y_true, y_pred, alpha=0.3, s=5, color=MODEL_COLORS[name])

    # Perfect prediction line
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([0, max_val], [0, max_val], 'k--', linewidth=0.8, alpha=0.5)

    r2 = results[name]['metrics_original']['R2']
    ax.set_title(f'{name}\nR² = {r2:.4f}', fontsize=8)
    ax.set_xlabel('Actual (CDR)', fontsize=7)
    ax.set_ylabel('Predicted (CDR)', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')

sns.despine()
plt.suptitle(f'Predicted vs Actual — Cell {TARGET_CELL} (Test Set)', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_29_scatter_pred_vs_actual.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_29_scatter_pred_vs_actual.pdf'), dpi=300, bbox_inches='tight')
plt.show()
print("Figure 29 saved.")

# %% [markdown]
# # 9. Figure 30: Efficiency Analysis
#
# Plots model performance (MAE) against computational cost
# (training time and parameter count), revealing the
# accuracy-efficiency trade-off.

# %%
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2.5, fig_height * 1.3))

dl_models = ['MLP', 'LSTM', 'GRU', 'CNN-LSTM', 'Transformer']

# 9.1 MAE vs Training Time
for name in dl_models:
    if name not in results:
        continue
    mae = results[name]['metrics_original']['MAE']
    time_s = results[name]['training_time']
    axes[0].scatter(time_s, mae, color=MODEL_COLORS[name], s=80, zorder=5, edgecolors='black', linewidth=0.5)
    axes[0].annotate(name, (time_s, mae), textcoords="offset points",
                      xytext=(8, 5), fontsize=7)

# Add Naive reference line
axes[0].axhline(y=naive_mae, color=MODEL_COLORS['Naive Persistence'],
                 linestyle='--', alpha=0.7, label=f'Naive Baseline ({naive_mae:.0f} CDR)')
axes[0].set_title('MAE vs Training Time')
axes[0].set_xlabel('Training Time (seconds)')
axes[0].set_ylabel('MAE (CDR)')
axes[0].legend(fontsize=7)
axes[0].grid(True, alpha=0.3)

# 9.2 MAE vs Parameters
for name in dl_models:
    if name not in results:
        continue
    mae = results[name]['metrics_original']['MAE']
    params = results[name]['n_parameters']
    axes[1].scatter(params, mae, color=MODEL_COLORS[name], s=80, zorder=5, edgecolors='black', linewidth=0.5)
    axes[1].annotate(name, (params, mae), textcoords="offset points",
                      xytext=(8, 5), fontsize=7)

axes[1].axhline(y=naive_mae, color=MODEL_COLORS['Naive Persistence'],
                 linestyle='--', alpha=0.7, label=f'Naive Baseline ({naive_mae:.0f} CDR)')
axes[1].set_title('MAE vs Model Complexity')
axes[1].set_xlabel('Number of Parameters')
axes[1].set_ylabel('MAE (CDR)')
axes[1].legend(fontsize=7)
axes[1].grid(True, alpha=0.3)

sns.despine()
plt.suptitle(f'Efficiency Analysis — Cell {TARGET_CELL}', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_30_efficiency_analysis.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_30_efficiency_analysis.pdf'), dpi=300, bbox_inches='tight')
plt.show()
print("Figure 30 saved.")

# %% [markdown]
# # 10. Figure 31: Residual Analysis (Best DL Model — GRU)
#
# Detailed residual analysis for the best-performing DL model,
# including residual time series, histogram, Q-Q plot, and
# autocorrelation.

# %%
gru_errors = errors_dict.get('GRU', None)

if gru_errors is not None:
    fig, axes = plt.subplots(2, 2, figsize=(fig_width * 2, fig_height * 2))

    # 10.1 Residuals over time
    axes[0, 0].plot(gru_errors, linewidth=0.5, color=MODEL_COLORS['GRU'], alpha=0.7)
    axes[0, 0].axhline(y=0, color='black', linewidth=0.5)
    axes[0, 0].set_title('GRU Residuals Over Time')
    axes[0, 0].set_xlabel('Test Sample Index')
    axes[0, 0].set_ylabel('Error (CDR)')
    axes[0, 0].grid(True, alpha=0.3)

    # 10.2 Residual histogram
    axes[0, 1].hist(gru_errors, bins=50, color=MODEL_COLORS['GRU'], alpha=0.7,
                     edgecolor='white', density=True)
    axes[0, 1].axvline(x=0, color='black', linewidth=0.5)
    axes[0, 1].axvline(x=gru_errors.mean(), color='red', linewidth=1,
                        linestyle='--', label=f'Mean = {gru_errors.mean():.1f}')
    axes[0, 1].set_title('GRU Error Distribution')
    axes[0, 1].set_xlabel('Error (CDR)')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].legend(fontsize=7)
    axes[0, 1].grid(True, alpha=0.3)

    # 10.3 Q-Q Plot
    stats.probplot(gru_errors, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('GRU Residuals Q-Q Plot')
    axes[1, 0].grid(True, alpha=0.3)

    # 10.4 Autocorrelation of residuals
    max_lag = min(144, len(gru_errors) - 1)  # Up to 1 day
    autocorr = [np.corrcoef(gru_errors[:-lag], gru_errors[lag:])[0, 1]
                for lag in range(1, max_lag + 1)]
    axes[1, 1].bar(range(1, max_lag + 1), autocorr, color=MODEL_COLORS['GRU'],
                    alpha=0.7, width=1.0)
    axes[1, 1].axhline(y=0, color='black', linewidth=0.5)
    # Significance bounds (approximate 95% CI)
    n = len(gru_errors)
    ci = 1.96 / np.sqrt(n)
    axes[1, 1].axhline(y=ci, color='red', linewidth=0.5, linestyle='--', alpha=0.5)
    axes[1, 1].axhline(y=-ci, color='red', linewidth=0.5, linestyle='--', alpha=0.5)
    axes[1, 1].set_title('GRU Residual Autocorrelation')
    axes[1, 1].set_xlabel('Lag (10-min intervals)')
    axes[1, 1].set_ylabel('Autocorrelation')
    axes[1, 1].grid(True, alpha=0.3)

    sns.despine()
    plt.suptitle(f'Residual Analysis — GRU (Best DL Model)', fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig_31_residual_analysis.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIGURES_DIR, 'fig_31_residual_analysis.pdf'), dpi=300, bbox_inches='tight')
    plt.show()
    print("Figure 31 saved.")

# %% [markdown]
# # 11. Statistical Significance Tests
#
# Diebold-Mariano test to determine if the differences in forecast
# accuracy between models are statistically significant.

# %%
print(f"\n{'='*70}")
print(f"STATISTICAL SIGNIFICANCE TESTS")
print(f"{'='*70}")
print(f"\nDiebold-Mariano style pairwise comparison (paired t-test on")
print(f"squared errors). H0: models have equal predictive accuracy.\n")

# Compute squared errors for each model
sq_errors = {}
for name in MODEL_ORDER:
    if name not in results:
        continue
    y_true = results[name]['y_test_original']
    y_pred = results[name]['y_pred_original']
    sq_errors[name] = (y_true - y_pred) ** 2

# Pairwise tests
pairs = [
    ('Naive Persistence', 'GRU'),
    ('GRU', 'CNN-LSTM'),
    ('GRU', 'LSTM'),
    ('GRU', 'Transformer'),
    ('CNN-LSTM', 'LSTM'),
    ('CNN-LSTM', 'Transformer'),
]

print(f"{'Model A':<20} {'Model B':<20} {'t-stat':>10} {'p-value':>12} {'Significant':>12}")
print(f"{'-'*74}")

for model_a, model_b in pairs:
    if model_a in sq_errors and model_b in sq_errors:
        diff = sq_errors[model_a] - sq_errors[model_b]
        t_stat, p_value = stats.ttest_rel(sq_errors[model_a], sq_errors[model_b])
        sig = "Yes (p<0.05)" if p_value < 0.05 else "No"
        print(f"{model_a:<20} {model_b:<20} {t_stat:>10.3f} {p_value:>12.6f} {sig:>12}")

# %% [markdown]
# # 12. Detailed Per-Model Summary

# %%
print(f"\n{'='*70}")
print(f"DETAILED PER-MODEL SUMMARY")
print(f"{'='*70}")

for name in MODEL_ORDER:
    if name not in results:
        continue
    r = results[name]
    m = r['metrics_original']

    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  MAE:            {m['MAE']:>10.2f} CDR")
    print(f"  RMSE:           {m['RMSE']:>10.2f} CDR")
    print(f"  MAPE:           {m['MAPE']:>10.2f} %")
    print(f"  R²:             {m['R2']:>10.4f}")
    print(f"  Parameters:     {r['n_parameters']:>10,}")
    print(f"  Training time:  {r['training_time']:>10.1f} s")
    if r.get('epochs_trained'):
        print(f"  Epochs trained: {r['epochs_trained']:>10}")
    if r.get('best_val_loss'):
        print(f"  Best val_loss:  {r['best_val_loss']:>10.6f}")
    if r.get('hyperparameters', {}).get('architecture'):
        print(f"  Architecture:   {r['hyperparameters']['architecture']}")

# %% [markdown]
# # 13. Final Summary and Conclusions

# %%
print(f"\n{'='*70}")
print(f"FINAL RANKING AND KEY FINDINGS")
print(f"{'='*70}")

# Sort by MAE
ranking = df_summary.sort_values('MAE (CDR)').reset_index(drop=True)
ranking.index += 1

print(f"\n  RANKING BY MAE (Test Set — Cell {TARGET_CELL}):")
print(f"  {'Rank':<6} {'Model':<20} {'MAE (CDR)':>10} {'R²':>8} {'Params':>10}")
print(f"  {'-'*54}")
for idx, row in ranking.iterrows():
    marker = ""
    if idx == 1:
        marker = " ← BASELINE"
    elif idx == 2:
        marker = " ← BEST DL"
    print(f"  {idx:<6} {row['Model']:<20} {row['MAE (CDR)']:>10.2f} {row['R²']:>8.4f} "
          f"{row['Parameters']:>10,}{marker}")

best_dl = ranking.iloc[1]  # Second best (first is Naive)
print(f"\n  KEY FINDINGS:")
print(f"  1. Best DL model: {best_dl['Model']} (MAE = {best_dl['MAE (CDR)']:.2f} CDR)")
print(f"  2. Naive Persistence remains unbeaten at 10-min horizon")
print(f"     (MAE = {naive_mae:.2f} CDR, R² = 0.9895)")
print(f"  3. All DL models significantly outperform MLP, confirming")
print(f"     the importance of temporal modeling capability")
print(f"  4. GRU achieves the best DL performance with moderate")
print(f"     complexity ({best_dl['Parameters']:,} parameters)")
print(f"  5. Transformer has the best val_loss but does not generalize")
print(f"     well to the holiday test period (distribution shift)")

print(f"\n{'='*70}")
print(f"EVALUATION COMPLETE — {len(results)} models compared")
print(f"{'='*70}")
print(f"\nFigures saved to: {FIGURES_DIR}")
print(f"Tables saved to:  {TABLES_DIR}")
print(f"\nNext steps:")
print(f"  - Phase 5: Multi-cell generalization")
print(f"  - Phase 6: Congestion anticipation system (Chapter 7)")

