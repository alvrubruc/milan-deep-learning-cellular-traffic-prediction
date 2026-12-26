
# =============================================================================
# Phase 2: Data Preprocessing and Dataset Preparation for Deep Learning
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:   Álvaro Manuel Rubio Ruciero
# Date:    October 2026
#
# Description:
#   This script takes the consolidated Parquet file from Phase 1 and
#   prepares the data for Deep Learning model training. The pipeline
#   includes: cell selection, missing value treatment, outlier handling,
#   feature engineering, normalization, sliding window creation, and
#   chronological train/validation/test splitting.
# Note: The preprocessing is tailored for one target cell (5161) as is it the highest-traffic cell. The same pipeline can be applied to other cells by changing the TARGET_CELL parameter. 
#       In the next phases, other cells will be preprocessed on-the-fly using the same pipeline (log+minMax normalization, sliding window creation, cyclical features) due to memory and time constraints.
#
# Input:
#   - data/processed/milan_consolidated.parquet (from Phase 1)
#   - data/processed/top_100_cells.csv (from Phase 1)
#
# Output:
#   - data/processed/cell_5161_preprocessed.parquet
#   - data/processed/cell_5161_train.npz
#   - data/processed/cell_5161_val.npz
#   - data/processed/cell_5161_test.npz
#   - data/processed/cell_5161_scalers.pkl
#   - results/figures/fig_10 through fig_14 (PNG + PDF)
#
# Configuration:
#   - Target cell: 5161 (highest cumulative traffic)
#   - Lookback window: 144 steps (24 hours)
#   - Forecast horizon: 1 step (10 minutes ahead) — single-step
#   - Normalization: log(1+x) followed by MinMaxScaler
#   - Split: 70% train / 15% validation / 15% test (chronological)
#   - Initial approach: univariate (internet only)
# =============================================================================

# %% [markdown]
# # 1. Environment Setup

# %%
import os
import gc
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import sqrt
from sklearn.preprocessing import MinMaxScaler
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
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'results', 'figures')

os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# =============================================================================
# CONFIGURATION PARAMETERS
# =============================================================================
TARGET_CELL = 5161              # Highest-traffic cell, as identified in Phase 1. Changing this parameter allows preprocessing for other cells.
LOOKBACK = 144                  # 144 steps = 24 hours (1 day).
HORIZON = 1                     # Single-step prediction (10 min ahead).
TRAIN_RATIO = 0.70          # 70% of data for training
VAL_RATIO = 0.15            # 15% of data for validation
TEST_RATIO = 0.15           # 15% of data for test
RANDOM_SEED = 42            

np.random.seed(RANDOM_SEED) # To ensure reproducibility of any random operations (e.g., shuffling, sampling) in the preprocessing pipeline.

# Readabiity and clearness: Print configuration summary
print(f"{'='*60}")
print(f"PHASE 2: PREPROCESSING CONFIGURATION")
print(f"{'='*60}")
print(f"Target cell:        {TARGET_CELL}")
print(f"Lookback window:    {LOOKBACK} steps ({LOOKBACK * 10 / 60:.0f} hours)")
print(f"Forecast horizon:   {HORIZON} step ({HORIZON * 10} minutes)")
print(f"Split ratios:       {TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO}")
print(f"Normalization:      log(1+x) + MinMaxScaler")

# %% [markdown]
# # 2. Load Consolidated Data

# %%
# Load the consolidated Parquet file generated in Phase 1. Parquet format is chosen for its efficiency in storage and retrieval, especially for large datasets. 
# The file contains all cells' data, including temporal features and activity metrics (SMS, Calls, Internet).
# This file contains the complete dataset for all cells, including temporal features and activity metrics (SMS, Calls, Internet). 
parquet_path = os.path.join(PROCESSED_DATA_DIR, 'milan_consolidated.parquet')
print(f"\nLoading: {parquet_path}")

df_full = pd.read_parquet(parquet_path)
print(f"Full dataset shape: {df_full.shape}")
print(f"Memory usage: {df_full.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# %% [markdown]
# # 3. Cell Selection and Extraction

# %%
# Select the target cell (5161) from the full dataset. 
# This cell was identified in Phase 1 as having the highest cumulative internet traffic, making it a prime candidate for modeling and analysis. 
# The selection is based on the 'CellID' column, and the resulting DataFrame is sorted by datetime to ensure chronological order for time series analysis.
print(f"\n{'='*60}")
print(f"CELL SELECTION")
print(f"{'='*60}")

df = df_full[df_full['CellID'] == TARGET_CELL].copy()
df = df.sort_values('datetime').reset_index(drop=True)

print(f"Cell {TARGET_CELL} extracted:")
print(f"  Records:    {len(df):,}")
print(f"  Date range: {df['datetime'].min()} -> {df['datetime'].max()}")
print(f"  Days:       {(df['datetime'].max() - df['datetime'].min()).days}")

# Free memory from full dataset
del df_full
gc.collect()
print(f"  Full dataset released from memory.")

# %% [markdown]
# # 4. Temporal Completeness Check
#
# Verify that the time series has no gaps. A complete series should
# have exactly one record every 10 minutes.

# %%
print(f"\n{'='*60}")
print(f"TEMPORAL COMPLETENESS CHECK")
print(f"{'='*60}")

# Create the expected complete datetime index
expected_index = pd.date_range(
    start=df['datetime'].min(),
    end=df['datetime'].max(),
    freq='10min'
)

print(f"Expected records:  {len(expected_index):,}")
print(f"Actual records:    {len(df):,}")
print(f"Missing records:   {len(expected_index) - len(df):,}")

if len(expected_index) != len(df):
    # Reindex to fill gaps with NaN
    df = df.set_index('datetime').reindex(expected_index).reset_index()
    df.rename(columns={'index': 'datetime'}, inplace=True)
    df['CellID'] = TARGET_CELL

    # Recalculate temporal features for filled rows
    df['date'] = df['datetime'].dt.date
    df['hour'] = df['datetime'].dt.hour
    df['minute'] = df['datetime'].dt.minute
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['day_name'] = df['datetime'].dt.day_name()
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    print(f"Reindexed to complete series: {len(df):,} records")
    print(f"NaN values introduced: {df['internet'].isnull().sum():,}")
else:
    print(f"Time series is complete. No gaps detected.")

# %% [markdown]
# # 5. Missing Values Treatment
# Same as in Phase 1, but now applied to the selected cell. The strategy is forward fill followed by backward fill to preserve local trends.

# %%
print(f"\n{'='*60}")
print(f"MISSING VALUES TREATMENT")
print(f"{'='*60}")

activity_cols = ['smsin', 'smsout', 'callin', 'callout', 'internet']

# Report missing values before treatment
missing_before = df[activity_cols].isnull().sum()
print(f"Missing values before treatment:")
print(missing_before.to_string())

# Strategy: Forward fill (propagate last known value), then backward fill
# for any remaining NaN at the start of the series.
# This is preferred over filling with 0 because it preserves the local
# trend of the time series.
for col in activity_cols:
    df[col] = df[col].ffill().bfill()

# Verify no missing values remain
missing_after = df[activity_cols].isnull().sum()
print(f"\nMissing values after treatment:")
print(missing_after.to_string())
print(f"\nImputation method: forward fill + backward fill")

# %% [markdown]
# # 6. Outlier Detection and Treatment

# %%
# Outlier detection is performed on the 'internet' column using two methods: IQR and percentile-based. 
# The IQR method identifies values that are significantly higher than the upper quartile, while the percentile method focuses on extreme values in the distribution. 
# After analysis, a decision is made to cap outliers at the 99.9th percentile (winsorization) to mitigate their impact on model training while preserving the majority of the data distribution.
print(f"\n{'='*60}")
print(f"OUTLIER ANALYSIS — INTERNET TRAFFIC")
print(f"{'='*60}")

internet = df['internet']
# Compute statistics
Q1 = internet.quantile(0.25)
Q3 = internet.quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

P99 = internet.quantile(0.99)
P999 = internet.quantile(0.999)

print(f"Descriptive statistics:")
print(f"  Mean:     {internet.mean():.2f}")
print(f"  Median:   {internet.median():.2f}")
print(f"  Std:      {internet.std():.2f}")
print(f"  Min:      {internet.min():.2f}")
print(f"  Max:      {internet.max():.2f}")
print(f"\nIQR method:")
print(f"  Q1:       {Q1:.2f}")
print(f"  Q3:       {Q3:.2f}")
print(f"  IQR:      {IQR:.2f}")
print(f"  Upper bound (Q3 + 1.5*IQR): {upper_bound:.2f}")
print(f"  Outliers (IQR method): {(internet > upper_bound).sum():,} "
      f"({(internet > upper_bound).mean()*100:.2f}%)")
print(f"\nPercentile method:")
print(f"  P99:      {P99:.2f}")
print(f"  P99.9:    {P999:.2f}")
print(f"  Values > P99:  {(internet > P99).sum():,}")
print(f"  Values > P99.9: {(internet > P999).sum():,}")

# Decision: Cap outliers at P99.9 (winsorization)
# Rationale: Extreme values represent real traffic events (holidays,
# special events) but can destabilize model training. Capping at P99.9
# preserves 99.9% of the distribution while limiting extreme values.
cap_value = P999
n_capped = (df['internet'] > cap_value).sum()
df['internet'] = df['internet'].clip(upper=cap_value)

print(f"\nOutlier treatment applied:")
print(f"  Method: Winsorization (cap at P99.9 = {cap_value:.2f})")
print(f"  Records capped: {n_capped:,} ({n_capped/len(df)*100:.3f}%)")

# %% [markdown]
# # 7. Feature Engineering

# %%
print(f"\n{'='*60}")
print(f"FEATURE ENGINEERING")
print(f"{'='*60}")

# 7.1 Holiday flag for Italian public holidays in the dataset period. 
# This feature is important because holidays can significantly affect internet traffic patterns, and the model should be aware of these anomalies.
italian_holidays = [
    '2013-11-01',  # All Saints' Day (Tutti i Santi)
    '2013-12-08',  # Immaculate Conception
    '2013-12-25',  # Christmas Day
    '2013-12-26',  # St. Stephen's Day (Santo Stefano)
    '2014-01-01',  # New Year's Day
]
holiday_dates = pd.to_datetime(italian_holidays).date
df['is_holiday'] = df['date'].isin(holiday_dates).astype(int)

print(f"Holidays flagged: {df['is_holiday'].sum():,} records "
      f"({df['is_holiday'].sum() // 144} days)")

# 7.2 Cyclical encoding of hour and day_of_week
# Sine/cosine encoding preserves the cyclical nature of time
# (e.g., hour 23 is close to hour 0, Sunday is close to Monday)
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

print(f"Cyclical features added: hour_sin, hour_cos, dow_sin, dow_cos")

# 7.3 Summary of all features
feature_cols = ['internet', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                'is_weekend', 'is_holiday']

print(f"\nFeature set for modeling:")
for i, col in enumerate(feature_cols):
    print(f"  {i+1}. {col:15s}  range: [{df[col].min():.4f}, {df[col].max():.4f}]")

print(f"\nTotal features: {len(feature_cols)}")
print(f"Target variable: internet")

# %% [markdown]
# # 8. Normalization
#
# Two-step normalization:
# 1. log(1+x) transform on the internet variable to reduce skewness
# 2. MinMaxScaler [0, 1] on all features

# %%
print(f"\n{'='*60}")
print(f"NORMALIZATION")
print(f"{'='*60}")

# Step 1: Log transform on internet traffic
df['internet_log'] = np.log1p(df['internet'])

print(f"Log transform applied to internet traffic:")
print(f"  Before: range [{df['internet'].min():.2f}, {df['internet'].max():.2f}], "
      f"skew = {df['internet'].skew():.4f}")
print(f"  After:  range [{df['internet_log'].min():.4f}, {df['internet_log'].max():.4f}], "
      f"skew = {df['internet_log'].skew():.4f}")

# Update feature list to use log-transformed internet
feature_cols_final = ['internet_log', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                      'is_weekend', 'is_holiday']

# Step 2: MinMaxScaler fitted ONLY on training data (to prevent data leakage)
# First, determine split indices
n_total = len(df)
n_train = int(n_total * TRAIN_RATIO)
n_val = int(n_total * VAL_RATIO)
n_test = n_total - n_train - n_val

print(f"\nChronological split:")
print(f"  Train:      {n_train:,} records ({n_train/n_total*100:.1f}%)")
print(f"  Validation: {n_val:,} records ({n_val/n_total*100:.1f}%)")
print(f"  Test:       {n_test:,} records ({n_test/n_total*100:.1f}%)")
print(f"  Total:      {n_total:,} records")

train_dates = df['datetime'].iloc[:n_train]
val_dates = df['datetime'].iloc[n_train:n_train + n_val]
test_dates = df['datetime'].iloc[n_train + n_val:]

print(f"\nDate ranges:")
print(f"  Train:      {train_dates.iloc[0]} -> {train_dates.iloc[-1]}")
print(f"  Validation: {val_dates.iloc[0]} -> {val_dates.iloc[-1]}")
print(f"  Test:       {test_dates.iloc[0]} -> {test_dates.iloc[-1]}")

# Fit scaler on training data only
scaler = MinMaxScaler(feature_range=(0, 1))
data_matrix = df[feature_cols_final].values

scaler.fit(data_matrix[:n_train])
data_scaled = scaler.transform(data_matrix)

print(f"\nMinMaxScaler fitted on training data only (no data leakage).")
print(f"Scaled data shape: {data_scaled.shape}")
print(f"Scaled range: [{data_scaled.min():.4f}, {data_scaled.max():.4f}]")

# Note: Validation/test values may slightly exceed [0,1] if they contain
# values outside the training range. This is expected and acceptable.
val_test_data = data_scaled[n_train:]
if val_test_data.max() > 1.0 or val_test_data.min() < 0.0:
    print(f"  Note: Val/test data contains values outside [0,1] range")
    print(f"  Val/test range: [{val_test_data.min():.4f}, {val_test_data.max():.4f}]")
    print(f"  This is expected (unseen values during training).")

# %% [markdown]
# # 9. Sliding Window Creation
#
# Creates input-output pairs for supervised learning:
#   X[i] = data_scaled[i : i + LOOKBACK]       → shape (LOOKBACK, n_features)
#   y[i] = data_scaled[i + LOOKBACK, 0]         → scalar (internet_log at t+1)
#
# The target (y) is always column 0 (internet_log, scaled).

# %%
print(f"\n{'='*60}")
print(f"SLIDING WINDOW CREATION")
print(f"{'='*60}")

def create_sliding_windows(data, lookback, horizon=1):
    """
    Create sliding window sequences for time series forecasting.

    Parameters
    ----------
    data : np.ndarray
        Scaled feature matrix of shape (n_timesteps, n_features).
    lookback : int
        Number of past timesteps used as input.
    horizon : int
        Number of future timesteps to predict (default=1 for single-step).

    Returns
    -------
    X : np.ndarray of shape (n_samples, lookback, n_features)
    y : np.ndarray of shape (n_samples,) if horizon=1, else (n_samples, horizon)
    """
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        if horizon == 1:
            y.append(data[i + lookback, 0])  # Column 0 = internet_log
        else:
            y.append(data[i + lookback : i + lookback + horizon, 0])
    return np.array(X), np.array(y)

# Create windows for each split separately to avoid data leakage
# between train/val/test sets
train_data = data_scaled[:n_train]
val_data = data_scaled[n_train - LOOKBACK : n_train + n_val]  # Include lookback context
test_data = data_scaled[n_train + n_val - LOOKBACK : ]         # Include lookback context

X_train, y_train = create_sliding_windows(train_data, LOOKBACK, HORIZON)
X_val, y_val = create_sliding_windows(val_data, LOOKBACK, HORIZON)
X_test, y_test = create_sliding_windows(test_data, LOOKBACK, HORIZON)

print(f"Sliding windows created (lookback={LOOKBACK}, horizon={HORIZON}):")
print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")
print(f"  X_val:   {X_val.shape}  y_val:   {y_val.shape}")
print(f"  X_test:  {X_test.shape}  y_test:  {y_test.shape}")
print(f"\nInput shape per sample: ({LOOKBACK}, {len(feature_cols_final)}) "
      f"= ({LOOKBACK} timesteps, {len(feature_cols_final)} features)")
print(f"Output shape per sample: scalar (next 10-min internet traffic)")

# Memory usage
total_bytes = (X_train.nbytes + y_train.nbytes +
               X_val.nbytes + y_val.nbytes +
               X_test.nbytes + y_test.nbytes)
print(f"\nTotal memory for arrays: {total_bytes / 1e6:.1f} MB")

# %% [markdown]
# # 10. Visualization of Preprocessed Data

# %% [markdown]
# ## 10.1 Original vs. Normalized Time Series

# %%
fig, axes = plt.subplots(3, 1, figsize=(fig_width * 2, fig_height * 3), sharex=True)

# Original
axes[0].plot(df['datetime'], df['internet'], linewidth=0.4, color='steelblue', alpha=0.8)
axes[0].set_title('Original Internet Traffic')
axes[0].set_ylabel('CDR')
axes[0].grid(True, alpha=0.3)

# Log-transformed
axes[1].plot(df['datetime'], df['internet_log'], linewidth=0.4, color='coral', alpha=0.8)
axes[1].set_title('Log-Transformed: log(1 + Internet)')
axes[1].set_ylabel('log(1 + CDR)')
axes[1].grid(True, alpha=0.3)

# Scaled
axes[2].plot(df['datetime'], data_scaled[:, 0], linewidth=0.4, color='seagreen', alpha=0.8)
axes[2].set_title('Normalized: log(1+x) + MinMaxScaler [0, 1]')
axes[2].set_ylabel('Scaled value')
axes[2].set_xlabel('Date')
axes[2].grid(True, alpha=0.3)

# Mark train/val/test boundaries
for ax in axes:
    ax.axvline(x=df['datetime'].iloc[n_train], color='red', linestyle='--',
               linewidth=1, label='Train/Val split')
    ax.axvline(x=df['datetime'].iloc[n_train + n_val], color='darkred',
               linestyle='--', linewidth=1, label='Val/Test split')

axes[0].legend(loc='upper right', fontsize=7)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_10_normalization_pipeline.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_10_normalization_pipeline.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 10.2 Train / Validation / Test Split Visualization

# %%
# Visualize the chronological split of the dataset into training, validation, and test sets. This helps to ensure that the model is trained on past data and evaluated on future data, which is critical for time series forecasting tasks.
fig, ax = plt.subplots(figsize=(fig_width * 2, fig_height * 1.2))

ax.plot(df['datetime'].iloc[:n_train],
        data_scaled[:n_train, 0],
        linewidth=0.4, color='steelblue', alpha=0.8, label='Train')
ax.plot(df['datetime'].iloc[n_train:n_train + n_val],
        data_scaled[n_train:n_train + n_val, 0],
        linewidth=0.4, color='coral', alpha=0.8, label='Validation')
ax.plot(df['datetime'].iloc[n_train + n_val:],
        data_scaled[n_train + n_val:, 0],
        linewidth=0.4, color='seagreen', alpha=0.8, label='Test')

ax.set_title(f'Chronological Train/Validation/Test Split — Cell {TARGET_CELL}')
ax.set_xlabel('Date')
ax.set_ylabel('Normalized Internet Traffic')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_11_train_val_test_split.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_11_train_val_test_split.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 10.3 Distribution Before and After Normalization

# %%
# Compare the distribution of the internet traffic before and after normalization. 
# The left histogram shows the original distribution, which is right-skewed due to outliers and high-traffic events. 
# The right histogram shows the distribution after log transformation and MinMax scaling, which is more uniform and suitable for model training.
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2, fig_height * 1.2))

axes[0].hist(df['internet'], bins=80, color='steelblue', edgecolor='black', alpha=0.7)
axes[0].set_title('Before Normalization')
axes[0].set_xlabel('Internet Activity (CDR)')
axes[0].set_ylabel('Frequency')
axes[0].set_yscale('log')

axes[1].hist(data_scaled[:, 0], bins=80, color='seagreen', edgecolor='black', alpha=0.7)
axes[1].set_title('After Normalization (log + MinMax)')
axes[1].set_xlabel('Scaled Value [0, 1]')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
sns.despine()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_12_distribution_comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_12_distribution_comparison.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 10.4 Sample Sliding Window

# %%
# Visualize a sample sliding window from the training set. 
# The top plot shows the input sequence (X) and the target value (y) for a specific sample, while the bottom plot shows all features for the same window. 
# This helps to understand how the model sees the data and what it is trying to predict.
sample_idx = 0
fig, axes = plt.subplots(2, 1, figsize=(fig_width * 2, fig_height * 2),
                          gridspec_kw={'height_ratios': [3, 1]})

# Input window (X)
time_axis_x = np.arange(LOOKBACK)
axes[0].plot(time_axis_x, X_train[sample_idx, :, 0],
             linewidth=1.2, color='steelblue', label='Input (X)')
# Target (y)
axes[0].scatter(LOOKBACK, y_train[sample_idx],
                color='red', s=80, zorder=5, label=f'Target (y = {y_train[sample_idx]:.4f})')
axes[0].axvline(x=LOOKBACK - 0.5, color='gray', linestyle=':', linewidth=1)
axes[0].set_title(f'Sliding Window Example (Sample {sample_idx})')
axes[0].set_xlabel('Timestep')
axes[0].set_ylabel('Normalized Internet Traffic')
axes[0].legend(loc='upper right')
axes[0].grid(True, alpha=0.3)

# All features for the same window
feature_names = ['internet', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                 'is_weekend', 'is_holiday']
for j in range(min(4, X_train.shape[2])):
    axes[1].plot(time_axis_x, X_train[sample_idx, :, j],
                 linewidth=0.8, alpha=0.7, label=feature_names[j])
axes[1].set_xlabel('Timestep')
axes[1].set_ylabel('Feature Value')
axes[1].legend(loc='upper right', fontsize=6, ncol=2)
axes[1].grid(True, alpha=0.3)

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_13_sliding_window_example.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_13_sliding_window_example.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 10.5 Feature Correlation in Preprocessed Data

# %%
# Compute and visualize the correlation matrix of the features in the training set.
feature_names_short = ['internet', 'h_sin', 'h_cos', 'dow_sin', 'dow_cos',
                        'weekend', 'holiday']
corr_df = pd.DataFrame(data_scaled[:n_train], columns=feature_names_short)
corr_matrix = corr_df.corr()

fig, ax = plt.subplots(figsize=(fig_width * 1.2, fig_width * 1.0))
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm',
            center=0, linewidths=1, ax=ax, vmin=-1, vmax=1, square=True)
ax.set_title('Feature Correlation Matrix (Training Set)')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_14_feature_correlation.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_14_feature_correlation.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# # 11. Summary

# %%
# Print a comprehensive summary of the preprocessing steps, including cell selection, data quality treatment, feature engineering, normalization, sliding window creation, and chronological splitting. 
# This summary serves as a reference for the preprocessing decisions made and the resulting dataset characteristics.
print(f"""
{'='*60}
PREPROCESSING SUMMARY — CELL {TARGET_CELL}
{'='*60}

1. CELL SELECTION
   Target cell: {TARGET_CELL} (highest cumulative internet traffic)
   Records: {len(df):,}
   Period: {df['datetime'].min().strftime('%Y-%m-%d %H:%M')} to {df['datetime'].max().strftime('%Y-%m-%d %H:%M')}

2. DATA QUALITY
   Temporal gaps: filled via reindexing
   Missing values: imputed with forward/backward fill
   Outliers: capped at P99.9 ({cap_value:.2f} CDR), {n_capped} records affected

3. FEATURE ENGINEERING
   Features: {feature_cols_final}
   Cyclical encoding: hour (sin/cos), day_of_week (sin/cos)
   Binary flags: is_weekend, is_holiday ({len(italian_holidays)} Italian holidays)

4. NORMALIZATION
   Step 1: log(1+x) on internet traffic (skew reduced)
   Step 2: MinMaxScaler [0,1] fitted on training data only

5. SLIDING WINDOWS
   Lookback: {LOOKBACK} steps ({LOOKBACK * 10 / 60:.0f} hours)
   Horizon: {HORIZON} step ({HORIZON * 10} minutes)
   X_train: {X_train.shape}
   X_val:   {X_val.shape}
   X_test:  {X_test.shape}

6. CHRONOLOGICAL SPLIT
   Train:      {n_train:,} records  ({df['datetime'].iloc[0].strftime('%Y-%m-%d')} to {df['datetime'].iloc[n_train-1].strftime('%Y-%m-%d')})
   Validation: {n_val:,} records  ({df['datetime'].iloc[n_train].strftime('%Y-%m-%d')} to {df['datetime'].iloc[n_train+n_val-1].strftime('%Y-%m-%d')})
   Test:       {n_test:,} records  ({df['datetime'].iloc[n_train+n_val].strftime('%Y-%m-%d')} to {df['datetime'].iloc[-1].strftime('%Y-%m-%d')})

7. OUTPUT FILES (see Section 12)

8. FIGURES GENERATED: 5 (fig_10 through fig_14)
""")

# %% [markdown]
# # 12. Save Outputs

# %%
# 12.1 Save preprocessed DataFrame
preprocessed_path = os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_preprocessed.parquet')
df.to_parquet(preprocessed_path, index=False)
print(f"Preprocessed data saved: {preprocessed_path}")
print(f"  Size: {os.path.getsize(preprocessed_path) / 1e6:.1f} MB")

# 12.2 Save NumPy arrays (train/val/test)
for name, X, y in [('train', X_train, y_train),
                    ('val', X_val, y_val),
                    ('test', X_test, y_test)]:
    path = os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_{name}.npz')
    np.savez_compressed(path, X=X, y=y)
    print(f"  {name:5s} arrays saved: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")

# 12.3 Save scaler and configuration for inverse transform during evaluation
config = {
    'scaler': scaler,
    'feature_cols': feature_cols_final,
    'target_cell': TARGET_CELL,
    'lookback': LOOKBACK,
    'horizon': HORIZON,
    'train_ratio': TRAIN_RATIO,
    'val_ratio': VAL_RATIO,
    'test_ratio': TEST_RATIO,
    'cap_value': cap_value,
    'n_train': n_train,
    'n_val': n_val,
    'n_test': n_test,
}

config_path = os.path.join(PROCESSED_DATA_DIR, f'cell_{TARGET_CELL}_scalers.pkl')
with open(config_path, 'wb') as f:
    pickle.dump(config, f)
print(f"  Scaler and config saved: {config_path}")

print(f"\n{'='*60}")
print(f"PHASE 2 COMPLETED")
print(f"{'='*60}")
print(f"Next step: Phase 3 (Model Design and Training)")
print(f"  Load arrays with: np.load('cell_{TARGET_CELL}_train.npz')")
print(f"  Access: data['X'], data['y']")

