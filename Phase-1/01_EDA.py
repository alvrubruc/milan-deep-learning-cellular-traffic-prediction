

# =============================================================================
# Phase 1: Data Loading and Exploratory Data Analysis (EDA)
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    October 2026
#
# Description:
#   This script loads the 62 TSV files from the Telecom Italia Big Data
#   Challenge dataset (Milan, Nov 2013 - Jan 2014), aggregates records
#   by cell and timestamp, performs exploratory data analysis, and exports
#   the consolidated dataset for subsequent preprocessing phases.
#
# Dataset reference:
#   Barlacchi, G., De Nadai, M., Larcher, R. et al. "A multi-source
#   dataset of urban life in the city of Milan and the Province of
#   Trentino." Sci Data 2, 150055 (2015).
#
# Input:
#   - 62 TSV files in data/raw/ (sms-call-internet-mi-*.txt)
#
# Output:
#   - data/processed/milan_consolidated.parquet (aggregated dataset)
#   - data/processed/top_100_cells.csv (highest-traffic cells)
#   - results/figures/fig_01 through fig_09 (PNG + PDF)
#
# =============================================================================

# %% [markdown]
# # 1. Environment Setup

# %%
import os
import glob
import gc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import sqrt
import warnings

warnings.filterwarnings('ignore')

# Set up the figure size and style for plots. This configuration ensures that the plots are suitable for inclusion in academic papers.
fig_width_pt = 345
inches_per_pt = 1.0 / 72.27
golden_mean = (sqrt(5) - 1.0) / 2.0
fig_width = fig_width_pt * inches_per_pt
fig_height = fig_width * golden_mean

sns.set_style("ticks") # Set the style of seaborn plots to "ticks" for a clean look
sns.set_context("paper") # Set the context to "paper" for appropriate scaling of plot elements

# Project paths, for better organization
PROJECT_ROOT = r'C:\Users\amrubior\Desktop\TFM\tfm-milan'
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'results', 'figures')

os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

print(f"Raw data directory:       {RAW_DATA_DIR}")
print(f"Processed data directory: {PROCESSED_DATA_DIR}")
print(f"Figures directory:        {FIGURES_DIR}")

if not os.path.exists(RAW_DATA_DIR): # Check if the raw data directory exists
    raise FileNotFoundError(
        f"\nERROR: Directory not found: {RAW_DATA_DIR}\n"
        f"Please verify the PROJECT_ROOT path is correct."
    )

# %% [markdown]
# # 2. Data Loading
#
# The Telecom Italia dataset consists of TSV files with 8 fields per record:
#
# | Column      | Description                                        |
# |-------------|----------------------------------------------------|
# | CellID      | Grid cell identifier (1 to 10,000)                 |
# | timestamp   | Unix timestamp in milliseconds                     |
# | countrycode | Country code of the mobile operator                |
# | smsin       | Incoming SMS activity (normalized CDR)              |
# | smsout      | Outgoing SMS activity (normalized CDR)              |
# | callin      | Incoming call activity (normalized CDR)             |
# | callout     | Outgoing call activity (normalized CDR)             |
# | internet    | Internet traffic activity (normalized CDR)          |
#
# Since multiple rows exist per CellID and timestamp (one per country code), 
# and we are intereseted in the total activity per cell, not in the country code where the activity occurred,
# records are aggregated by summing activity values across all country codes
# in order to obtain a single record per cell per 10-minute interval.

# %%
COLUMN_NAMES = [
    'CellID', 'timestamp', 'countrycode',
    'smsin', 'smsout', 'callin', 'callout', 'internet'
]
ACTIVITY_COLS = ['smsin', 'smsout', 'callin', 'callout', 'internet']

file_pattern = os.path.join(RAW_DATA_DIR, 'sms-call-internet-mi-*.txt')
files = sorted(glob.glob(file_pattern))

print(f"\nFiles found: {len(files)}") # Print the number of files found in the raw data directory that match the specified pattern for cleanliness and verification
if len(files) > 0:
    print(f"First file: {os.path.basename(files[0])}")
    print(f"Last file:  {os.path.basename(files[-1])}")
else:
    raise FileNotFoundError(
        f"\nNo files matching 'sms-call-internet-mi-*.txt' found in:\n"
        f"  {RAW_DATA_DIR}\n"
        f"Available files: {os.listdir(RAW_DATA_DIR)[:10]}"
    )

# %%
print(f"\nLoading and aggregating {len(files)} files...") # Load each TSV file, aggregate by CellID and timestamp, and concatenate into a single DataFrame. This process reduces the dataset size and prepares it for analysis.
print("-" * 70)

aggregated_chunks = [] # List to hold aggregated DataFrames for each file
total_raw = 0 # Total number of raw records
total_agg = 0 # Total number of aggregated records

# Iterate over each file, read it into a DataFrame, aggregate the activity columns by CellID and timestamp, and append the result to the list of aggregated chunks. This loop also tracks the number of raw and aggregated records for reporting.
for i, filepath in enumerate(files): 
    df_raw = pd.read_csv(
        filepath, sep='\t', header=None,
        names=COLUMN_NAMES, encoding='utf-8-sig'
    )
    raw_count = len(df_raw)
    total_raw += raw_count

    df_raw['datetime'] = pd.to_datetime(df_raw['timestamp'], unit='ms') # Convert the Unix timestamp to a human-readable datetime format for easier analysis and visualization

    df_agg = df_raw.groupby(['CellID', 'datetime'], as_index=False)[ACTIVITY_COLS].sum() # Aggregate the activity columns by CellID and timestamp
    agg_count = len(df_agg)
    total_agg += agg_count
#   Append the aggregated DataFrame to the list of chunks and clean up memory by deleting the raw and aggregated DataFrames and calling garbage collection. This helps manage memory usage during processing of large datasets.
    aggregated_chunks.append(df_agg)
    del df_raw, df_agg
    gc.collect()
#   Print progress every 10 files or on the last file, including the number of raw and aggregated records and the accumulated memory usage of the aggregated chunks. This provides feedback on the processing status and resource usage.
    if (i + 1) % 10 == 0 or (i + 1) == len(files):
        mem_mb = sum(c.memory_usage(deep=True).sum() for c in aggregated_chunks) / 1e6
        print(f"  [{i+1:>3}/{len(files)}] {os.path.basename(filepath):>45} "
              f"| raw: {raw_count:>8,} -> agg: {agg_count:>8,} "
              f"| Accumulated RAM: {mem_mb:>8,.1f} MB")

print(f"\nConcatenating {len(aggregated_chunks)} chunks...")
df = pd.concat(aggregated_chunks, ignore_index=True)
del aggregated_chunks
gc.collect()

print(f"\n{'='*60}")
print(f"CONSOLIDATED DATASET")
print(f"{'='*60}")
print(f"Total raw records:          {total_raw:,}")
print(f"Records after aggregation:  {len(df):,}")
print(f"Reduction:                  {100 * (1 - len(df) / total_raw):.1f}%")
print(f"Memory usage:               {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# %% [markdown]
# # 3. Temporal Feature Extraction

# %%
df['date'] = df['datetime'].dt.date
df['hour'] = df['datetime'].dt.hour
df['minute'] = df['datetime'].dt.minute
df['day_of_week'] = df['datetime'].dt.dayofweek   # 0 = Monday, 6 = Sunday
df['day_name'] = df['datetime'].dt.day_name()
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

print("First 10 rows of the aggregated dataset:\n")
print(df.head(10).to_string())

# %% [markdown]
# # 4. General Dataset Information

# %%
print(f"\n{'='*60}")
print(f"GENERAL DATASET INFORMATION")
print(f"{'='*60}")
print(f"Shape:              {df.shape}")
print(f"Temporal range:     {df['datetime'].min()} -> {df['datetime'].max()}")
print(f"Days covered:       {(df['datetime'].max() - df['datetime'].min()).days}")
print(f"Unique cells:       {df['CellID'].nunique():,}")
print(f"Unique timestamps:  {df['datetime'].nunique():,}")

# Verify temporal resolution using a single cell
sample_cell = df[df['CellID'] == 1].sort_values('datetime')
time_diffs = sample_cell['datetime'].diff().dropna()
print(f"\nTemporal resolution (verified with CellID = 1):")
print(f"  Most frequent interval: {time_diffs.mode().iloc[0]}")
print(f"  Records for CellID 1:   {len(sample_cell):,}")
print(f"  Expected (62 days x 144): {62 * 144:,}")

print(f"\nTimestamps per day:")
daily_intervals = df.groupby('date')['datetime'].nunique()
print(f"    Mean:  {daily_intervals.mean():.1f}")
print(f"    Min:   {daily_intervals.min()}")
print(f"    Max:   {daily_intervals.max()}")

# %% [markdown]
# # 5. Descriptive Statistics and Missing Values Analysis

# %%
print(f"{'='*60}")
print(f"DESCRIPTIVE STATISTICS")
print(f"{'='*60}")
print(df[ACTIVITY_COLS].describe().round(4).to_string())

# %%
# Check for missing values in the activity columns and report the number of missing and non-null records for each column, as well as the percentage of total records that are missing. 
# This provides insight into data quality and potential issues for subsequent analysis.
print(f"\n{'='*60}")
print(f"MISSING VALUES ANALYSIS")
print(f"{'='*60}")
null_counts = df[ACTIVITY_COLS].isnull().sum()
null_pcts = (df[ACTIVITY_COLS].isnull().mean() * 100).round(2)
total_rows = len(df)

null_info = pd.DataFrame({
    'Missing': null_counts,
    '% of total': null_pcts,
    'Non-null': total_rows - null_counts
})

print(null_info.to_string())
print(f"\nTotal records: {total_rows:,}")
print(f"\nNote: After aggregation by CellID and timestamp, NaN values")
print(f"      were resolved by the summation operation. Any remaining")
print(f"      missing values will be imputed as 0 in Phase 2.")

# %% [markdown]
# # 6. Exploratory Data Analysis

# %% [markdown]
# ## 6.1 Distribution of Internet Traffic (Target Variable)

# %%
# Analyze the distribution of the 'internet' activity column, which is the target variable for prediction. 
# This includes plotting histograms, boxplots, and log-transformed distributions to understand the data's characteristics and identify potential outliers or skewness.
internet_data = df['internet'].dropna()

fig, axes = plt.subplots(1, 3, figsize=(fig_width * 2.5, fig_height * 1.2))

axes[0].hist(internet_data, bins=100, color='steelblue', edgecolor='black', alpha=0.7)
axes[0].set_title('Distribution of Internet Traffic')
axes[0].set_xlabel('Internet Activity (CDR)')
axes[0].set_ylabel('Frequency (log scale)')
axes[0].set_yscale('log')

axes[1].boxplot(internet_data, vert=True)
axes[1].set_title('Boxplot — Internet Traffic')
axes[1].set_ylabel('Internet Activity')

axes[2].hist(np.log1p(internet_data), bins=100, color='coral', edgecolor='black', alpha=0.7)
axes[2].set_title('Distribution of log(1 + Internet)')
axes[2].set_xlabel('log(1 + Activity)')
axes[2].set_ylabel('Frequency')

plt.tight_layout()
sns.despine()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_01_internet_distribution.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_01_internet_distribution.pdf'), dpi=300, bbox_inches='tight')
plt.show()

print(f"\nInternet traffic statistics:")
print(f"  Valid records:  {len(internet_data):,}")
print(f"  Mean:           {internet_data.mean():.4f}")
print(f"  Median:         {internet_data.median():.4f}")
print(f"  Std deviation:  {internet_data.std():.4f}")
print(f"  Skewness:       {internet_data.skew():.4f}")
print(f"  Kurtosis:       {internet_data.kurtosis():.4f}")
print(f"  Percentile 90:  {internet_data.quantile(0.90):.4f}")
print(f"  Percentile 95:  {internet_data.quantile(0.95):.4f}")
print(f"  Percentile 99:  {internet_data.quantile(0.99):.4f}")

# %% [markdown]
# ## 6.2 Average Hourly Profile

# %%
# Compute the average hourly profile of internet traffic across all cells. 
# This involves grouping the data by hour and calculating the mean internet activity for each hour of the day. 
# The resulting profile is then plotted to visualize typical daily patterns in internet usage.
hourly_profile = df.groupby('hour')['internet'].mean()

fig, ax = plt.subplots(figsize=(fig_width * 1.5, fig_height * 1.2))
ax.plot(hourly_profile.index, hourly_profile.values,
        marker='o', linewidth=2, color='steelblue', markersize=5)
ax.fill_between(hourly_profile.index, hourly_profile.values, alpha=0.15, color='steelblue')
ax.set_title('Average Hourly Internet Traffic Profile (All Cells)')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Internet Activity (mean CDR)')
ax.set_xticks(range(0, 24))
ax.grid(True, alpha=0.3)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_02_hourly_profile.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_02_hourly_profile.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 6.3 Average Traffic by Day of Week

# %%
# Compute the average internet traffic for each day of the week. 
# This analysis helps identify patterns related to weekdays and weekends, providing insights into user behavior and network load variations throughout the week.

day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
daily_profile = df.groupby('day_name')['internet'].mean().reindex(day_order)

fig, ax = plt.subplots(figsize=(fig_width * 1.3, fig_height * 1.2))
colors = ['steelblue'] * 5 + ['coral'] * 2
ax.bar(daily_profile.index, daily_profile.values, color=colors, edgecolor='black', alpha=0.8)
ax.set_title('Average Internet Traffic by Day of Week')
ax.set_xlabel('Day of Week')
ax.set_ylabel('Internet Activity (mean CDR)')
ax.grid(True, alpha=0.3, axis='y')
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_03_weekly_profile.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_03_weekly_profile.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 6.4 Heatmap: Hour x Day of Week

# %%
# Create a heatmap to visualize the average internet traffic across hours of the day and days of the week.
heatmap_data = df.groupby(['day_of_week', 'hour'])['internet'].mean().unstack()
heatmap_data.index = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

fig, ax = plt.subplots(figsize=(fig_width * 2, fig_height * 1.3))
sns.heatmap(heatmap_data, cmap='YlOrRd', annot=False,
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Internet Activity (CDR)'})
ax.set_title('Internet Traffic by Hour and Day of Week')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Day of Week')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_04_heatmap_hour_day.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_04_heatmap_hour_day.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 6.5 Top 20 Cells by Cumulative Internet Traffic

# %%
# Identify the top 20 cells with the highest cumulative internet traffic over the entire dataset.
top_cells = df.groupby('CellID')['internet'].sum().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(fig_width * 1.8, fig_height * 1.2))
top_cells.head(20).plot(kind='bar', color='steelblue', edgecolor='black', alpha=0.8, ax=ax)
ax.set_title('Top 20 Cells by Cumulative Internet Traffic')
ax.set_xlabel('Cell ID')
ax.set_ylabel('Cumulative Internet Activity')
ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=45)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_05_top20_cells.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_05_top20_cells.pdf'), dpi=300, bbox_inches='tight')
plt.show()

print(f"Top 10 cells by cumulative traffic:")
for i, (cell_id, traffic) in enumerate(top_cells.head(10).items()):
    print(f"  {i+1:>2}. Cell {cell_id:>5}: {traffic:>15,.2f}")

# %% [markdown]
# ## 6.6 Geographic Validation: Reference Cells
#
# Three cells with known geographic locations in Milan are used to
# validate that the observed traffic patterns are consistent with
# the expected urban activity at each site:
#
# | CellID | Location                  | Expected pattern                  |
# |--------|---------------------------|-----------------------------------|
# | 5060   | Duomo (city center)       | High sustained traffic            |
# | 4259   | Bocconi University        | Weekday peaks during class hours  |
# | 4456   | Navigli (nightlife area)  | Evening/weekend peaks             |

# %%
# Plot the weekly internet traffic profiles for three reference cells in Milan to validate that the observed patterns align with expected urban activity. 
# Each cell is expected to exhibit distinct traffic patterns based on its location and typical usage.
reference_cells = {
    5060: 'Duomo (City Center)',
    4259: 'Bocconi (University)',
    4456: 'Navigli (Nightlife)'
}

fig, ax = plt.subplots(figsize=(fig_width * 2, fig_height * 1.5))


for cell_id, label in reference_cells.items():
    cell_data = df[df['CellID'] == cell_id].copy()
    cell_data['idx'] = cell_data['hour'] + (cell_data['day_of_week'] * 24)
    weekly = cell_data.groupby('idx')['internet'].mean()
    ax.plot(weekly.index, weekly.values, label=label, linewidth=1.5)

ax.set_title('Weekly Internet Traffic Profile — Reference Cells')
ax.set_xlabel('Hour of Week')
ax.set_ylabel('Internet Activity (mean CDR)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12),
          fancybox=True, shadow=True, ncol=3)
ax.set_xticks(np.arange(0, 168, 24))
ax.set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
ax.grid(True, alpha=0.3)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_06_reference_cells_milan.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_06_reference_cells_milan.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 6.7 Weekly Behaviour: SMS, Calls, Internet (Z-score)
#
# Z-score normalization is applied to compare the weekly temporal
# profiles of the three activity types on a common scale.

# %%
# Create a new column 'week_hour' that represents the hour of the week (0-167) for each record. 
# This is calculated by adding the hour of the day to the product of the day of the week and 24. This transformation allows for aggregation and analysis of activity patterns across the entire week.
df['week_hour'] = df['hour'] + (df['day_of_week'] * 24)

city_profile = df.groupby('week_hour')[['smsin', 'smsout', 'callin', 'callout', 'internet']].mean()
city_profile['SMS'] = city_profile['smsin'] + city_profile['smsout']
city_profile['Calls'] = city_profile['callin'] + city_profile['callout']
city_profile['Internet'] = city_profile['internet']

activity_types = ['SMS', 'Calls', 'Internet']
city_z = (city_profile[activity_types] - city_profile[activity_types].mean()) / city_profile[activity_types].std()

fig, axs = plt.subplots(len(activity_types), sharex=True, sharey=True,
                         figsize=(fig_width * 2, fig_height * 3))
# Plot the Z-score normalized weekly profiles for SMS, Calls, and Internet activity. Each subplot represents one activity type, allowing for direct comparison of their temporal patterns across the week.
for i, activity in enumerate(activity_types):
    axs[i].plot(city_z.index, city_z[activity], label=activity, linewidth=1.2)
    axs[i].legend(loc='upper right')
    axs[i].grid(True, alpha=0.2)

axs[-1].set_xlabel('Hour of Week')
axs[-1].set_xticks(np.arange(0, 168, 24))
axs[-1].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
fig.text(0.02, 0.5, 'Z-score (normalized activity)', rotation='vertical', va='center')
fig.suptitle('Weekly Behaviour: SMS, Calls, Internet (Z-score Normalized)', y=1.01)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_07_behaviour_zscore.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_07_behaviour_zscore.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 6.8 Correlation Matrix

# %%
# Compute the correlation matrix for the activity variables (SMS, Calls, Internet) to understand the relationships between them.
corr_matrix = df[ACTIVITY_COLS].corr()

fig, ax = plt.subplots(figsize=(fig_width * 1.2, fig_width * 1.0))
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm',
            center=0, linewidths=1, ax=ax, vmin=-1, vmax=1, square=True)
ax.set_title('Correlation Matrix: Activity Variables')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_08_correlation_matrix.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_08_correlation_matrix.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 6.9 Time Series of the Highest-Traffic Cell

# %%
# Identify the cell with the highest cumulative internet traffic and plot its time series to visualize its activity over the entire dataset period. 
# This provides insight into the behavior of the most active cell in the network.
top_cell_id = top_cells.index[0]
cell_ts = df[df['CellID'] == top_cell_id].sort_values('datetime')

fig, ax = plt.subplots(figsize=(fig_width * 2.5, fig_height * 1.2))
ax.plot(cell_ts['datetime'], cell_ts['internet'], linewidth=0.4, color='steelblue', alpha=0.8)
ax.set_title(f'Internet Traffic Time Series — Cell {top_cell_id} (Highest Cumulative Traffic)')
ax.set_xlabel('Date')
ax.set_ylabel('Internet Activity (CDR)')
ax.grid(True, alpha=0.3)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_09_time_series_top_cell.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_09_time_series_top_cell.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# # 7. Summary

# %%
# Print a summary of the exploratory data analysis, including dataset overview, target variable statistics, temporal patterns, geographic validation, highest-traffic cell information, and output files generated. 
# This summary provides a concise overview of the findings and results from the EDA phase.
print(f"""
{'='*60}
EXPLORATORY DATA ANALYSIS — SUMMARY
{'='*60}

1. DATASET OVERVIEW
   Raw records:             {total_raw:,}
   Aggregated records:      {len(df):,}
   Reduction:               {100 * (1 - len(df) / total_raw):.1f}%
   Temporal coverage:       {df['datetime'].min().strftime('%Y-%m-%d')} to {df['datetime'].max().strftime('%Y-%m-%d')}
   Grid cells:              {df['CellID'].nunique():,}
   Temporal resolution:     10 minutes (144 intervals per day)

2. TARGET VARIABLE (Internet Traffic)
   Mean:                    {df['internet'].mean():.4f}
   Median:                  {df['internet'].median():.4f}
   Missing values:          {df['internet'].isnull().sum():,} ({df['internet'].isnull().mean()*100:.1f}%)
   Distribution:            Heavily right-skewed

3. TEMPORAL PATTERNS
   - Diurnal cycle with minimum activity between 04:00-06:00
     and peak activity between 18:00-22:00
   - Reduced traffic on weekends compared to weekdays
   - Consistent weekly seasonality across SMS, calls, and internet

4. GEOGRAPHIC VALIDATION
   - Duomo (5060):   sustained high traffic throughout the week
   - Bocconi (4259): weekday peaks aligned with academic schedule
   - Navigli (4456): evening and weekend peaks consistent with
                     nightlife activity

5. HIGHEST-TRAFFIC CELL: {top_cell_id}
   Cumulative traffic: {top_cells.iloc[0]:,.2f}

6. OUTPUT FILES
   - 9 figures exported (PNG + PDF)
   - Consolidated dataset and top 100 cells list (see Section 8)
""")

# %% [markdown]
# # 8. Export Consolidated Data

# %%
# Export the consolidated dataset to a Parquet file for efficient storage and retrieval.
cols_to_save = ['CellID', 'datetime', 'smsin', 'smsout', 'callin', 'callout',
                'internet', 'date', 'hour', 'minute', 'day_of_week',
                'day_name', 'is_weekend']

output_path = os.path.join(PROCESSED_DATA_DIR, 'milan_consolidated.parquet')
df[cols_to_save].to_parquet(output_path, index=False)
print(f"Consolidated dataset saved: {output_path}")
print(f"File size: {os.path.getsize(output_path) / 1e6:.1f} MB")

top_cells_df = top_cells.head(100).reset_index()
top_cells_df.columns = ['CellID', 'total_internet_traffic']
top_cells_path = os.path.join(PROCESSED_DATA_DIR, 'top_100_cells.csv')
top_cells_df.to_csv(top_cells_path, index=False)
print(f"Top 100 cells saved: {top_cells_path}")

print(f"\nPhase 1 completed.")

