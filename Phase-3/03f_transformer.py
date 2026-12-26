
# =============================================================================
# Phase 3e: Transformer Model
# =============================================================================
# Project: Traffic Prediction and Congestion Anticipation in Cellular
#          Networks Using Deep Learning: A Case Study with Real-World
#          Data from Milan
#
# Author:  Álvaro Manuel Rubio Ruciero
# Date:    November 2026
#
# Description:
#   Implements a Transformer-based model for single-step traffic
#   prediction. Unlike recurrent models (LSTM, GRU) that process
#   sequences step by step, the Transformer uses a self-attention
#   mechanism that allows each timestep to directly attend to any
#   other timestep in the input window. This enables:
#   - Parallel processing of the entire sequence (faster training)
#   - Direct long-range dependency modeling without vanishing gradients
#   - Learnable attention weights that reveal which past timesteps
#     are most relevant for the prediction
#
#   The architecture uses a lightweight encoder-only Transformer
#   suitable for the dataset size, with positional encoding to
#   inject temporal order information.
#
#
# Input:
#   - data/processed/cell_5161_train.npz
#   - data/processed/cell_5161_val.npz
#   - data/processed/cell_5161_test.npz
#   - data/processed/cell_5161_scalers.pkl
#
# Output:
#   - models/transformer_model.keras
#   - models/transformer_results.pkl
#   - models/transformer_history.pkl
#   - results/figures/fig_24_transformer_training.png
#   - results/figures/fig_25_transformer_predictions.png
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
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' # This suppresses TensorFlow warnings about AVX/FMA instructions not being used, which are not relevant for this analysis.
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
print(f"MODEL: TRANSFORMER (Self-Attention)")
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
# # 3. Custom Transformer Components
#
# The Transformer requires custom layers not available as standard
# Keras layers. We implement:
#
# 1. PositionalEncoding: Adds sinusoidal position information so the
#    model knows the temporal order of inputs (since self-attention
#    is permutation-invariant by default).
#
# 2. TransformerBlock: A single Transformer encoder block containing
#    multi-head self-attention + feed-forward network + layer
#    normalization + residual connections.

# %%
class PositionalEncoding(layers.Layer):
    """
    Sinusoidal positional encoding for Transformer models.

    Adds position-dependent signals to the input embeddings so the
    model can distinguish between different timestep positions.
    Uses the standard sinusoidal encoding from Vaswani et al. (2017).
    """

    def __init__(self, max_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model

        # Precompute positional encoding matrix
        position = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term[:d_model // 2])

        self.pe = tf.constant(pe[np.newaxis, :, :], dtype=tf.float32)

    def call(self, x):
        return x + self.pe[:, :tf.shape(x)[1], :]

    def get_config(self):
        config = super().get_config()
        config.update({
            'max_len': self.max_len,
            'd_model': self.d_model,
        })
        return config


class TransformerBlock(layers.Layer):
    """
    Single Transformer encoder block.

    Components:
    1. Multi-Head Self-Attention: allows each timestep to attend
       to all other timesteps, learning which past values are most
       relevant for the current prediction.
    2. Feed-Forward Network: two dense layers that process each
       position independently.
    3. Layer Normalization + Residual Connections: stabilize training
       and enable gradient flow.
    4. Dropout: regularization to prevent overfitting.
    """

    def __init__(self, d_model, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads
        )
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation='relu'),
            layers.Dense(d_model),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)

    def call(self, x, training=False):
        # Multi-Head Self-Attention with residual connection
        attn_output = self.attention(x, x, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        x = self.layernorm1(x + attn_output)

        # Feed-Forward Network with residual connection
        ffn_output = self.ffn(x)
        ffn_output = self.dropout2(ffn_output, training=training)
        x = self.layernorm2(x + ffn_output)

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'ff_dim': self.ff_dim,
            'dropout_rate': self.dropout_rate,
        })
        return config


# %% [markdown]
# # 4. Model Architecture
#
# The architecture is a lightweight encoder-only Transformer designed
# for the dataset size (~6,000 training samples). Key design choices:
#
# - d_model=64: Small embedding dimension to prevent overfitting
# - 4 attention heads: Each head can learn different temporal patterns
# - 2 Transformer blocks: Sufficient depth for the task complexity
# - GlobalAveragePooling: Aggregates the full sequence representation
#   into a fixed-size vector for the regression head

# %%
# Hyperparameters
EPOCHS = 200
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
PATIENCE = 20

# Transformer-specific hyperparameters
D_MODEL = 64          # Embedding dimension
NUM_HEADS = 4         # Number of attention heads
FF_DIM = 128          # Feed-forward network dimension
NUM_BLOCKS = 2        # Number of Transformer blocks
DROPOUT_RATE = 0.1    # Dropout in Transformer blocks

def build_transformer(input_shape, d_model, num_heads, ff_dim,
                       num_blocks, dropout_rate):
    """
    Build a Transformer encoder model for time series forecasting.

    Architecture:
        Input → Dense(d_model) projection → Positional Encoding
        → [TransformerBlock] × num_blocks
        → GlobalAveragePooling1D → Dropout(0.3)
        → Dense(64, ReLU) → Dropout(0.2) → Dense(1)

    Parameters
    ----------
    input_shape : tuple
        Shape of input samples (lookback, n_features).
    d_model : int
        Dimension of the model (embedding size).
    num_heads : int
        Number of attention heads.
    ff_dim : int
        Dimension of the feed-forward network.
    num_blocks : int
        Number of stacked Transformer blocks.
    dropout_rate : float
        Dropout rate within Transformer blocks.

    Returns
    -------
    model : keras.Model
        Compiled Transformer model.
    """
    inputs = layers.Input(shape=input_shape)

    # Project input features to d_model dimensions
    x = layers.Dense(d_model)(inputs)

    # Add positional encoding
    x = PositionalEncoding(max_len=input_shape[0], d_model=d_model)(x)

    # Stack Transformer encoder blocks
    for _ in range(num_blocks):
        x = TransformerBlock(
            d_model=d_model,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout_rate=dropout_rate
        )(x)

    # Aggregate sequence: Global Average Pooling
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)

    # Regression head
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1)(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name='Transformer')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae']
    )
    return model

model = build_transformer(
    input_shape=(LOOKBACK, n_features),
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    ff_dim=FF_DIM,
    num_blocks=NUM_BLOCKS,
    dropout_rate=DROPOUT_RATE
)

model.summary()

n_params = model.count_params()
print(f"\nTotal parameters: {n_params:,}")
print(f"\nTransformer configuration:")
print(f"  d_model:    {D_MODEL}")
print(f"  Heads:      {NUM_HEADS}")
print(f"  FF dim:     {FF_DIM}")
print(f"  Blocks:     {NUM_BLOCKS}")
print(f"  Dropout:    {DROPOUT_RATE}")

# %% [markdown]
# # 5. Training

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
        filepath=os.path.join(MODELS_DIR, 'transformer_model_best.keras'),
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
print(f"\nNote: Transformer processes the entire sequence in parallel")
print(f"      via self-attention. Training speed depends on sequence")
print(f"      length and d_model size.")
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

# Save model with custom objects
model_path = os.path.join(MODELS_DIR, 'transformer_model.keras')
model.save(model_path)
print(f"Model saved: {model_path}")

# Save training history
history_path = os.path.join(MODELS_DIR, 'transformer_history.pkl')
with open(history_path, 'wb') as f:
    pickle.dump(history.history, f)

# %% [markdown]
# # 6. Evaluation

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
print(f"TRANSFORMER — TEST SET RESULTS (Original CDR units)")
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
print(f"FINAL COMPARISON — ALL MODELS")
print(f"{'='*60}")
print(f"{'Model':<20} {'MAE (CDR)':>10} {'RMSE (CDR)':>12} {'R²':>8} {'Params':>10} {'Time (s)':>10}")
print(f"{'-'*70}")

for name, filename in [('Naive Persistence', 'baseline_naive_results.pkl'),
                        ('MLP', 'mlp_results.pkl'),
                        ('LSTM', 'lstm_results.pkl'),
                        ('GRU', 'gru_results.pkl'),
                        ('CNN-LSTM', 'cnn_lstm_results.pkl')]:
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            prev = pickle.load(f)
        m = prev['metrics_original']
        print(f"{name:<20} {m['MAE']:>10.2f} {m['RMSE']:>12.2f} {m['R2']:>8.4f} "
              f"{prev['n_parameters']:>10,} {prev['training_time']:>10.1f}")

print(f"{'Transformer':<20} {metrics['MAE']:>10.2f} {metrics['RMSE']:>12.2f} {metrics['R2']:>8.4f} "
      f"{n_params:>10,} {training_time:>10.1f}")

# Identify best DL model
print(f"\n{'='*60}")
print(f"RANKING (by MAE)")
print(f"{'='*60}")

all_results = []
for name, filename in [('Naive Persistence', 'baseline_naive_results.pkl'),
                        ('MLP', 'mlp_results.pkl'),
                        ('LSTM', 'lstm_results.pkl'),
                        ('GRU', 'gru_results.pkl'),
                        ('CNN-LSTM', 'cnn_lstm_results.pkl')]:
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            prev = pickle.load(f)
        all_results.append((name, prev['metrics_original']['MAE']))

all_results.append(('Transformer', metrics['MAE']))
all_results.sort(key=lambda x: x[1])

for rank, (name, mae) in enumerate(all_results, 1):
    marker = " ← BEST DL" if rank == 2 else " ← BASELINE" if rank == 1 else ""
    print(f"  {rank}. {name:<20} MAE = {mae:.2f} CDR{marker}")

# %% [markdown]
# # 7. Visualizations

# %% [markdown]
# ## 7.1 Training History

# %%
fig, axes = plt.subplots(1, 2, figsize=(fig_width * 2, fig_height * 1.2))

axes[0].plot(history.history['loss'], label='Train', linewidth=1.2)
axes[0].plot(history.history['val_loss'], label='Validation', linewidth=1.2)
axes[0].set_title('Transformer — Training Loss (MSE)')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss (MSE)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['mae'], label='Train', linewidth=1.2)
axes[1].plot(history.history['val_mae'], label='Validation', linewidth=1.2)
axes[1].set_title('Transformer — Training MAE')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('MAE (scaled)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig_24_transformer_training.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_24_transformer_training.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 7.2 Predictions vs Actual

# %%
fig, axes = plt.subplots(2, 1, figsize=(fig_width * 2, fig_height * 2.5),
                          gridspec_kw={'height_ratios': [3, 1]})

n_plot = min(500, len(y_test_original))
x_axis = np.arange(n_plot)

axes[0].plot(x_axis, y_test_original[:n_plot],
             linewidth=0.8, color='steelblue', alpha=0.9, label='Actual')
axes[0].plot(x_axis, y_pred_original[:n_plot],
             linewidth=0.8, color='coral', alpha=0.7, label='Transformer Prediction')
axes[0].set_title(f'Transformer Predictions — Cell {TARGET_CELL} (Test Set)')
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
plt.savefig(os.path.join(FIGURES_DIR, 'fig_25_transformer_predictions.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(FIGURES_DIR, 'fig_25_transformer_predictions.pdf'), dpi=300, bbox_inches='tight')
plt.show()

# %% [markdown]
# # 8. Save Results

# %%
results = {
    'model_name': 'Transformer',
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
        'd_model': D_MODEL,
        'num_heads': NUM_HEADS,
        'ff_dim': FF_DIM,
        'num_blocks': NUM_BLOCKS,
        'dropout_rate': DROPOUT_RATE,
        'architecture': f'Dense({D_MODEL}) → PosEnc → [{NUM_BLOCKS}× TransformerBlock(h={NUM_HEADS},ff={FF_DIM})] → GAP → Drop(0.3) → Dense(64) → Drop(0.2) → Dense(1)',
    }
}

results_path = os.path.join(MODELS_DIR, 'transformer_results.pkl')
with open(results_path, 'wb') as f:
    pickle.dump(results, f)

print(f"\nResults saved: {results_path}")

print(f"\n{'='*60}")
print(f"TRANSFORMER MODEL COMPLETE")
print(f"{'='*60}")
print(f"\nAll 6 models have been trained and evaluated.")
print(f"Next step: Phase 4 — Comprehensive Evaluation (03g_evaluate_all.py)")

