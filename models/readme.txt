================================================================================
MODELS DIRECTORY — README
================================================================================

Project:  Traffic Prediction and Congestion Anticipation in Cellular
          Networks Using Deep Learning: A Case Study with Real-World
          Data from Milan
Author:   Álvaro Rubio
Date:     November 2026

================================================================================
OVERVIEW
================================================================================

This directory contains trained model files, training histories, and
evaluation results for all 6 models. There are 3 types of files:

  .keras     = The trained model (architecture + learned weights)
  _results.pkl  = Evaluation metrics + predictions (for comparison)
  _history.pkl  = Training loss/MAE per epoch (for learning curves)

================================================================================
FILE INVENTORY
================================================================================

----------------------------------------------------------------------
1. NAIVE PERSISTENCE (Baseline)
----------------------------------------------------------------------

  baseline_naive_results.pkl
      Contains: metrics_original (MAE, RMSE, MAPE, R2),
      y_test_original, y_pred_original, training_time, n_parameters.
      No .keras file — Naive has no trainable model.

----------------------------------------------------------------------
2. MLP (Multi-Layer Perceptron)
----------------------------------------------------------------------

  mlp_model.keras
      The trained MLP model. Can be loaded with:
      model = keras.models.load_model('mlp_model.keras')

  mlp_model_best.keras
      Checkpoint saved by ModelCheckpoint callback during training.
      Contains the weights from the epoch with lowest val_loss.
      Identical to mlp_model.keras (which also restores best weights).

  mlp_results.pkl
      Contains: metrics_original, metrics_scaled, y_test_original,
      y_pred_original, y_test_scaled, y_pred_scaled, training_time,
      n_parameters, epochs_trained, best_val_loss, hyperparameters.

  mlp_history.pkl
      Contains: dict with keys 'loss', 'mae', 'val_loss', 'val_mae'.
      One value per epoch. Used to plot training curves (fig_16).

----------------------------------------------------------------------
3. LSTM (Long Short-Term Memory)
----------------------------------------------------------------------

  lstm_model.keras          — Trained LSTM model
  lstm_model_best.keras     — Best checkpoint during training
  lstm_results.pkl          — Metrics + predictions
  lstm_history.pkl          — Training history per epoch

----------------------------------------------------------------------
4. GRU (Gated Recurrent Unit) — BEST DL MODEL
----------------------------------------------------------------------

  gru_model.keras           — Trained GRU model
  gru_model_best.keras      — Best checkpoint during training
  gru_results.pkl           — Metrics + predictions
  gru_history.pkl           — Training history per epoch

----------------------------------------------------------------------
5. CNN-LSTM (Convolutional + LSTM Hybrid)
----------------------------------------------------------------------

  cnn_lstm_model.keras      — Trained CNN-LSTM model
  cnn_lstm_model_best.keras — Best checkpoint during training
  cnn_lstm_results.pkl      — Metrics + predictions
  cnn_lstm_history.pkl      — Training history per epoch

----------------------------------------------------------------------
6. TRANSFORMER (Self-Attention)
----------------------------------------------------------------------

  transformer_model.keras      — Trained Transformer model
  transformer_model_best.keras — Best checkpoint during training
  transformer_results.pkl      — Metrics + predictions
  transformer_history.pkl      — Training history per epoch


================================================================================
FILE TYPES EXPLAINED
================================================================================

.keras files (trained models)
-----------------------------
  What:   Complete model = architecture + learned weights
  Size:   ~300 KB - 1.2 MB each
  Use:    Load to make predictions without retraining

  Example:
    model = keras.models.load_model('gru_model.keras')
    predictions = model.predict(X_new)

  Note:   *_model.keras and *_model_best.keras are typically
          identical because EarlyStopping restores best weights
          before the final save. Both are kept as a safety backup.


_results.pkl files (evaluation results)
----------------------------------------
  What:   Python dictionary saved with pickle
  Use:    Load to access metrics and predictions for comparison

  Contents:
    - model_name          : str ('GRU', 'LSTM', etc.)
    - target_cell         : int (5161)
    - metrics_original    : dict with MAE, RMSE, MAPE, R2 in CDR units
    - metrics_scaled      : dict with MAE, RMSE in [0,1] scaled space
    - y_test_original     : numpy array, actual test values in CDR
    - y_pred_original     : numpy array, predicted values in CDR
    - y_test_scaled       : numpy array, actual test values in [0,1]
    - y_pred_scaled       : numpy array, predicted values in [0,1]
    - training_time       : float, seconds to train
    - n_parameters        : int, total trainable parameters
    - epochs_trained      : int, epochs before early stopping
    - best_val_loss       : float, lowest validation loss achieved
    - hyperparameters     : dict with architecture, batch_size, etc.

  Example:
    with open('gru_results.pkl', 'rb') as f:
        results = pickle.load(f)
    print(results['metrics_original']['MAE'])  # 131.79


_history.pkl files (training curves)
-------------------------------------
  What:   Training history dictionary saved with pickle
  Use:    Load to plot learning curves (loss and MAE per epoch)

  Contents:
    - loss      : list of floats (train loss per epoch)
    - mae       : list of floats (train MAE per epoch)
    - val_loss  : list of floats (validation loss per epoch)
    - val_mae   : list of floats (validation MAE per epoch)