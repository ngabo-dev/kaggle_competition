"""
Training utilities for time series forecasting models.
"""

import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
    TensorBoard, CSVLogger, Callback
)
from tensorflow.keras.optimizers import Adam, RMSprop, SGD
import numpy as np
import os
import json
from datetime import datetime


class RMSECallback(Callback):
    """
    Custom callback to compute RMSE during training.
    """

    def __init__(self, validation_data):
        super().__init__()
        self.validation_data = validation_data
        self.rmse_scores = []

    def on_epoch_end(self, epoch, logs=None):
        X_val, y_val = self.validation_data
        y_pred = self.model.predict(X_val, verbose=0)
        rmse = np.sqrt(np.mean((y_val - y_pred.flatten())**2))
        self.rmse_scores.append(rmse)
        print(f" - val_rmse: {rmse:.4f}")


def get_callbacks(model_name, save_path, patience=10, monitor='val_loss'):
    """
    Get standard training callbacks.

    Parameters:
    -----------
    model_name : str
        Name of the model for saving
    save_path : str
        Path to save model checkpoints
    patience : int
        Patience for early stopping
    monitor : str
        Metric to monitor

    Returns:
    --------
    list
        List of callbacks
    """
    os.makedirs(save_path, exist_ok=True)

    callbacks = [
        # Early stopping
        EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),

        # Learning rate reduction
        ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=patience//2,
            min_lr=1e-6,
            verbose=1
        ),

        # Model checkpointing
        ModelCheckpoint(
            filepath=os.path.join(save_path, f'{model_name}_best.h5'),
            monitor=monitor,
            save_best_only=True,
            verbose=1
        ),

        # CSV logger
        CSVLogger(
            os.path.join(save_path, f'{model_name}_training.log'),
            separator=',',
            append=False
        )
    ]

    return callbacks


def get_optimizer(optimizer_name, learning_rate=0.001, **kwargs):
    """
    Get optimizer by name.

    Parameters:
    -----------
    optimizer_name : str
        Name of optimizer ('adam', 'rmsprop', 'sgd')
    learning_rate : float
        Learning rate
    **kwargs
        Additional optimizer parameters

    Returns:
    --------
    tf.keras.optimizers.Optimizer
        Configured optimizer
    """
    optimizers = {
        'adam': Adam,
        'rmsprop': RMSprop,
        'sgd': SGD
    }

    if optimizer_name not in optimizers:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    return optimizers[optimizer_name](learning_rate=learning_rate, **kwargs)


def train_model(model, X_train, y_train, X_val, y_val,
                epochs=100, batch_size=32, optimizer='adam',
                learning_rate=0.001, model_name='model',
                save_path='models/saved_models'):
    """
    Train a model with standard configuration.

    Parameters:
    -----------
    model : tf.keras.Model
        Model to train
    X_train, y_train : np.array
        Training data
    X_val, y_val : np.array
        Validation data
    epochs : int
        Maximum number of epochs
    batch_size : int
        Batch size
    optimizer : str
        Optimizer name
    learning_rate : float
        Learning rate
    model_name : str
        Name for saving model
    save_path : str
        Path to save models

    Returns:
    --------
    dict
        Training history and metadata
    """
    # Set optimizer
    opt = get_optimizer(optimizer, learning_rate)
    model.compile(optimizer=opt, loss='mse', metrics=['mae'])

    # Get callbacks
    callbacks = get_callbacks(model_name, save_path)

    # Add RMSE callback
    rmse_callback = RMSECallback((X_val, y_val))
    callbacks.append(rmse_callback)

    # Train model
    print(f"Training {model_name}...")
    print(f"Optimizer: {optimizer}, Learning rate: {learning_rate}")
    print(f"Batch size: {batch_size}, Epochs: {epochs}")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Collect training metadata
    training_info = {
        'model_name': model_name,
        'optimizer': optimizer,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'epochs_trained': len(history.history['loss']),
        'final_loss': history.history['loss'][-1],
        'final_val_loss': history.history['val_loss'][-1],
        'final_rmse': rmse_callback.rmse_scores[-1] if rmse_callback.rmse_scores else None,
        'training_time': None,  # Could be added with timing
        'timestamp': datetime.now().isoformat()
    }

    return {
        'history': history.history,
        'model': model,
        'training_info': training_info,
        'callbacks': callbacks
    }


def save_training_results(results, save_path):
    """
    Save training results to disk.

    Parameters:
    -----------
    results : dict
        Training results from train_model
    save_path : str
        Path to save results
    """
    os.makedirs(save_path, exist_ok=True)

    # Save training info
    with open(os.path.join(save_path, 'training_info.json'), 'w') as f:
        json.dump(results['training_info'], f, indent=2)

    # Save history
    with open(os.path.join(save_path, 'training_history.json'), 'w') as f:
        json.dump(results['history'], f, indent=2)


def load_model_weights(model, weights_path):
    """
    Load model weights from file.

    Parameters:
    -----------
    model : tf.keras.Model
        Model to load weights into
    weights_path : str
        Path to weights file

    Returns:
    --------
    tf.keras.Model
        Model with loaded weights
    """
    model.load_weights(weights_path)
    return model


def create_experiment_config(model_type, model_params, training_params):
    """
    Create experiment configuration dictionary.

    Parameters:
    -----------
    model_type : str
        Type of model
    model_params : dict
        Model hyperparameters
    training_params : dict
        Training hyperparameters

    Returns:
    --------
    dict
        Experiment configuration
    """
    config = {
        'model_type': model_type,
        'model_params': model_params,
        'training_params': training_params,
        'timestamp': datetime.now().isoformat(),
        'experiment_id': f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    }

    return config


def log_experiment(config, results, log_path='results/experiment_logs'):
    """
    Log experiment results.

    Parameters:
    -----------
    config : dict
        Experiment configuration
    results : dict
        Training results
    log_path : str
        Path to log directory
    """
    os.makedirs(log_path, exist_ok=True)

    experiment_log = {
        **config,
        'results': results['training_info']
    }

    log_file = os.path.join(log_path, f"{config['experiment_id']}.json")

    with open(log_file, 'w') as f:
        json.dump(experiment_log, f, indent=2)

    print(f"Experiment logged to: {log_file}")


def grid_search_experiments(model_configs, training_configs, X_train, y_train, X_val, y_val):
    """
    Perform grid search over model and training configurations.

    Parameters:
    -----------
    model_configs : list
        List of model configurations
    training_configs : list
        List of training configurations
    X_train, y_train, X_val, y_val : np.array
        Training and validation data

    Returns:
    --------
    list
        List of experiment results
    """
    from src.model_architectures import create_model

    results = []

    for model_config in model_configs:
        for train_config in training_configs:
            print(f"\nRunning experiment: {model_config} + {train_config}")

            # Create model
            model = create_model(**model_config)

            # Train model
            training_result = train_model(
                model, X_train, y_train, X_val, y_val,
                **train_config
            )

            # Create experiment config
            experiment_config = create_experiment_config(
                model_config['model_type'],
                model_config,
                train_config
            )

            # Log experiment
            log_experiment(experiment_config, training_result)

            results.append({
                'config': experiment_config,
                'results': training_result
            })

    return results