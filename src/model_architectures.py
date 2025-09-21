"""
Model architectures for time series forecasting.
"""
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Bidirectional, GRU,
    Input, Concatenate, Attention, LayerNormalization,
    Conv1D, MaxPooling1D, Flatten, Softmax, multiply, GlobalAveragePooling1D
)
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np


def create_basic_lstm(input_shape, units=64, dropout_rate=0.2):
    """
    Create a basic LSTM model.

    Parameters:
    -----------
    input_shape : tuple
        Shape of input sequences (seq_length, n_features)
    units : int
        Number of LSTM units
    dropout_rate : float
        Dropout rate

    Returns:
    --------
    tf.keras.Model
        Compiled LSTM model
    """
    model = Sequential([
        LSTM(units, activation='relu', input_shape=input_shape),
        Dropout(dropout_rate),
        Dense(1)
    ])

    model.compile(optimizer=Adam(), loss='mse', metrics=['mae'])
    return model


def create_deep_lstm(input_shape, layers_config=[64, 32], dropout_rate=0.2):
    """
    Create a deep LSTM model with multiple layers.

    Parameters:
    -----------
    input_shape : tuple
        Shape of input sequences
    layers_config : list
        List of units for each LSTM layer
    dropout_rate : float
        Dropout rate

    Returns:
    --------
    tf.keras.Model
        Compiled deep LSTM model
    """
    model = Sequential()

    # First LSTM layer
    model.add(LSTM(layers_config[0], activation='relu', input_shape=input_shape, return_sequences=True))
    model.add(Dropout(dropout_rate))

    # Additional LSTM layers
    for units in layers_config[1:-1]:
        model.add(LSTM(units, activation='relu', return_sequences=True))
        model.add(Dropout(dropout_rate))

    # Last LSTM layer
    model.add(LSTM(layers_config[-1], activation='relu'))
    model.add(Dropout(dropout_rate))

    model.add(Dense(1))

    model.compile(optimizer=Adam(), loss='mse', metrics=['mae'])
    return model


def create_bidirectional_lstm(input_shape, units=64, dropout_rate=0.2):
    """
    Create a bidirectional LSTM model.

    Parameters:
    -----------
    input_shape : tuple
        Shape of input sequences
    units : int
        Number of LSTM units per direction
    dropout_rate : float
        Dropout rate

    Returns:
    --------
    tf.keras.Model
        Compiled bidirectional LSTM model
    """
    model = Sequential([
        Bidirectional(LSTM(units, activation='relu'), input_shape=input_shape),
        Dropout(dropout_rate),
        Dense(1)
    ])

    model.compile(optimizer=Adam(), loss='mse', metrics=['mae'])
    return model


def create_attention_lstm(input_shape, lstm_units=64, dropout_rate=0.2):
    """
    Create an LSTM model with attention mechanism.

    Parameters:
    -----------
    input_shape : tuple
        Shape of input sequences
    lstm_units : int
        Number of LSTM units
    dropout_rate : float
        Dropout rate

    Returns:
    --------
    tf.keras.Model
        Compiled attention LSTM model
    """
    from tensorflow.keras.layers import Softmax, Multiply, GlobalAveragePooling1D

    inputs = Input(shape=input_shape)

    # LSTM layer
    lstm_out = LSTM(lstm_units, return_sequences=True)(inputs)
    lstm_out = Dropout(dropout_rate)(lstm_out)

    # Attention mechanism
    # Compute attention scores
    attention_scores = Dense(1)(lstm_out)  # (batch, seq_len, 1)

    # Apply softmax to get attention weights
    attention_weights = Softmax(axis=1)(attention_scores)  # (batch, seq_len, 1)

    # Apply attention weights to LSTM output
    weighted_lstm = Multiply()([attention_weights, lstm_out])  # (batch, seq_len, lstm_units)
    
    # Sum across time dimension to get context vector
    context = GlobalAveragePooling1D()(weighted_lstm)  # (batch, lstm_units)

    # Output layer
    outputs = Dense(1)(context)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=Adam(), loss='mse', metrics=['mae'])

    return model


def create_gru_model(input_shape, units=64, dropout_rate=0.2):
    """
    Create a GRU model.

    Parameters:
    -----------
    input_shape : tuple
        Shape of input sequences
    units : int
        Number of GRU units
    dropout_rate : float
        Dropout rate

    Returns:
    --------
    tf.keras.Model
        Compiled GRU model
    """
    model = Sequential([
        GRU(units, activation='relu', input_shape=input_shape),
        Dropout(dropout_rate),
        Dense(1)
    ])

    model.compile(optimizer=Adam(), loss='mse', metrics=['mae'])
    return model


def create_cnn_lstm(input_shape, lstm_units=64, conv_filters=32, kernel_size=3, dropout_rate=0.2):
    """
    Create a CNN-LSTM hybrid model.

    Parameters:
    -----------
    input_shape : tuple
        Shape of input sequences
    lstm_units : int
        Number of LSTM units
    conv_filters : int
        Number of convolution filters
    kernel_size : int
        Convolution kernel size
    dropout_rate : float
        Dropout rate

    Returns:
    --------
    tf.keras.Model
        Compiled CNN-LSTM model
    """
    model = Sequential([
        Conv1D(filters=conv_filters, kernel_size=kernel_size, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        LSTM(lstm_units, activation='relu'),
        Dropout(dropout_rate),
        Dense(1)
    ])

    model.compile(optimizer=Adam(), loss='mse', metrics=['mae'])
    return model


def create_model(model_type, input_shape, **kwargs):
    """
    Factory function to create different model types.

    Parameters:
    -----------
    model_type : str
        Type of model ('basic_lstm', 'deep_lstm', 'bidirectional_lstm',
                      'attention_lstm', 'gru', 'cnn_lstm')
    input_shape : tuple
        Shape of input sequences
    **kwargs
        Model-specific parameters

    Returns:
    --------
    tf.keras.Model
        Compiled model
    """
    models = {
        'basic_lstm': create_basic_lstm,
        'deep_lstm': create_deep_lstm,
        'bidirectional_lstm': create_bidirectional_lstm,
        'attention_lstm': create_attention_lstm,
        'gru': create_gru_model,
        'cnn_lstm': create_cnn_lstm
    }

    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}")

    return models[model_type](input_shape, **kwargs)


def get_model_summary(model):
    """
    Get model summary as string.

    Parameters:
    -----------
    model : tf.keras.Model
        Keras model

    Returns:
    --------
    str
        Model summary
    """
    from io import StringIO
    import sys

    old_stdout = sys.stdout
    sys.stdout = buffer = StringIO()

    model.summary()

    sys.stdout = old_stdout
    return buffer.getvalue()


def count_parameters(model):
    """
    Count total and trainable parameters in a model.

    Parameters:
    -----------
    model : tf.keras.Model
        Keras model

    Returns:
    --------
    dict
        Dictionary with parameter counts
    """
    total_params = model.count_params()
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])

    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params
    }