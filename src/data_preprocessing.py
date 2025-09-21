"""
Data preprocessing utilities for air quality forecasting.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os


def load_data(train_path, test_path=None):
    """
    Load training and test data.

    Parameters:
    -----------
    train_path : str
        Path to training CSV file
    test_path : str, optional
        Path to test CSV file

    Returns:
    --------
    tuple
        (train_df, test_df) or train_df if test_path is None
    """
    train_df = pd.read_csv(train_path)

    # Convert datetime
    train_df['datetime'] = pd.to_datetime(train_df['datetime'])
    train_df.set_index('datetime', inplace=True)

    # Drop unnecessary columns
    if 'No' in train_df.columns:
        train_df.drop('No', axis=1, inplace=True)

    if test_path:
        test_df = pd.read_csv(test_path)
        test_df['datetime'] = pd.to_datetime(test_df['datetime'])
        test_df.set_index('datetime', inplace=True)
        if 'No' in test_df.columns:
            test_df.drop('No', axis=1, inplace=True)
        return train_df, test_df

    return train_df


def handle_missing_values(df, strategy='interpolate'):
    """
    Handle missing values in the dataset.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    strategy : str
        Strategy for handling missing values ('interpolate', 'mean', 'ffill')

    Returns:
    --------
    pd.DataFrame
        DataFrame with missing values handled
    """
    df = df.copy()

    # Handle PM2.5 separately with forward/backward fill
    if 'pm2.5' in df.columns:
        df['pm2.5'] = df['pm2.5'].fillna(method='ffill').fillna(method='bfill')

    # Handle other numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if strategy == 'interpolate':
        df[numeric_cols] = df[numeric_cols].interpolate(method='linear')
    elif strategy == 'mean':
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    elif strategy == 'ffill':
        df[numeric_cols] = df[numeric_cols].fillna(method='ffill').fillna(method='bfill')

    # Final fallback
    df = df.fillna(df.mean())

    return df


def create_time_features(df):
    """
    Create time-based features.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with datetime index

    Returns:
    --------
    pd.DataFrame
        DataFrame with additional time features
    """
    df = df.copy()

    # Basic time features
    df['hour'] = df.index.hour
    df['day'] = df.index.day
    df['month'] = df.index.month
    df['year'] = df.index.year
    df['day_of_week'] = df.index.dayofweek
    df['quarter'] = df.index.quarter
    df['is_weekend'] = df.index.dayofweek.isin([5, 6]).astype(int)

    # Cyclical encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)

    return df


def create_rolling_features(df, windows=[3, 6, 12, 24], target_col='pm2.5'):
    """
    Create rolling statistics features.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    windows : list
        List of window sizes in hours
    target_col : str
        Target column name

    Returns:
    --------
    pd.DataFrame
        DataFrame with rolling features
    """
    df = df.copy()

    for window in windows:
        # Rolling stats for target
        df[f'{target_col}_roll_mean_{window}h'] = df[target_col].rolling(window=window).mean()
        df[f'{target_col}_roll_std_{window}h'] = df[target_col].rolling(window=window).std()

        # Rolling means for key weather variables
        weather_cols = ['TEMP', 'PRES', 'DEWP', 'Iws']
        for col in weather_cols:
            if col in df.columns:
                df[f'{col}_roll_mean_{window}h'] = df[col].rolling(window=window).mean()

    return df


def create_lag_features(df, lags=[1, 2, 3, 6, 12, 24], target_col='pm2.5'):
    """
    Create lag features.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    lags : list
        List of lag periods
    target_col : str
        Target column name

    Returns:
    --------
    pd.DataFrame
        DataFrame with lag features
    """
    df = df.copy()

    for lag in lags:
        # Lag for target
        df[f'{target_col}_lag_{lag}h'] = df[target_col].shift(lag)

        # Lags for key weather variables
        weather_cols = ['TEMP', 'PRES', 'DEWP', 'Iws']
        for col in weather_cols:
            if col in df.columns:
                df[f'{col}_lag_{lag}h'] = df[col].shift(lag)

    return df


def create_interaction_features(df):
    """
    Create interaction features between weather variables.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe

    Returns:
    --------
    pd.DataFrame
        DataFrame with interaction features
    """
    df = df.copy()

    if all(col in df.columns for col in ['TEMP', 'DEWP']):
        df['temp_humidity_interaction'] = df['TEMP'] * df['DEWP']

    if all(col in df.columns for col in ['TEMP', 'PRES']):
        df['temp_pressure_interaction'] = df['TEMP'] * df['PRES']

    if all(col in df.columns for col in ['Iws', 'TEMP']):
        df['wind_temp_interaction'] = df['Iws'] * df['TEMP']

    return df


def preprocess_data(train_path, seq_length=24, val_split=0.2, save_path=None):
    """
    Complete preprocessing pipeline.

    Parameters:
    -----------
    train_path : str
        Path to training data
    seq_length : int
        Sequence length for LSTM
    val_split : float
        Validation split ratio
    save_path : str, optional
        Path to save preprocessed data

    Returns:
    --------
    tuple
        (X_train, y_train, X_val, y_val, scalers)
    """
    # Load data
    df = load_data(train_path)

    # Handle missing values
    df = handle_missing_values(df)

    # Create features
    df = create_time_features(df)
    df = create_rolling_features(df)
    df = create_lag_features(df)
    df = create_interaction_features(df)

    # Handle NaNs from rolling/lag operations
    df = df.fillna(method='bfill').fillna(method='ffill')

    # Separate features and target
    target = 'pm2.5'
    features = [col for col in df.columns if col != target]

    X = df[features]
    y = df[target]

    # Scale data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

    # Create sequences
    X_seq, y_seq = create_sequences(X_scaled, y_scaled, seq_length)

    # Train-validation split
    split_idx = int((1 - val_split) * len(X_seq))
    X_train = X_seq[:split_idx]
    y_train = y_seq[:split_idx]
    X_val = X_seq[split_idx:]
    y_val = y_seq[split_idx:]

    # Save if path provided
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        joblib.dump(scaler_X, os.path.join(save_path, 'scaler_X.pkl'))
        joblib.dump(scaler_y, os.path.join(save_path, 'scaler_y.pkl'))
        np.save(os.path.join(save_path, 'X_train.npy'), X_train)
        np.save(os.path.join(save_path, 'y_train.npy'), y_train)
        np.save(os.path.join(save_path, 'X_val.npy'), X_val)
        np.save(os.path.join(save_path, 'y_val.npy'), y_val)

        with open(os.path.join(save_path, 'features.txt'), 'w') as f:
            f.write('\n'.join(features))

    scalers = {'X': scaler_X, 'y': scaler_y}

    return X_train, y_train, X_val, y_val, scalers


def create_sequences(X, y, seq_length):
    """
    Create sequences for LSTM input.

    Parameters:
    -----------
    X : np.array
        Feature array
    y : np.array
        Target array
    seq_length : int
        Sequence length

    Returns:
    --------
    tuple
        (X_sequences, y_sequences)
    """
    X_seq = []
    y_seq = []

    for i in range(len(X) - seq_length):
        X_seq.append(X[i:i+seq_length])
        y_seq.append(y[i+seq_length])

    return np.array(X_seq), np.array(y_seq)


def load_preprocessed_data(data_path):
    """
    Load preprocessed data from disk.

    Parameters:
    -----------
    data_path : str
        Path to preprocessed data directory

    Returns:
    --------
    tuple
        (X_train, y_train, X_val, y_val, scalers, features)
    """
    X_train = np.load(os.path.join(data_path, 'X_train.npy'))
    y_train = np.load(os.path.join(data_path, 'y_train.npy'))
    X_val = np.load(os.path.join(data_path, 'X_val.npy'))
    y_val = np.load(os.path.join(data_path, 'y_val.npy'))

    scaler_X = joblib.load(os.path.join(data_path, 'scaler_X.pkl'))
    scaler_y = joblib.load(os.path.join(data_path, 'scaler_y.pkl'))

    with open(os.path.join(data_path, 'features.txt'), 'r') as f:
        features = f.read().splitlines()

    scalers = {'X': scaler_X, 'y': scaler_y}

    return X_train, y_train, X_val, y_val, scalers, features