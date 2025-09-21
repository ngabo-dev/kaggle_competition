"""
Evaluation metrics for time series forecasting.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def rmse(y_true, y_pred):
    """
    Calculate Root Mean Square Error.

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values

    Returns:
    --------
    float
        RMSE value
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae(y_true, y_pred):
    """
    Calculate Mean Absolute Error.

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values

    Returns:
    --------
    float
        MAE value
    """
    return mean_absolute_error(y_true, y_pred)


def mape(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error.

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values

    Returns:
    --------
    float
        MAPE value (in percentage)
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def r2(y_true, y_pred):
    """
    Calculate R-squared score.

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values

    Returns:
    --------
    float
        R-squared value
    """
    return r2_score(y_true, y_pred)


def calculate_all_metrics(y_true, y_pred):
    """
    Calculate all evaluation metrics.

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values

    Returns:
    --------
    dict
        Dictionary of all metrics
    """
    metrics = {
        'RMSE': rmse(y_true, y_pred),
        'MAE': mae(y_true, y_pred),
        'R2': r2(y_true, y_pred)
    }

    # MAPE only if no zero values
    if np.all(y_true != 0):
        metrics['MAPE'] = mape(y_true, y_pred)

    return metrics


def evaluate_model(model, X_test, y_test, scaler_y=None, model_name="Model"):
    """
    Evaluate a trained model on test data.

    Parameters:
    -----------
    model : tf.keras.Model
        Trained model
    X_test : np.array
        Test features
    y_test : np.array
        Test targets
    scaler_y : sklearn scaler, optional
        Target scaler for inverse transformation
    model_name : str
        Name of the model

    Returns:
    --------
    dict
        Evaluation results
    """
    # Make predictions
    y_pred = model.predict(X_test, verbose=0).flatten()

    # Inverse transform if scaler provided
    if scaler_y:
        y_test_orig = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
        y_pred_orig = scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
    else:
        y_test_orig = y_test
        y_pred_orig = y_pred

    # Calculate metrics
    metrics = calculate_all_metrics(y_test_orig, y_pred_orig)

    # Add predictions
    results = {
        'model_name': model_name,
        'metrics': metrics,
        'predictions': {
            'y_true': y_test_orig,
            'y_pred': y_pred_orig
        }
    }

    print(f"\n{model_name} Evaluation Results:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    return results


def plot_predictions(y_true, y_pred, title="Predictions vs Actual", save_path=None):
    """
    Plot predictions vs actual values.

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    title : str
        Plot title
    save_path : str, optional
        Path to save plot
    """
    plt.figure(figsize=(12, 6))

    # Plot first 500 points for clarity
    n_points = min(500, len(y_true))
    plt.plot(y_true[:n_points], label='Actual', alpha=0.7)
    plt.plot(y_pred[:n_points], label='Predicted', alpha=0.7)

    plt.title(title)
    plt.xlabel('Time Steps')
    plt.ylabel('PM2.5 Concentration')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_residuals(y_true, y_pred, title="Residual Plot", save_path=None):
    """
    Plot residuals (errors).

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    title : str
        Plot title
    save_path : str, optional
        Path to save plot
    """
    residuals = y_true - y_pred

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Residuals over time
    ax1.plot(residuals, alpha=0.7)
    ax1.set_title(f'{title} - Residuals Over Time')
    ax1.set_xlabel('Time Steps')
    ax1.set_ylabel('Residuals')
    ax1.grid(True, alpha=0.3)

    # Residual distribution
    ax2.hist(residuals, bins=50, alpha=0.7, edgecolor='black')
    ax2.set_title(f'{title} - Residual Distribution')
    ax2.set_xlabel('Residual Value')
    ax2.set_ylabel('Frequency')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_error_analysis(y_true, y_pred, save_path=None):
    """
    Comprehensive error analysis plots.

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    save_path : str, optional
        Path to save plots
    """
    residuals = y_true - y_pred

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Q-Q plot
    stats.probplot(residuals, dist="norm", plot=axes[0, 0])
    axes[0, 0].set_title('Q-Q Plot of Residuals')

    # Residuals vs Fitted
    axes[0, 1].scatter(y_pred, residuals, alpha=0.5)
    axes[0, 1].set_xlabel('Predicted Values')
    axes[0, 1].set_ylabel('Residuals')
    axes[0, 1].set_title('Residuals vs Predicted')
    axes[0, 1].axhline(y=0, color='r', linestyle='--')

    # Absolute residuals vs True values
    axes[1, 0].scatter(y_true, np.abs(residuals), alpha=0.5)
    axes[1, 0].set_xlabel('True Values')
    axes[1, 0].set_ylabel('Absolute Residuals')
    axes[1, 0].set_title('Absolute Residuals vs True Values')

    # Error percentage distribution
    error_percent = (residuals / y_true) * 100
    axes[1, 1].hist(error_percent, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 1].set_xlabel('Error Percentage')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Error Percentage Distribution')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_evaluation_report(results_list, save_path=None):
    """
    Create a comprehensive evaluation report.

    Parameters:
    -----------
    results_list : list
        List of evaluation results from different models
    save_path : str, optional
        Path to save report

    Returns:
    --------
    pd.DataFrame
        Summary dataframe
    """
    summary_data = []

    for result in results_list:
        row = {
            'Model': result['model_name'],
            'RMSE': result['metrics']['RMSE'],
            'MAE': result['metrics']['MAE'],
            'R2': result['metrics']['R2']
        }
        if 'MAPE' in result['metrics']:
            row['MAPE'] = result['metrics']['MAPE']

        summary_data.append(row)

    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.sort_values('RMSE')

    if save_path:
        summary_df.to_csv(save_path, index=False)

    return summary_df


def plot_model_comparison(results_list, metric='RMSE', save_path=None):
    """
    Plot comparison of models by a specific metric.

    Parameters:
    -----------
    results_list : list
        List of evaluation results
    metric : str
        Metric to compare ('RMSE', 'MAE', 'R2')
    save_path : str, optional
        Path to save plot
    """
    model_names = [r['model_name'] for r in results_list]
    metric_values = [r['metrics'][metric] for r in results_list]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(model_names, metric_values)

    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.4f}', ha='center', va='bottom')

    plt.title(f'Model Comparison - {metric}')
    plt.xlabel('Model')
    plt.ylabel(metric)
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def calculate_forecast_accuracy(y_true, y_pred, tolerance=0.1):
    """
    Calculate forecast accuracy within tolerance.

    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    tolerance : float
        Tolerance for accuracy (e.g., 0.1 = 10%)

    Returns:
    --------
    float
        Accuracy percentage
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    accuracy = np.mean(np.abs((y_true - y_pred) / y_true) <= tolerance) * 100
    return accuracy