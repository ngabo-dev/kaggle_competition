# Beijing Air Quality PM2.5 Forecasting

## Project Overview

This project implements a comprehensive time series forecasting solution for predicting PM2.5 concentrations in Beijing using advanced RNN/LSTM architectures. The goal is to achieve an RMSE below 4000 on the Kaggle competition leaderboard.

## Dataset

The dataset contains hourly air quality measurements from Beijing, including:
- PM2.5 concentrations (target variable)
- Weather variables (temperature, pressure, humidity, wind speed, etc.)
- Time-based features

## Project Structure

```
├── data/
│   ├── raw/                 # Raw dataset files
│   └── processed/           # Preprocessed data
├── notebooks/               # Jupyter notebooks for analysis
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_development.ipynb
│   └── 04_final_predictions.ipynb
├── src/                     # Source code modules
│   ├── data_preprocessing.py
│   ├── model_architectures.py
│   ├── training_utils.py
│   └── evaluation_metrics.py
├── models/                  # Saved model files
├── results/                 # Experiment results and visualizations
├── report/                  # Technical report
└── requirements.txt         # Python dependencies
```

## Installation

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Data Exploration**: Run `notebooks/01_data_exploration.ipynb` to understand the dataset
2. **Preprocessing**: Execute `notebooks/02_preprocessing.ipynb` for data preparation
3. **Model Development**: Use `notebooks/03_model_development.ipynb` to train models
4. **Final Predictions**: Run `notebooks/04_final_predictions.ipynb` for Kaggle submission

## Key Features

- Multiple RNN/LSTM architectures (Basic, Deep, Bidirectional, Attention-based)
- Comprehensive feature engineering
- Systematic hyperparameter tuning (15+ experiments)
- Advanced preprocessing with sliding windows
- Detailed performance analysis and visualizations

## Results

- Target RMSE: < 4000
- Multiple model architectures compared
- Comprehensive experiment tracking

## Report

See `report/Time_Series_Forecasting_Report.md` for detailed technical documentation.

## Authors

Machine Learning Techniques I Course Project