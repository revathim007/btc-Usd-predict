import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler


# -----------------------------
# Paths / MLflow setup
# -----------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
MLRUNS_DIR = BASE_DIR / "mlruns"
DATA_PATH = BASE_DIR / "data" / "processed" / "btcusd_processed.csv"

mlflow.set_tracking_uri(f"file:///{MLRUNS_DIR.as_posix()}")


# -----------------------------
# Helpers
# -----------------------------
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed file not found: {DATA_PATH}\nRun ingestion/preprocessing first."
        )

    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)

    features = ["Close", "MA7", "MA21", "Daily_Return", "Volume"]
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in processed data: {missing_cols}")

    df = df[features].dropna().copy()

    if len(df) < 100:
        raise ValueError("Not enough cleaned rows in processed file for prediction.")

    return df


def prepare_test_sequences(df, window_size=60):
    features = ["Close", "MA7", "MA21", "Daily_Return", "Volume"]

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[features])

    X, actual_close = [], []
    dates = []

    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i - window_size:i])
        actual_close.append(df["Close"].iloc[i])
        dates.append(df.index[i])

    X = np.array(X)
    actual_close = np.array(actual_close)

    if len(X) == 0:
        raise ValueError("No prediction sequences created. Check dataset length.")

    return X, actual_close, dates, scaler


def get_latest_run_model_uri(experiment_name="BTCUSD_Forecasting"):
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found in MLflow.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"]
    )

    if runs.empty:
        raise ValueError(f"No runs found in experiment '{experiment_name}'.")

    latest_run_id = runs.iloc[0]["run_id"]
    model_uri = f"runs:/{latest_run_id}/model"
    return model_uri, latest_run_id


def inverse_close_only(pred_scaled, scaler):
    """
    Reverse scaling only for Close column by padding remaining feature columns with zeros.
    """
    padded = np.zeros((len(pred_scaled), 5))
    padded[:, 0] = pred_scaled.reshape(-1)
    inv = scaler.inverse_transform(padded)
    return inv[:, 0]


def plot_predictions(dates, actual, predicted):
    plt.figure(figsize=(14, 7))
    plt.plot(dates, actual, label="Actual Close")
    plt.plot(dates, predicted, label="Predicted Close")
    plt.title("BTCUSD Actual vs Predicted Close")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def predict_latest_run(window_size=60, experiment_name="BTCUSD_Forecasting"):
    df = load_data()

    # use a recent slice for cleaner prediction view
    df = df.tail(500)

    X, actual_close, dates, scaler = prepare_test_sequences(df, window_size=window_size)

    model_uri, run_id = get_latest_run_model_uri(experiment_name=experiment_name)
    print(f"Loading model from run: {run_id}")
    print(f"Model URI: {model_uri}")

    model = mlflow.tensorflow.load_model(model_uri)

    pred_scaled = model.predict(X, verbose=0)
    predicted_close = inverse_close_only(pred_scaled, scaler)

    results = pd.DataFrame({
        "Date": dates,
        "Actual_Close": actual_close,
        "Predicted_Close": predicted_close
    })

    print("\nLast 10 predictions:\n")
    print(results.tail(10))

    plot_predictions(dates, actual_close, predicted_close)

    return results


if __name__ == "__main__":
    try:
        predict_latest_run(window_size=60, experiment_name="BTCUSD_Forecasting")
    except Exception as e:
        print(f"Prediction failed: {e}")