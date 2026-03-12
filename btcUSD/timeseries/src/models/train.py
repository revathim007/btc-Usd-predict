import os
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
# import mlflow.tensorflow

# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU, Input
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA


# -----------------------------
# MLflow setup
# -----------------------------
BASE_DIR = Path(__file__).resolve().parents[2]

MLRUNS_DIR = BASE_DIR / "mlruns"
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri(f"file:///{MLRUNS_DIR.as_posix()}")
mlflow.set_experiment("BTCUSD_Forecasting")
# mlflow.tensorflow.autolog()


# -----------------------------
# Common helpers
# -----------------------------
FEATURES = ["Close", "MA7", "MA21", "Daily_Return", "Volume"]


def inverse_close_from_scaled(values, scaler):
    values = np.array(values).reshape(-1, 1)

    dummy = np.zeros((len(values), len(FEATURES)))
    dummy[:, 0] = values[:, 0]

    inverted = scaler.inverse_transform(dummy)
    return inverted[:, 0]


def load_data():
    data_path = BASE_DIR / "data" / "processed" / "btcusd_processed.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} not found. Run ingestion/preprocessing first."
        )

    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    # Ensure we use recent data, but given we only fetch 40d (960 rows), 
    # we can take the whole thing if it's less than 500, or tail(500) if more.
    df = df.tail(1000).copy()

    missing_cols = [col for col in FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in processed data: {missing_cols}")

    return df


# -----------------------------
# LSTM / GRU helpers
# -----------------------------
def prepare_sequences(data, window_size=60):
    """
    Prepare sequences for next 1 day forecasting.
    X -> past window_size rows
    y -> next day's Close price
    """
    scaler = MinMaxScaler()

    clean_data = data[FEATURES].dropna().copy()

    if len(clean_data) <= window_size + 1:
        raise ValueError(
            f"Not enough rows after cleaning. Need more than {window_size + 1} rows, got {len(clean_data)}"
        )

    scaled_data = scaler.fit_transform(clean_data)

    X, y = [], []
    for i in range(window_size, len(scaled_data) - 1):
        X.append(scaled_data[i - window_size:i])
        y.append(scaled_data[i + 1, 0])  # next day Close

    X = np.array(X)
    y = np.array(y)

    if len(X) == 0 or len(y) == 0:
        raise ValueError("No sequences could be created from the dataset.")

    return X, y, scaler


def build_rnn_model(input_shape, model_type="LSTM", units=50, dropout=0.2):
    model = Sequential()
    model.add(Input(shape=input_shape))

    if model_type.upper() == "LSTM":
        model.add(LSTM(units=units, return_sequences=True))
        model.add(Dropout(dropout))
        model.add(LSTM(units=units, return_sequences=False))
        model.add(Dropout(dropout))
    else:
        model.add(GRU(units=units, return_sequences=True))
        model.add(Dropout(dropout))
        model.add(GRU(units=units, return_sequences=False))
        model.add(Dropout(dropout))

    model.add(Dense(units=25))
    model.add(Dense(units=1))

    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def train_rnn_model(model_type="LSTM", window_size=60, epochs=5, batch_size=64):
    df = load_data()

    X, y, scaler = prepare_sequences(df, window_size=window_size)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Train/test split failed because dataset is too small.")

    with mlflow.start_run(run_name=f"{model_type}_1h_forecast"):
        mlflow.log_param("symbol", "BTC-USD")
        mlflow.log_param("interval", "1h")
        mlflow.log_param("training_window", "40d")
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("model_name", model_type)
        mlflow.log_param("forecast_horizon", "1h")
        mlflow.log_param("window_size", window_size)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)

        model = build_rnn_model(
            (X_train.shape[1], X_train.shape[2]),
            model_type=model_type
        )

        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            verbose=1
        )

        test_loss = model.evaluate(X_test, y_test, verbose=0)
        mlflow.log_metric("test_mse", float(test_loss))

        y_pred_scaled = model.predict(X_test, verbose=0).flatten()

        y_test_actual = inverse_close_from_scaled(y_test, scaler)
        y_pred_actual = inverse_close_from_scaled(y_pred_scaled, scaler)

        mae = mean_absolute_error(y_test_actual, y_pred_actual)
        mse_actual = mean_squared_error(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mse_actual)

        mlflow.log_metric("test_mae", float(mae))
        mlflow.log_metric("test_mse_actual_price", float(mse_actual))
        mlflow.log_metric("test_rmse", float(rmse))

        latest_sequence = X[-1].reshape(1, X.shape[1], X.shape[2])
        next_val_prediction_scaled = model.predict(latest_sequence, verbose=0).flatten()[0]
        next_val_prediction_actual = inverse_close_from_scaled(
            [next_val_prediction_scaled], scaler
        )[0]
        
        last_actual_close = float(y_test_actual[-1])

        mlflow.log_metric("latest_prediction", float(next_val_prediction_actual))
        mlflow.log_metric("predicted_price", float(next_val_prediction_actual))
        mlflow.log_metric("predicted_next_close", float(next_val_prediction_actual))
        mlflow.log_metric("last_actual_close", last_actual_close)

        # Log specific history points for dashboard chart
        actual_for_chart = y_test_actual[-20:]
        pred_for_chart = y_pred_actual[-20:]

        for i, val in enumerate(actual_for_chart):
            mlflow.log_metric(f"history_actual_{i}", float(val))

        for i, val in enumerate(pred_for_chart):
            mlflow.log_metric(f"history_pred_{i}", float(val))

        mlflow.tensorflow.log_model(model, artifact_path="model")

        print("=" * 60)
        print(f"{model_type} Training complete")
        print(f"Test Loss (scaled MSE): {test_loss}")
        print(f"Test MSE (actual price): {mse_actual}")
        print(f"Test MAE (actual price): {mae}")
        print(f"Next 1 Hour BTCUSD Prediction: {next_val_prediction_actual:.2f}")
        print("=" * 60)

        return model, history


# -----------------------------
# Linear Regression
# -----------------------------
def train_linear_regression():
    df = load_data()

    clean_df = df[FEATURES].dropna().copy()
    clean_df["target"] = clean_df["Close"].shift(-1)
    clean_df = clean_df.dropna()

    X = clean_df[FEATURES]
    y = clean_df["target"]

    split = int(0.8 * len(clean_df))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    latest_features = X.iloc[[-1]]
    next_hour_prediction = float(model.predict(latest_features)[0])
    last_actual_close = float(y_test.iloc[-1])

    with mlflow.start_run(run_name="LinearRegression_1h_forecast"):
        mlflow.log_param("symbol", "BTC-USD")
        mlflow.log_param("interval", "1h")
        mlflow.log_param("training_window", "40d")
        mlflow.log_param("model_type", "LinearRegression")
        mlflow.log_param("model_name", "LinearRegression")
        mlflow.log_param("forecast_horizon", "1h")
        
        mlflow.log_metric("test_mse", float(mse))
        mlflow.log_metric("test_mae", float(mae))
        mlflow.log_metric("test_rmse", float(rmse))
        mlflow.log_metric("latest_prediction", next_hour_prediction)
        mlflow.log_metric("predicted_price", next_hour_prediction)
        mlflow.log_metric("predicted_next_close", next_hour_prediction)
        mlflow.log_metric("last_actual_close", last_actual_close)

        actual_for_chart = y_test.tail(20).tolist()
        pred_for_chart = y_pred[-20:].tolist()

        for i, val in enumerate(actual_for_chart):
            mlflow.log_metric(f"history_actual_{i}", float(val))

        for i, val in enumerate(pred_for_chart):
            mlflow.log_metric(f"history_pred_{i}", float(val))

        print("=" * 60)
        print("Linear Regression Training complete")
        print(f"Test MSE: {mse}")
        print(f"Test MAE: {mae}")
        print(f"Next 1 Hour BTCUSD Prediction: {next_hour_prediction:.2f}")
        print("=" * 60)

    return model


# -----------------------------
# ARIMA
# -----------------------------
def train_arima(order=(5, 1, 0)):
    df = load_data()

    series = df["Close"].dropna().copy()

    split = int(0.8 * len(series))
    train, test = series.iloc[:split], series.iloc[split:]

    model = ARIMA(train, order=order)
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=len(test))
    next_hour_prediction = float(model_fit.forecast(steps=1).iloc[0])
    last_actual_close = float(test.iloc[-1])

    mse = mean_squared_error(test, forecast)
    mae = mean_absolute_error(test, forecast)
    rmse = np.sqrt(mse)

    with mlflow.start_run(run_name="ARIMA_1h_forecast"):
        mlflow.log_param("symbol", "BTC-USD")
        mlflow.log_param("interval", "1h")
        mlflow.log_param("training_window", "40d")
        mlflow.log_param("model_type", "ARIMA")
        mlflow.log_param("model_name", "ARIMA")
        mlflow.log_param("forecast_horizon", "1h")
        mlflow.log_param("arima_order", str(order))
        
        mlflow.log_metric("test_mse", float(mse))
        mlflow.log_metric("test_mae", float(mae))
        mlflow.log_metric("test_rmse", float(rmse))
        mlflow.log_metric("latest_prediction", next_hour_prediction)
        mlflow.log_metric("predicted_price", next_hour_prediction)
        mlflow.log_metric("predicted_next_close", next_hour_prediction)
        mlflow.log_metric("last_actual_close", last_actual_close)

        actual_for_chart = test.tail(20).tolist()
        pred_for_chart = forecast[-20:].tolist()

        for i, val in enumerate(actual_for_chart):
            mlflow.log_metric(f"history_actual_{i}", float(val))

        for i, val in enumerate(pred_for_chart):
            mlflow.log_metric(f"history_pred_{i}", float(val))

        print("=" * 60)
        print("ARIMA Training complete")
        print(f"ARIMA Order: {order}")
        print(f"Test MSE: {mse}")
        print(f"Test MAE: {mae}")
        print(f"Next 1 Hour BTCUSD Prediction: {next_hour_prediction:.2f}")
        print("=" * 60)

    return model_fit


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    try:
        # print("\nStarting LSTM...")
        # train_rnn_model(model_type="LSTM", epochs=5)

        print("\nStarting Linear Regression...")
        train_linear_regression()

        print("\nStarting ARIMA...")
        train_arima(order=(5, 1, 0))

        print("\nAll models completed successfully.")

    except Exception as e:
        print(f"Training failed: {e}")