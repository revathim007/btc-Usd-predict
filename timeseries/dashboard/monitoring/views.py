from pathlib import Path

from django.shortcuts import render
import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
import plotly.graph_objs as go
import plotly.offline as opy


EXPERIMENT_NAME = "BTCUSD_Forecasting"

# -----------------------------
# FIX MLflow local path
# -----------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
MLRUNS_DIR = BASE_DIR / "mlruns"
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(MLRUNS_DIR.resolve().as_uri())


def _safe_float(value):
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _format_price(value):
    num = _safe_float(value)
    if num is None:
        return "N/A"
    return f"{num:,.2f}"


def _build_forecast_chart(best_run):
    """
    Build Plotly chart from MLflow metrics.
    Uses:
    - history_actual_0... history_actual_n
    - history_pred_0... history_pred_n
    """
    if not best_run:
        return None

    metrics = best_run.data.metrics
    actual_points = []
    pred_points = []

    for key, value in metrics.items():
        if key.startswith("history_actual_"):
            try:
                idx = int(key.split("_")[-1])
                actual_points.append((idx, float(value)))
            except Exception:
                pass

        if key.startswith("history_pred_"):
            try:
                idx = int(key.split("_")[-1])
                pred_points.append((idx, float(value)))
            except Exception:
                pass

    actual_points.sort(key=lambda x: x[0])
    pred_points.sort(key=lambda x: x[0])

    if not actual_points and not pred_points:
        latest_prediction = (
            _safe_float(metrics.get("latest_prediction"))
            or _safe_float(metrics.get("predicted_price"))
        )

        if latest_prediction is None:
            return None

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=["Next 1 Day Forecast"],
                y=[latest_prediction],
                name="Predicted Close",
            )
        )

        fig.update_layout(
            title="BTCUSD Next 1 Day Prediction",
            xaxis_title="Forecast Horizon",
            yaxis_title="Price (USD)",
            height=450,
            template="plotly_white",
        )

        return opy.plot(fig, auto_open=False, output_type="div")

    fig = go.Figure()

    if actual_points:
        fig.add_trace(
            go.Scatter(
                x=[x for x, _ in actual_points],
                y=[y for _, y in actual_points],
                mode="lines+markers",
                name="Actual Price",
            )
        )

    if pred_points:
        fig.add_trace(
            go.Scatter(
                x=[x for x, _ in pred_points],
                y=[y for _, y in pred_points],
                mode="lines+markers",
                name="Predicted Price",
            )
        )

    fig.update_layout(
        title="BTCUSD Actual vs Predicted",
        xaxis_title="Time Step",
        yaxis_title="Price (USD)",
        height=450,
        template="plotly_white",
    )

    return opy.plot(fig, auto_open=False, output_type="div")


def dashboard_overview(request):
    client = MlflowClient()

    latest_prediction = "N/A"
    model_accuracy = "N/A"
    runs_data = []
    model_results = []
    best_run = None
    chart_div = None
    latest_versions = []

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment:
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.test_mse ASC"],
            max_results=20,
        )

        for run in runs:
            model_type = run.data.params.get("model_type", "N/A")
            mse = _safe_float(run.data.metrics.get("test_mse"))
            mae = _safe_float(run.data.metrics.get("test_mae"))
            prediction = (
                _safe_float(run.data.metrics.get("latest_prediction"))
                or _safe_float(run.data.metrics.get("predicted_price"))
            )

            start_time = "N/A"
            try:
                if run.info.start_time:
                    start_time = pd.to_datetime(
                        run.info.start_time, unit="ms"
                    ).strftime("%Y-%m-%d %H:%M")
            except Exception:
                pass

            runs_data.append(
                {
                    "run_id": run.info.run_id,
                    "status": run.info.status,
                    "model_type": model_type,
                    "mse": mse,
                    "mae": mae,
                    "latest_prediction": prediction,
                    "start_time": start_time,
                }
            )

        if runs:
            best_run = runs[0]
            best_metrics = best_run.data.metrics

            best_mse = _safe_float(best_metrics.get("test_mse"))
            if best_mse is not None:
                # safer display than fake percentage when mse > 1
                model_accuracy = f"MSE: {best_mse:.6f}"

            best_prediction = (
                _safe_float(best_metrics.get("latest_prediction"))
                or _safe_float(best_metrics.get("predicted_price"))
            )
            if best_prediction is not None:
                latest_prediction = _format_price(best_prediction)

            chart_div = _build_forecast_chart(best_run)

        # build one result per model type using best run for that model
        best_per_model = {}

        for row in runs_data:
            mt = row["model_type"]
            mse = row["mse"]

            if mt == "N/A":
                continue

            if mt not in best_per_model:
                best_per_model[mt] = row
            else:
                old_mse = best_per_model[mt]["mse"]
                if mse is not None and (old_mse is None or mse < old_mse):
                    best_per_model[mt] = row

        preferred_order = ["LSTM", "GRU", "LinearRegression", "ARIMA"]

        for model_name in preferred_order:
            if model_name in best_per_model:
                row = best_per_model[model_name]
                model_results.append(
                    {
                        "name": row["model_type"],
                        "mse": row["mse"],
                        "mae": row["mae"],
                        "latest_prediction": row["latest_prediction"],
                        "run_id": row["run_id"],
                    }
                )

        for model_name, row in best_per_model.items():
            if model_name not in preferred_order:
                model_results.append(
                    {
                        "name": row["model_type"],
                        "mse": row["mse"],
                        "mae": row["mae"],
                        "latest_prediction": row["latest_prediction"],
                        "run_id": row["run_id"],
                    }
                )

    # Optional MLflow model registry section
    try:
        for rm in client.search_registered_models():
            for version in rm.latest_versions:
                latest_versions.append(version)
    except Exception:
        latest_versions = []

    context = {
        "latest_prediction": latest_prediction,
        "model_accuracy": model_accuracy,
        "runs": runs_data[:10],
        "model_results": model_results,
        "latest_versions": latest_versions,
        "chart_div": chart_div,
    }

    return render(request, "dashboard/overview.html", context)