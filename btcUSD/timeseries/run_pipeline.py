import subprocess
import os
import sys

def run_step(command, description):
    print(f"\n--- {description} ---")
    result = subprocess.run(command, shell=True)
    if result.returncode != 0:
        print(f"Error: {description} failed.")
        sys.exit(1)

def main():
    # Set current working directory to the project root (timeseries)
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)

    # 1. Ingestion and Preprocessing
    run_step("python src/data/ingestion.py", "Running Data Ingestion and Preprocessing")

    # 2. Training
    run_step("python src/models/train.py", "Running Model Training and MLflow Logging")

    print("\n" + "="*40)
    print("BTC-USD 1-Hour Prediction Pipeline Completed Successfully!")
    print("="*40)
    print("\nTo view the results:")
    print("1. Check MLflow UI: mlflow ui")
    print("2. Check Django Dashboard: python dashboard/manage.py runserver")

if __name__ == "__main__":
    main()
