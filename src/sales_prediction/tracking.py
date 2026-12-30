"""Save the finished experiment to MLflow: one run per model.

Run after the experiment: uv run python -m sales_prediction.tracking --final-model mlp

Every run has tuned parameters, metrics and tags (git commit, package version, data
version). The run of the final model also has all files needed to reproduce it:
model, reports, notebooks, DVC and package configuration.

The storage is mlflow.db in the project folder, or the server from the
MLFLOW_TRACKING_URI environment variable.
"""

import argparse
import json
import os
import subprocess
from importlib.metadata import version
from pathlib import Path

import mlflow
import pandas as pd

EXPERIMENT = "sales-prediction"
LOCAL_URI = "sqlite:///mlflow.db"
# artifact folder -> files
ARTIFACTS = {
    "reports": ["reports/*"],  # metrics, SHAP, error analysis, tuning history
    "notebooks": ["notebooks/*.ipynb"],
    # config.local has the google secret, it must not be here
    "data_version": ["data.dvc", ".dvc/config", ".dvcignore"],
    "environment": ["pyproject.toml", "uv.lock", ".python-version"],
}


def git(*args):
    out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def data_version(path="data.dvc"):
    """Hash of the data folder from the DVC file."""
    line = next(s for s in Path(path).read_text().splitlines() if "md5: " in s)
    return line.split("md5: ")[1].strip()


def reproduce_text(tags, final_model):
    return f"""git clone {tags["git_repository"]} && cd sales_prediction
git checkout {tags["git_commit"]}
uv sync --locked
uv run dvc pull          # data {tags["data_version"]}
uv run python -m sales_prediction.experiment --submission --final-model {final_model}
"""


def log_final_artifacts(name, tags):
    for folder, patterns in ARTIFACTS.items():
        for pattern in patterns:
            for path in sorted(Path().glob(pattern)):
                mlflow.log_artifact(str(path), folder)
    mlflow.log_artifact(f"models/{name}.joblib", "model")
    mlflow.log_text(reproduce_text(tags, name), "reproduce.txt")


def track(final_model):
    if git("status", "--porcelain"):
        raise SystemExit("commit your changes first: the run is linked to a commit")
    tags = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_repository": git("remote", "get-url", "origin"),
        "package_version": version("sales-prediction"),
        "data_version": data_version(),
    }
    params = json.loads(Path("reports/best_params.json").read_text())
    metrics = pd.read_csv("reports/model_comparison.csv", index_col="model")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", LOCAL_URI))
    mlflow.set_experiment(EXPERIMENT)
    for name, row in metrics.iterrows():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({**tags, "final_model": name == final_model})
            mlflow.log_params(params[name])
            mlflow.log_metrics(row.dropna().to_dict())
            if name == final_model:
                log_final_artifacts(name, tags)
        print(f"logged {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-model", required=True)
    track(parser.parse_args().final_model)


if __name__ == "__main__":
    main()
