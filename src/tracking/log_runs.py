"""Record model versions and experiment runs in MLflow.

Usage:  uv run --group tracking python -m src.tracking.log_runs
Then:   uv run --group tracking mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import json
from pathlib import Path

import mlflow
import pandas as pd

SHARED = Path("shared_data")
TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "edna-cnn"


def log_model_versions() -> None:
    """One run per trained model (v1, v2): settings, metrics and artifacts; registered as model versions."""
    mlflow.set_experiment("cnn-training")
    client = mlflow.MlflowClient()
    if not client.search_registered_models(f"name='{MODEL_NAME}'"):
        client.create_registered_model(MODEL_NAME)
    for version in ("v1", "v2"):
        d = SHARED / "models" / version
        cfg = json.loads((d / "config.json").read_text())
        temp = json.loads((d / "temperature.json").read_text())
        with mlflow.start_run(run_name=f"cnn-{version}") as run:
            mlflow.log_params({k: cfg.get(k) for k in (
                "arch", "length", "seed", "epochs", "n_classes", "max_sub_rate",
                "tau", "tau_genus", "tau_family", "verify_identity") if k in cfg})
            mlflow.log_metrics({
                "test_species_accuracy": cfg["test_species_accuracy"],
                "best_val_loss": cfg["best_val_loss"],
                "epochs_run": cfg["epochs_run"],
                "train_time_s": cfg["train_time_s"],
                "temperature": temp["T"],
                "test_ece_before": temp["test_ece_before"],
                "test_ece_after": temp["test_ece_after"],
            })
            for f in ("config.json", "temperature.json", "labels.json", "model.pt"):
                mlflow.log_artifact(str(d / f), artifact_path="model")
            # The files are plain artifacts, not an MLflow-format model, so register them by their artifact URI.
            client.create_model_version(MODEL_NAME, source=f"{run.info.artifact_uri}/model",
                                        run_id=run.info.run_id)


def log_completeness_runs() -> None:
    """One run per (fraction removed, repetition) of the reference-completeness experiment."""
    mlflow.set_experiment("reference-completeness")
    r = pd.read_csv(SHARED / "runs" / "completeness" / "results.tsv", sep="\t")
    for (fraction, rep), g in r.groupby(["fraction", "rep"]):
        with mlflow.start_run(run_name=f"removed-{fraction:.1f}-rep{rep}"):
            mlflow.log_params({"fraction_removed": fraction, "rep": rep})
            acc = g[(g["subset"] == "all") & g["rank"].isin(["species", "genus"])]
            for _, row in acc.iterrows():
                mlflow.log_metric(f"{row['method']}_{row['rank']}_accuracy", row["accuracy"])
            err = g[g["mode"].notna()]
            for _, row in err.iterrows():
                mlflow.log_metric(f"{row['method']}_{row['mode']}_shannon_err", row["shannon_abs_err"])


if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)
    log_model_versions()
    log_completeness_runs()
