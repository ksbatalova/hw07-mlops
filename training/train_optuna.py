"""Optuna HPO with one nested MLflow run per trial and a logged PyFunc model."""
import os
from pathlib import Path
import tempfile

import mlflow
import mlflow.catboost
import mlflow.pyfunc
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from pyfunc_model import FraudPyFuncModel

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"
FEATURE_COLS = [
    "total_items_count", "total_products_price", "total_freight_value",
    "freight_ratio", "total_payment_value", "max_installments",
    "payment_sequential_count", "has_credit_card", "has_voucher",
    "has_boleto", "order_hour", "order_dayofweek",
]

def _candidate_data_paths():
    here = Path(__file__).resolve()
    project = here.parents[1]
    repo = project.parent
    return [
        project / "dvc_pipeline" / "data" / "train_fraud.parquet",
        repo / "common" / "data" / "train_fraud.parquet",
        project / "common" / "data" / "train_fraud.parquet",
    ]

def load_data():
    for path in _candidate_data_paths():
        if path.exists():
            return pd.read_parquet(path)
    raise FileNotFoundError(
        "train_fraud.parquet не найден. Выполните подготовку датасета из common "
        "или dvc repro в dvc_pipeline."
    )

def _validate_data(df):
    required = set(FEATURE_COLS + ["is_fraud"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"В train dataset отсутствуют обязательные столбцы: {missing}")
    if df["is_fraud"].nunique() < 2:
        raise ValueError("Для обучения нужны оба класса is_fraud (0 и 1).")
    return df

def run_hpo_study(n_trials: int = 5):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    df = _validate_data(load_data())
    X = df[FEATURE_COLS].copy()
    y = df["is_fraud"].astype(int).copy()
    n_neg, n_pos = int((y == 0).sum()), int((y == 1).sum())
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    fast = os.getenv("HPO_FAST", "0") == "1"
    n_splits = 2 if fast else 3
    iterations = 80 if fast else 300
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    with mlflow.start_run(run_name="optuna_study_master") as parent_run:
        mlflow.log_params({"n_trials": n_trials, "scale_pos_weight": scale_pos_weight,
                           "cv_folds": n_splits, "iterations": iterations})
        def objective(trial: optuna.Trial) -> float:
            depth = trial.suggest_int("depth", 4, 8)
            learning_rate = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
            l2_leaf_reg = trial.suggest_float("l2_leaf_reg", 1.0, 10.0)
            fold_scores = []
            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params({
                    "depth": depth,
                    "learning_rate": learning_rate,
                    "l2_leaf_reg": l2_leaf_reg,
                    "iterations": iterations,
                    "scale_pos_weight": scale_pos_weight,
                })
                for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
                    model = CatBoostClassifier(
                        iterations=iterations,
                        depth=depth,
                        learning_rate=learning_rate,
                        l2_leaf_reg=l2_leaf_reg,
                        scale_pos_weight=scale_pos_weight,
                        loss_function="Logloss",
                        eval_metric="PRAUC",
                        random_seed=42 + fold,
                        verbose=False,
                        allow_writing_files=False,
                        thread_count=max(1, int(os.getenv("CATBOOST_THREAD_COUNT", "2"))),
                    )
                    model.fit(X.iloc[train_idx], y.iloc[train_idx])
                    probabilities = model.predict_proba(X.iloc[valid_idx])[:, 1]
                    score = float(average_precision_score(y.iloc[valid_idx], probabilities))
                    fold_scores.append(score)
                    mlflow.log_metric(f"fold_{fold}_pr_auc", score)
                mean_score = float(np.mean(fold_scores))
                mlflow.log_metric("val_pr_auc", mean_score)
                trial.set_user_attr("fold_pr_auc", fold_scores)
                return mean_score

        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials)

        best = study.best_params
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_pr_auc", float(study.best_value))
        final_model = CatBoostClassifier(
            iterations=iterations, **best, scale_pos_weight=scale_pos_weight,
            loss_function="Logloss", eval_metric="PRAUC", random_seed=42,
            verbose=False, allow_writing_files=False,
            thread_count=max(1, int(os.getenv("CATBOOST_THREAD_COUNT", "2"))),
        )
        final_model.fit(X, y)
        # Native model artifact is retained for reproducibility/debugging.
        mlflow.catboost.log_model(final_model, artifact_path="catboost_model")
        with tempfile.TemporaryDirectory() as tmp:
            cbm_path = Path(tmp) / "fraud_catboost.cbm"
            final_model.save_model(str(cbm_path))
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=FraudPyFuncModel(),
                artifacts={"catboost_model": str(cbm_path)},
                code_paths=[str(Path(__file__).with_name("pyfunc_model.py"))],
                pip_requirements=["mlflow>=3.15.1", "catboost>=1.2.10", "numpy>=1.24,<2", "pandas>=2"],
            )
        print(f"[✓] Best trial={study.best_trial.number}; PR-AUC={study.best_value:.5f}; run_id={parent_run.info.run_id}")
        return parent_run.info.run_id, study.best_value

if __name__ == "__main__":
    run_hpo_study(n_trials=int(os.getenv("N_TRIALS", "5")))
