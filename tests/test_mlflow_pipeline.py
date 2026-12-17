from pathlib import Path
import numpy as np
import pandas as pd
import yaml

def test_feast_config_exists():
    cfg_path = Path("feature_store/feature_store.yaml")
    assert cfg_path.exists()
    content = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert content["project"] == "olistguard_features"
    assert content["online_store"]["type"] == "redis"
    assert content["offline_store"]["type"] == "file"

def test_feast_definitions():
    source = Path("feature_store/features.py").read_text(encoding="utf-8")
    assert 'name="customer_id"' in source
    assert 'name="customer_activity_features"' in source
    assert "FileSource(" in source
    assert "online=True" in source

def test_dvc_pipeline_file():
    dvc_file = Path("dvc_pipeline/dvc.yaml")
    content = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
    assert "preprocess" in content["stages"]
    stage = content["stages"]["preprocess"]
    assert "params.yaml" in stage["params"][0]
    assert "train_fraud.parquet" in " ".join(stage["outs"])

def test_hpo_nested_mlflow_run(tmp_path, monkeypatch):
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("HPO_FAST", "1")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    import sys
    sys.path.insert(0, str(Path("training").resolve()))
    import train_optuna as train_mod

    def tiny_data():
        rng = np.random.default_rng(42)
        n = 400
        df = pd.DataFrame({col: rng.uniform(1, 100, n) for col in train_mod.FEATURE_COLS})
        score = 0.02 * df["total_payment_value"] + 0.3 * df["max_installments"] + rng.normal(0, 1, n)
        df["is_fraud"] = (score > np.quantile(score, 0.92)).astype(int)
        return df

    monkeypatch.setattr(train_mod, "load_data", tiny_data)
    train_mod.MLFLOW_TRACKING_URI = tracking_uri
    train_mod.run_hpo_study(n_trials=1)
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(train_mod.EXPERIMENT_NAME)
    runs = client.search_runs([exp.experiment_id], max_results=30)
    assert len(runs) >= 2
    child = [r for r in runs if r.info.run_name.startswith("trial_") and "val_pr_auc" in r.data.metrics]
    assert child and child[0].data.metrics["val_pr_auc"] > 0

def test_pyfunc_predict_uses_model(tmp_path):
    from catboost import CatBoostClassifier
    import sys
    sys.path.insert(0, str(Path("training").resolve()))
    from pyfunc_model import FraudPyFuncModel
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"f1": rng.normal(size=120), "f2": rng.normal(size=120)})
    y = (X["f1"] + X["f2"] > 0).astype(int)
    model = CatBoostClassifier(iterations=30, depth=3, verbose=False, thread_count=2)
    model.fit(X, y)
    model_path = tmp_path / "m.cbm"
    model.save_model(str(model_path))
    wrapper = FraudPyFuncModel()
    context = type("Ctx", (), {"artifacts": {"catboost_model": str(model_path)}})()
    wrapper.load_context(context)
    preds = wrapper.predict(context, X.head(10))
    np.testing.assert_allclose(preds, model.predict_proba(X.head(10))[:, 1], rtol=1e-5)
