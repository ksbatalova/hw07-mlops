"""Register the logged Custom PyFunc and assign the Champion alias."""
import os
import mlflow
from mlflow.tracking import MlflowClient

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
REGISTERED_MODEL_NAME = "OlistGuard_FraudClassifier"

def promote_to_champion(run_id: str):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    model_uri = f"runs:/{run_id}/model"
    # Fail early with a useful error if the requested run does not contain PyFunc.
    client.get_run(run_id)
    result = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="Champion",
        version=result.version,
    )
    print(f"[✓] {REGISTERED_MODEL_NAME} version {result.version} promoted to @Champion")
    return result.version

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        raise SystemExit("Использование: uv run python training/promote_model.py <RUN_ID>")
    promote_to_champion(sys.argv[1])
