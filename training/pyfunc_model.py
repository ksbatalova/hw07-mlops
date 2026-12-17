"""Custom MLflow PyFunc wrapper. Input is an already assembled feature frame."""
import mlflow.pyfunc
import numpy as np
import pandas as pd

class FraudPyFuncModel(mlflow.pyfunc.PythonModel):
    """Loads a CatBoost classifier and returns the probability of fraud."""

    def load_context(self, context):
        from catboost import CatBoostClassifier
        self.model = CatBoostClassifier()
        self.model.load_model(context.artifacts["catboost_model"])

    def predict(self, context, model_input: pd.DataFrame) -> np.ndarray:
        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)
        probabilities = self.model.predict_proba(model_input)
        return np.asarray(probabilities[:, 1], dtype=float)
