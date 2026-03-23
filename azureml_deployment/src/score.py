import json
import os
import traceback
from typing import Any, Dict, List

import joblib
import numpy as np


_model = None


def _validate_payload(payload: Dict[str, Any]) -> List[List[float]]:
    if "data" not in payload:
        raise ValueError("Missing required key: 'data'.")
    data = payload["data"]
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("'data' must be a non-empty list.")
    if not all(isinstance(row, list) for row in data):
        raise ValueError("Each item in 'data' must be a list of feature values.")
    if not all(all(isinstance(x, (int, float)) for x in row) for row in data):
        raise ValueError("All feature values must be numeric (int or float).")
    return data


def init() -> None:
    """
    Called once when the container starts.
    Use this to load the model into memory for fast inference.
    """
    global _model
    model_dir = os.getenv("AZUREML_MODEL_DIR", default=".")
    # Some registrations place files under a nested "model/" folder.
    candidate_paths = [
        os.path.join(model_dir, "model.joblib"),
        os.path.join(model_dir, "model", "model.joblib"),
    ]
    model_path = next((p for p in candidate_paths if os.path.exists(p)), None)
    if model_path is None:
        raise FileNotFoundError(
            f"Model file not found in {model_dir}. "
            "Tried: " + ", ".join(candidate_paths)
        )
    _model = joblib.load(model_path)


def run(raw_data: str) -> str:
    """
    Called for every request.
    Azure passes the raw request body as a string.
    """
    try:
        payload = json.loads(raw_data)
        data = _validate_payload(payload)
        features = np.array(data, dtype=np.float32)
        preds = _model.predict(features).tolist()
        response = {"predictions": preds}
        return json.dumps(response)
    except Exception as exc:
        error = {
            "error": str(exc),
            "details": traceback.format_exc(),
        }
        return json.dumps(error)
