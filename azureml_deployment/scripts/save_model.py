"""
Example: Save a trained sklearn RandomForest model with joblib.
Replace the training logic with your project's pipeline.
"""
from pathlib import Path
import joblib


def save_model(model, output_path: str) -> None:
    joblib.dump(model, output_path)


if __name__ == "__main__":
    # Placeholder: replace with your trained model instance.
    from sklearn.ensemble import RandomForestClassifier

    demo_model = RandomForestClassifier()
    base_dir = Path(__file__).resolve().parent
    model_path = (base_dir / ".." / "model" / "model.joblib").resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(demo_model, str(model_path))
    print(f"Saved model to {model_path}")
