from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = Path(__file__).parent / "model" / "model.joblib"


def main() -> None:
    data = load_iris()
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(data.data, data.target)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": clf, "classes": list(data.target_names)}, MODEL_PATH)
    print(f"Modèle enregistré : {MODEL_PATH}")


if __name__ == "__main__":
    main()
