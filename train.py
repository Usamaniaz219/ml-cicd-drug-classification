"""Train a drug classifier and save the model, metrics and confusion matrix."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (CI runners are headless)

import matplotlib.pyplot as plt
import pandas as pd
import skops.io as sio
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Data" / "drug200.csv"
MODEL_PATH = ROOT / "Model" / "drug_pipeline.skops"
RESULTS_DIR = ROOT / "Results"
SEED = 125

CATEGORICAL = ["Sex", "BP", "Cholesterol"]
NUMERIC = ["Age", "Na_to_K"]


def build_pipeline() -> Pipeline:
    preprocessing = ColumnTransformer(
        [
            ("categorical", OrdinalEncoder(), CATEGORICAL),
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("model", RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ]
    )


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df[["Age", "Sex", "BP", "Cholesterol", "Na_to_K"]]
    y = df["Drug"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    predictions = pipe.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")
    print(f"Accuracy: {accuracy:.2%}  F1 (macro): {f1:.2f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics.txt").write_text(
        f"Accuracy = {accuracy:.2f}, F1 Score = {f1:.2f}\n", encoding="utf-8"
    )

    ConfusionMatrixDisplay.from_predictions(y_test, predictions, labels=pipe.classes_)
    plt.title("Drug classification: confusion matrix (test set)")
    plt.savefig(RESULTS_DIR / "model_results.png", dpi=120, bbox_inches="tight")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    sio.dump(pipe, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
