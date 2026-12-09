"""Gradio app that predicts a drug class from patient features."""

from pathlib import Path

import gradio as gr
import pandas as pd
import skops.io as sio

# Works both from the repo root and inside the Hugging Face Space,
# where Model/ sits next to this file.
_HERE = Path(__file__).resolve().parent
MODEL_PATH = next(
    p
    for p in (_HERE / "Model" / "drug_pipeline.skops", _HERE.parent / "Model" / "drug_pipeline.skops")
    if p.exists()
)

# skops refuses to load types it does not know are safe. These are the only
# extra types this scikit-learn pipeline contains; anything else is rejected.
TRUSTED_TYPES = ["numpy.dtype"]

pipe = sio.load(MODEL_PATH, trusted=TRUSTED_TYPES)


def predict_drug(age, sex, blood_pressure, cholesterol, na_to_k_ratio):
    """Predict the drug class for one patient.

    Args:
        age (int): Age of patient
        sex (str): Sex of patient ("M" or "F")
        blood_pressure (str): Blood pressure level
        cholesterol (str): Cholesterol level
        na_to_k_ratio (float): Ratio of sodium to potassium in blood

    Returns:
        dict: Probability for each drug class
    """
    features = pd.DataFrame(
        [[age, sex, blood_pressure, cholesterol, na_to_k_ratio]],
        columns=["Age", "Sex", "BP", "Cholesterol", "Na_to_K"],
    )
    probabilities = pipe.predict_proba(features)[0]
    return dict(zip(pipe.classes_, map(float, probabilities)))


demo = gr.Interface(
    fn=predict_drug,
    inputs=[
        gr.Slider(15, 74, step=1, label="Age"),
        gr.Radio(["M", "F"], label="Sex"),
        gr.Radio(["HIGH", "LOW", "NORMAL"], label="Blood Pressure"),
        gr.Radio(["HIGH", "NORMAL"], label="Cholesterol"),
        gr.Slider(6.2, 38.2, step=0.1, label="Na_to_K"),
    ],
    outputs=gr.Label(num_top_classes=5, label="Predicted drug"),
    examples=[
        [30, "M", "HIGH", "NORMAL", 15.4],
        [35, "F", "LOW", "NORMAL", 8],
        [50, "M", "HIGH", "HIGH", 34],
    ],
    title="Drug Classification",
    description="Enter a patient's details to predict which of five drugs fits best.",
    article=(
        "Trained and deployed automatically by a GitHub Actions pipeline: "
        "train, evaluate, report metrics, then publish to this Space."
    ),
)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
