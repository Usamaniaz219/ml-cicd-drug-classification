# ML CI/CD: Drug Classification

[![CI](https://github.com/Usamaniaz219/ml-cicd-drug-classification/actions/workflows/main.yml/badge.svg)](https://github.com/Usamaniaz219/ml-cicd-drug-classification/actions/workflows/main.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

A small end-to-end MLOps pipeline: every push to `main` retrains a scikit-learn model in GitHub Actions, posts its metrics and confusion matrix as a comment on the commit, saves the new model to a branch, and (optionally) deploys a Gradio app to Hugging Face Spaces.

The model predicts which of five drugs suits a patient from age, sex, blood pressure, cholesterol and sodium-to-potassium ratio ([Drug200 dataset](Data/drug200.csv), 200 rows).

## Pipeline

```mermaid
flowchart TD
    A[Push to main] --> B[make install]
    B --> C[make train]
    C --> D[make update-branch<br/>model + results to `update`]
    D --> E[make eval<br/>metrics comment on the commit]
    E --> F{HF_SPACE set?}
    F -- yes --> G[make deploy<br/>Hugging Face Space]
```

| Step | What it does |
|---|---|
| `make train` | Trains a `Pipeline` (ordinal encoding, median imputation and scaling, random forest) on a stratified 70/30 split; writes `Model/drug_pipeline.skops`, `Results/metrics.txt` and `Results/model_results.png` |
| `make update-branch` | Force-pushes the new model and results to the `update` branch, so `main` keeps only code |
| `make eval` | Builds a Markdown report; the workflow posts it on the commit (or pull request) with the GitHub CLI and adds it to the run summary |
| `make deploy` | Uploads the app, model and metrics to a Hugging Face Space |

The model is saved with [skops](https://skops.readthedocs.io/) instead of pickle, and the app loads it with an explicit list of trusted types.

## Results

On the held-out 30% test split (60 patients):

| Metric | Score |
|---|---|
| Accuracy | 0.97 |
| F1 (macro) | 0.95 |

![Confusion matrix](Results/model_results.png)

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py

pip install -r App/requirements.txt
python App/drug_app.py      # http://127.0.0.1:7860
```

## Deploy to Hugging Face Spaces

1. Create a Gradio Space on Hugging Face.
2. In this repo's **Settings → Secrets and variables → Actions**, add:
   - secret `HF_TOKEN`: a Hugging Face token with write access
   - variable `HF_SPACE`: the Space ID, e.g. `your-name/drug-classification`
3. Push to `main`. The `deploy` job runs only when `HF_SPACE` is set.

## Project structure

```
├── .github/workflows/main.yml   # CI: train, report, publish, deploy
├── App/                         # Gradio app and Space config
├── Data/drug200.csv
├── Model/drug_pipeline.skops    # latest trained pipeline
├── Results/                     # metrics.txt, model_results.png
├── Makefile
├── notebook.ipynb               # exploration
└── train.py
```

## Credits

Built while following Abid Ali Awan's tutorial *A Beginner's Guide to CI/CD for Machine Learning* and its reference repo [kingabzpro/CICD-for-Machine-Learning](https://github.com/kingabzpro/CICD-for-Machine-Learning) (Apache 2.0). Changes here include a cross-platform training script with a stratified, reproducible split, a fixed imputation and scaling step, probability output and safe model loading in the app, and a CI workflow with least-privilege permissions and an opt-in deploy job.

## License

[Apache 2.0](LICENSE)
