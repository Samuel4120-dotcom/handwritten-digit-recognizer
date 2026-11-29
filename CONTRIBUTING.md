# Contributing

Short rules for ML Group 3 so that everyone's work fits together.

## Set up

Use **Python 3.11** (the pinned packages do not support 3.9 or 3.10).

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
python -m pip install -r requirements-dev.txt
```

## Before you push

```
python scripts/check_repo.py
python -m pytest
```

The same checks run automatically on GitHub (Actions tab) for every push and
pull request to `main`. Errors must be fixed. Warnings only list deliverables
that are not finished yet.

## Where files go

| What | Where |
| --- | --- |
| Trained models | `models/baseline_model.pkl`, `models/cnn_model.keras` |
| Charts | `results/` (for example `results/confusion_matrix.png`) |
| Tests | `tests/` |

Never commit virtual environments, notebooks (`.ipynb`), the MNIST dataset,
`.env` files, IDE settings or coding-agent settings. `.gitignore` already
excludes them. If one was committed by mistake, remove it with
`git rm --cached <file>` (your local copy is kept).

## Saving the models

The app (`app.py`) and `evaluate.py` expect:

- **Pixels scaled from 0 to 1** (`x / 255.0`), the same as `preprocess.py`.
- **Baseline:** a scikit-learn classifier with `predict_proba()`, trained on
  flat rows of 784 pixels, saved with compression:
  `joblib.dump(model, "models/baseline_model.pkl", compress=3)`.
  Without compression a KNN or Random Forest model is 140 to 380 MB, which
  GitHub refuses (limit 100 MB). With `compress=3` it is about 20 MB.
- **CNN:** a Keras model with input shape `(28, 28, 1)` and a final
  `Dense(10, activation="softmax")` layer, saved with
  `model.save("models/cnn_model.keras")`.

Save the models with the versions in `requirements.txt`. A model saved with a
different scikit-learn or Keras version may fail to load on other computers.

## Dependencies

Add a new package to `requirements.txt` with an exact version
(`package==1.2.3`) only if the code imports it. Tell the repository
maintainer before upgrading TensorFlow, Keras or scikit-learn, because the
saved models then need to be re-saved.
