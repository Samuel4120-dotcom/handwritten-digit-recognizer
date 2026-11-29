"""Checks that the committed models match what app.py and evaluate.py expect.

Each test is skipped (with the reason shown in the test summary) until the
model file has been committed to models/.
"""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.exceptions import InconsistentVersionWarning

from preprocess import preprocess_for_classical, preprocess_for_cnn

MODELS = Path(__file__).resolve().parent.parent / "models"
BASELINE = MODELS / "baseline_model.pkl"
CNN = MODELS / "cnn_model.keras"


@pytest.mark.skipif(not BASELINE.is_file(), reason="models/baseline_model.pkl is not committed yet (Pair 2)")
def test_baseline_model_matches_the_app_contract(seven):
    # A model saved with another scikit-learn version may load but predict
    # incorrectly, so a version mismatch fails this test.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(BASELINE)

    assert hasattr(model, "predict_proba"), "app.py needs predict_proba() for the confidence chart"
    assert sorted(int(label) for label in model.classes_) == list(range(10))

    probabilities = model.predict_proba(preprocess_for_classical(seven).reshape(1, 784))
    assert probabilities.shape == (1, 10)
    assert probabilities.sum() == pytest.approx(1.0, abs=0.01)


@pytest.mark.skipif(not CNN.is_file(), reason="models/cnn_model.keras is not committed yet (Pair 3)")
def test_cnn_model_matches_the_app_contract(seven):
    from tensorflow import keras

    model = keras.models.load_model(CNN, compile=False)  # loaded the same way as in app.py
    assert tuple(model.input_shape) == (None, 28, 28, 1)
    assert tuple(model.output_shape) == (None, 10)

    probabilities = model.predict(preprocess_for_cnn(seven).reshape(1, 28, 28, 1), verbose=0)
    assert np.all(probabilities >= 0)
    assert probabilities.sum() == pytest.approx(1.0, abs=0.01), "the last layer must use softmax"
