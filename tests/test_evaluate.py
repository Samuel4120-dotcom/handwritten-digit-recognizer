"""Smoke tests for evaluate.py (Pair 5).

The real script downloads the 10,000 MNIST test images. Here the test data is
replaced with a small random set and the model/result paths point into a
temporary folder, so nothing is downloaded and the project files are untouched.
"""

import joblib
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from tensorflow import keras

import evaluate


@pytest.fixture
def fake_project(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    labels = np.tile(np.arange(10), 3)
    images = rng.random((len(labels), 28, 28), dtype=np.float32)

    monkeypatch.setattr(evaluate, "load_test_data", lambda: (images, labels))
    monkeypatch.setattr(evaluate, "BASELINE_PATH", str(tmp_path / "models" / "baseline_model.pkl"))
    monkeypatch.setattr(evaluate, "CNN_PATH", str(tmp_path / "models" / "cnn_model.keras"))
    monkeypatch.setattr(evaluate, "RESULTS_DIR", str(tmp_path / "results"))
    (tmp_path / "models").mkdir()
    return tmp_path, images, labels


def test_runs_without_any_trained_model(fake_project):
    tmp_path, _, _ = fake_project
    evaluate.main()
    assert list((tmp_path / "results").iterdir()) == []


# Untrained models on random data leave some digits never predicted.
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
def test_saves_confusion_matrices_for_both_model_types(fake_project):
    tmp_path, images, labels = fake_project

    # Baseline contract: flat rows of 784 pixels scaled 0-1, saved with joblib.
    baseline = KNeighborsClassifier(n_neighbors=1).fit(images.reshape(len(images), 784), labels)
    joblib.dump(baseline, evaluate.BASELINE_PATH, compress=3)

    # CNN contract: 28 x 28 x 1 input, softmax over 10 digits, saved as .keras.
    cnn = keras.Sequential(
        [keras.Input((28, 28, 1)), keras.layers.Flatten(), keras.layers.Dense(10, activation="softmax")]
    )
    cnn.save(evaluate.CNN_PATH)

    evaluate.main()

    saved = sorted(path.name for path in (tmp_path / "results").iterdir())
    assert saved == ["confusion_matrix.png", "confusion_matrix_baseline.png", "confusion_matrix_cnn.png"]
