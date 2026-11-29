"""Smoke tests for the Streamlit app (Pair 4).

app.py is run with Streamlit's built-in test runner (streamlit.testing), the
same way `streamlit run app.py` runs it, but without a browser. The drawing
canvas cannot be drawn on here, so these tests check that the app starts,
reacts to its buttons and switches models without raising an error.

Do not `import app` directly: streamlit-drawable-canvas registers its
component when imported and only works inside a running Streamlit app.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_app_starts_without_errors(app):
    assert not app.exception
    assert app.selectbox, "the model selector is missing"


def test_predict_on_an_empty_canvas_shows_a_message(app):
    predict = next(button for button in app.button if "predict" in button.label.lower())
    predict.click().run()
    assert not app.exception
    assert app.warning, "the app should ask the user to draw a digit first"


def test_every_model_option_can_be_selected(app):
    for option in app.selectbox[0].options:
        app.selectbox[0].select(option).run()
        assert not app.exception, f"selecting {option!r} raised an error"
