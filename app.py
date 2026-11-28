"""
Digit Studio

Run from the project root:
    streamlit run app.py

Expected layout:
    app.py
    preprocess.py              (must define preprocess_for_cnn)
    models/cnn_model.keras
    models/baseline_model.pkl

Install:
    pip install streamlit streamlit-drawable-canvas numpy joblib tensorflow scikit-learn
(pin the versions you tested with in requirements.txt)
"""

from pathlib import Path
from html import escape
import hashlib
import inspect

import joblib
import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from preprocess import preprocess_for_cnn


ROOT = Path(__file__).resolve().parent
MODELS = {
    "CNN Model (Deep Learning)": ROOT / "models" / "cnn_model.keras",
    "Baseline Model (Classical ML)": ROOT / "models" / "baseline_model.pkl",
}

# preprocess_for_cnn returns pixels scaled 0-1. If the baseline model was
# trained on raw 0-255 pixels, set this to 255.0 so it sees the same scale.
BASELINE_PIXEL_MAX = 1.0

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=DM+Sans:wght@400;500;600;700&display=swap');

/* Page, sidebar and widget colors come from the active Streamlit theme
   (menu > Settings > Theme), so the app follows light, dark and system modes.
   The greys below are mixed from the current text color, so they adapt too. */
:root {
    --red: #ed3039;
    --muted: color-mix(in srgb, currentColor 65%, transparent);
    --rule: color-mix(in srgb, currentColor 20%, transparent);
    --tint: color-mix(in srgb, currentColor 5%, transparent);
}
.stApp { font-family: 'DM Sans', Arial, sans-serif; }
.stApp button, .stApp input {
    font-family: 'DM Sans', Arial, sans-serif;
}
.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 1180px;
    padding-top: 5rem;
    padding-bottom: 2rem;
}
[data-testid="stSlider"] [role="slider"] { background: var(--red); }

.stButton > button {
    min-height: 46px;
    border-radius: 3px;
    font-weight: 600;
    transition: background .15s ease, border-color .15s ease;
}
.stButton > button p { color: inherit; }
.stButton > button[kind="primary"] {
    color: white;
    background: var(--red);
    border-color: var(--red);
}
.stButton > button[kind="primary"]:hover {
    color: white;
    background: #ff454d;
    border-color: #ff454d;
}
.stButton > button:focus-visible {
    outline: 2px solid currentColor;
    outline-offset: 3px;
}
[data-testid="stExpander"] { border-radius: 3px; }

/* Style only the innermost bordered container that holds a panel header.
   Without the :not(...) part, outer layout wrappers would match as well. */
[data-testid="stVerticalBlockBorderWrapper"]:has(.ds-panel-head):not(
    :has([data-testid="stVerticalBlockBorderWrapper"] .ds-panel-head)
) {
    border-color: var(--rule) !important;
    border-radius: 4px !important;
    background: var(--tint);
}

.ds-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 18px;
    border-bottom: 1px solid var(--rule);
    padding-bottom: 22px;
}
.ds-logo {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: .13em;
}
.ds-logo span { color: var(--red); }
.ds-nav-note, .ds-label {
    color: var(--muted);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: .16em;
}
.ds-hero {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 28px;
    padding: 38px 0 34px;
}
.ds-title {
    font-family: 'Barlow Condensed', Impact, sans-serif;
    font-size: clamp(76px, 9vw, 122px);
    font-weight: 800;
    letter-spacing: -.02em;
    line-height: .86;
}
.ds-title span { color: var(--red); }
.ds-panel-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 3px 0 17px;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--rule);
}
.ds-panel-head strong { font-size: 17px; font-weight: 600; }
.ds-panel-head span {
    color: var(--muted);
    font-size: 10px;
    letter-spacing: .12em;
}
.ds-caption {
    color: var(--muted);
    font-size: 11px;
    line-height: 1.7;
    margin: 12px 0 18px;
}
.ds-result {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 20px;
    padding-top: 4px;
}
.ds-number {
    font-family: 'Barlow Condensed', Impact, sans-serif;
    font-size: 152px;
    font-weight: 700;
    line-height: .92;
}
.ds-score { text-align: right; padding-bottom: 8px; }
.ds-score strong {
    display: block;
    font-size: 31px;
    font-weight: 500;
    letter-spacing: -.045em;
}
.ds-score span { color: var(--muted); font-size: 11px; }
.ds-source {
    color: var(--muted);
    font-size: 11px;
    padding: 14px 0 18px;
    /* this element's own color is already muted, so mix less to match --rule */
    border-bottom: 1px solid color-mix(in srgb, currentColor 32%, transparent);
    margin-bottom: 17px;
}
.ds-chart-title {
    display: flex;
    justify-content: space-between;
    color: var(--muted);
    font-size: 10px;
    letter-spacing: .1em;
    text-transform: uppercase;
    margin-bottom: 14px;
}
.ds-bar-row {
    display: grid;
    grid-template-columns: 15px minmax(0, 1fr) 51px;
    gap: 12px;
    align-items: center;
    margin: 11px 0;
    font-size: 11px;
}
.ds-bar-row > span { color: var(--muted); }
.ds-track { background: var(--rule); height: 7px; overflow: hidden; }
.ds-fill {
    background: color-mix(in srgb, currentColor 55%, transparent);
    height: 100%;
}
.ds-value { text-align: right; font-variant-numeric: tabular-nums; }
.ds-winner > span { color: inherit; font-weight: 700; }
.ds-winner .ds-fill { background: var(--red); }

.ds-empty {
    min-height: 350px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.ds-empty-mark {
    font-family: 'Barlow Condensed', Impact, sans-serif;
    font-size: 130px;
    line-height: .9;
    color: color-mix(in srgb, currentColor 30%, transparent);
    margin-bottom: 23px;
}
.ds-empty strong { font-size: 20px; font-weight: 500; }
.ds-empty p {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.75;
    max-width: 290px;
    margin: 8px 0 0;
}
.ds-side-title {
    font-family: 'Barlow Condensed', Impact, sans-serif;
    font-size: 32px;
    font-weight: 700;
    line-height: 1;
    margin: 5px 0 30px;
}
.ds-label { margin: 21px 0 10px; }
.ds-status {
    color: var(--muted);
    font-size: 11px;
    line-height: 1.7;
    margin: 12px 0 23px;
}
.ds-dot {
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    margin-right: 7px;
    background: color-mix(in srgb, currentColor 70%, transparent);
}
.ds-dot.ready { background: #3fa66b; }
@media (max-width: 700px) {
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-left: 16px;
        padding-right: 16px;
    }
    .ds-hero { display: block; padding-top: 28px; }
    .ds-title { font-size: 78px; }
    .ds-nav-note { display: none; }
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
}
</style>
"""

HEADER = """
<div class="ds-nav">
    <div class="ds-logo">DIGIT<span> / </span>STUDIO</div>
    <div class="ds-nav-note">Handwritten recognition</div>
</div>
<div class="ds-hero">
    <div>
        <div class="ds-title" role="heading" aria-level="1">
            DRAW.<br><span>DECODE.</span>
        </div>
    </div>
</div>
"""


@st.cache_resource(show_spinner=False)
def load_model(path_string, modified_ns):
    """The modification time refreshes the cache after a model changes."""
    path = Path(path_string)
    if path.suffix == ".keras":
        from tensorflow import keras
        return keras.models.load_model(str(path), compile=False)
    return joblib.load(path)


def stretch_button(label, **kwargs):
    """Full-width button that works on old and new Streamlit versions.

    Newer releases deprecate use_container_width in favour of width="stretch".
    """
    try:
        return st.button(label, width="stretch", **kwargs)
    except TypeError:
        return st.button(label, use_container_width=True, **kwargs)


def validate_probabilities(values):
    probabilities = np.asarray(values, dtype=float)
    if probabilities.shape != (10,):
        raise ValueError("The model must return probabilities for ten digits.")
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or np.any(probabilities > 1 + 1e-6)
        or not np.isclose(probabilities.sum(), 1.0, atol=0.01)
    ):
        raise ValueError(
            "The model returned invalid confidence probabilities. "
            "A CNN saved without a final softmax layer causes this."
        )
    return probabilities / probabilities.sum()


def _to_digit(label):
    """Convert a class label such as 7, 7.0, np.int64(7) or '7' to the int 7."""
    try:
        number = float(label)
    except (TypeError, ValueError):
        raise ValueError("The baseline model has invalid digit labels.")
    if not number.is_integer() or not 0 <= number <= 9:
        raise ValueError("The baseline model has invalid digit labels.")
    return int(number)


def align_baseline_scores(values, classes):
    """Map probability columns to their actual digit labels."""
    values = np.asarray(values)
    classes = np.asarray(classes)
    if values.ndim != 1 or classes.ndim != 1 or len(values) != len(classes):
        raise ValueError("The baseline model has invalid probability columns.")

    labels = np.array([_to_digit(label) for label in classes], dtype=int)
    if len(np.unique(labels)) != len(labels):
        raise ValueError("The baseline model has invalid digit labels.")

    probabilities = np.zeros(10, dtype=float)
    probabilities[labels] = values
    return validate_probabilities(probabilities)


def predict_digit(cleaned, choice):
    path = MODELS[choice]
    if not path.is_file():
        raise FileNotFoundError(f"Add the trained model to models/{path.name}.")

    model = load_model(str(path), path.stat().st_mtime_ns)
    if path.suffix == ".keras":
        output = model.predict(cleaned.reshape(1, 28, 28, 1), verbose=0)
        return validate_probabilities(np.asarray(output)[0])

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The baseline classifier needs predict_proba() "
            "to show confidence for all ten digits."
        )
    flat = cleaned.reshape(1, 784) * BASELINE_PIXEL_MAX
    output = model.predict_proba(flat)
    return align_baseline_scores(np.asarray(output)[0], model.classes_)


def reading_html(probabilities, source):
    digit = int(np.argmax(probabilities))
    rows = []

    for number, probability in enumerate(probabilities):
        percent = float(probability) * 100
        winner = " ds-winner" if number == digit else ""
        rows.append(
            f'<div class="ds-bar-row{winner}" role="img" '
            f'aria-label="Digit {number}: {percent:.1f} percent">'
            f'<span>{number}</span><div class="ds-track">'
            f'<div class="ds-fill" style="width:{percent:.4f}%"></div></div>'
            f'<span class="ds-value">{percent:.1f}%</span></div>'
        )

    return (
        '<div class="ds-result">'
        f'<div class="ds-number" role="img" aria-label="Digit {digit}">{digit}</div>'
        f'<div class="ds-score"><strong>{probabilities[digit] * 100:.1f}%</strong>'
        '<span>model confidence</span></div></div>'
        f'<div class="ds-source">{escape(source)}</div>'
        '<div class="ds-chart-title"><span>Confidence by digit</span>'
        '<span>0–100%</span></div>' + "".join(rows)
    )


def main():
    st.set_page_config(
        page_title="Digit Studio",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(STYLE, unsafe_allow_html=True)
    for key, default in {
        "canvas_revision": 0,
        "reading": None,
        "attempt": None,
        "failure": None,
    }.items():
        st.session_state.setdefault(key, default)

    with st.sidebar:
        st.markdown(
            '<div class="ds-side-title">DIGIT STUDIO</div>'
            '<div class="ds-label">01 / Recognition</div>',
            unsafe_allow_html=True,
        )
        choice = st.selectbox("Choose a model", list(MODELS))
        path = MODELS[choice]
        available = path.is_file()
        stamp = path.stat().st_mtime_ns if available else None
        state = " ready" if available else ""
        message = "Model file available" if available else "Awaiting trained model"

        st.markdown(
            f'<div class="ds-status"><span class="ds-dot{state}"></span>'
            f'{message}</div>',
            unsafe_allow_html=True,
        )
        live = st.toggle(
            "Live prediction",
            value=False,
            help="Run the selected model after each completed drawing stroke.",
        )
        st.caption("Live mode updates when you release the mouse.")

        st.markdown(
            '<div class="ds-label">02 / Drawing</div>',
            unsafe_allow_html=True,
        )
        brush = st.slider("Brush width", 12, 30, 20, format="%d px")
        st.caption("Draw large and centered. Leave space around the edges.")

    st.markdown(HEADER, unsafe_allow_html=True)

    drawing_column, output_column = st.columns([.95, 1.05], gap="large")

    with drawing_column:
        with st.container(border=True):
            st.markdown(
                '<div class="ds-panel-head"><strong>The canvas</strong>'
                '<span>01 / INPUT</span></div>',
                unsafe_allow_html=True,
            )
            canvas_options = dict(
                fill_color="rgba(255,255,255,0)",
                stroke_width=brush,
                stroke_color="#FFFFFF",
                background_color="#000000",
                width=280,
                height=280,
                drawing_mode="freedraw",
                update_streamlit=True,
                key=f"canvas_{st.session_state.canvas_revision}",
            )
            # streamlit-drawable-canvas changed its API between releases:
            #   - 0.10+ only returns image_data when return_image_data=True
            #   - 0.11+ removed display_toolbar (the toolbar is always shown)
            # Pass each option only if the installed version accepts it.
            canvas_params = inspect.signature(st_canvas).parameters
            if "return_image_data" in canvas_params:
                canvas_options["return_image_data"] = True
            if "display_toolbar" in canvas_params:
                canvas_options["display_toolbar"] = False
            canvas = st_canvas(**canvas_options)
            st.markdown(
                '<div class="ds-caption">'
                'White ink on black. One digit, from 0 to 9.</div>',
                unsafe_allow_html=True,
            )
            predict_column, clear_column = st.columns([2, 1])
            with predict_column:
                clicked = stretch_button("Predict digit", type="primary")
            with clear_column:
                if stretch_button("Clear"):
                    st.session_state.canvas_revision += 1
                    st.session_state.reading = None
                    st.session_state.attempt = None
                    st.session_state.failure = None
                    st.rerun()

            st.caption("Switch models and predict again to compare the same drawing.")

    image = canvas.image_data
    signature = (
        hashlib.sha256(np.asarray(image).tobytes()).hexdigest()
        if image is not None else None
    )
    request = (signature, choice, stamp)
    cleaned = None
    cleaning_error = None

    if image is not None:
        try:
            cleaned = preprocess_for_cnn(image)
        except Exception as exc:
            cleaning_error = f"{type(exc).__name__}: {exc}"

    blank = cleaned is None or not np.any(cleaned)
    run = clicked or (
        live and not blank and request != st.session_state.attempt
    )

    if run:
        st.session_state.attempt = request
        st.session_state.reading = None
        st.session_state.failure = None

        if cleaning_error:
            st.session_state.failure = (
                request, "The drawing could not be processed.", cleaning_error
            )
        elif blank:
            st.session_state.failure = (
                request, "Draw a digit on the canvas first.", None
            )
        else:
            try:
                with st.spinner("Reading your drawing..."):
                    scores = predict_digit(cleaned, choice)
                st.session_state.reading = {
                    "request": request,
                    "scores": scores,
                    "cleaned": cleaned,
                }
            except (FileNotFoundError, ValueError) as exc:
                st.session_state.failure = (request, str(exc), None)
            except Exception as exc:
                st.session_state.failure = (
                    request,
                    "The selected model could not run.",
                    f"{type(exc).__name__}: {exc}",
                )

    with output_column:
        with st.container(border=True):
            st.markdown(
                '<div class="ds-panel-head"><strong>The reading</strong>'
                '<span>02 / OUTPUT</span></div>',
                unsafe_allow_html=True,
            )
            failure = st.session_state.failure
            if failure and failure[0] == request:
                st.warning(failure[1])
                if failure[2]:
                    with st.expander("Technical details"):
                        st.code(failure[2], language="text")

            reading = st.session_state.reading
            current = (
                reading is not None
                and reading["request"] == request
                and not blank
            )
            if current:
                st.markdown(
                    reading_html(reading["scores"], choice),
                    unsafe_allow_html=True,
                )
                with st.expander("View the model input"):
                    st.image(
                        reading["cleaned"],
                        width=140,
                        clamp=True,
                        caption="Cleaned 28 × 28 input",
                    )
                    st.caption(
                        "Centered, white on black, and scaled from 0 to 1 "
                        "by preprocess.py."
                    )
            else:
                title = "Waiting for your first digit." if blank else "Ready to read."
                copy = (
                    "Release the mouse after a stroke to update the prediction."
                    if live else "Draw on the canvas, then select Predict digit."
                )
                st.markdown(
                    '<div class="ds-empty"><div class="ds-empty-mark">—</div>'
                    f'<strong>{title}</strong><p>{copy}</p></div>',
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
