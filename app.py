import os
import joblib
import numpy as np
import streamlit as st
from tensorflow import keras
from streamlit_drawable_canvas import st_canvas

from preprocess import preprocess_for_cnn, preprocess_for_classical, is_blank

st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Handwritten Digit Recognizer")
st.write("Draw a single digit (**0–9**) inside the black box below and click **Predict Digit**.")

@st.cache_resource
def load_models():
    cnn = None
    rf = None
    knn = None

    if os.path.exists("models/cnn_model.keras"):
        cnn = keras.models.load_model("models/cnn_model.keras")

    if os.path.exists("models/rf_model.pkl"):
        rf = joblib.load("models/rf_model.pkl")

    if os.path.exists("models/knn_model.pkl"):
        knn = joblib.load("models/knn_model.pkl")

    return cnn, rf, knn

cnn_model, rf_model, knn_model = load_models()

st.sidebar.header("⚙️ Model Settings")

model_options = {}
if cnn_model is not None:
    model_options["CNN Model (Deep Learning)"] = ("cnn", cnn_model)
if rf_model is not None:
    model_options["Random Forest (Classical ML)"] = ("classical", rf_model)
if knn_model is not None:
    model_options["K-Nearest Neighbors (Classical ML)"] = ("classical", knn_model)

if not model_options:
    st.error("No trained models found in the 'models/' folder yet.")
    st.stop()

selected_model_name = st.sidebar.selectbox(
    "Choose Prediction Model:",
    list(model_options.keys())
)

show_debug_image = st.sidebar.checkbox("Show 28×28 image sent to model", value=True)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Draw Here")
    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1)",
        stroke_width=20,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        return_image_data=True,
        key="digit_canvas",
    )

with col2:
    st.subheader("Prediction")
    predict_clicked = st.button("🔍 Predict Digit", type="primary", use_container_width=True)

    if predict_clicked:
        raw_img = canvas_result.image_data

        if raw_img is None or is_blank(raw_img):
            st.warning("Please draw a digit in the black box first!")
        else:
            model_type, active_model = model_options[selected_model_name]

            if model_type == "cnn":
                clean_2d = preprocess_for_cnn(raw_img)
                model_input = clean_2d.reshape(1, 28, 28, 1)
                probabilities = active_model.predict(model_input, verbose=0)[0]
            else:
                clean_flat = preprocess_for_classical(raw_img)
                model_input = clean_flat.reshape(1, 784)
                probabilities = active_model.predict_proba(model_input)[0]

            predicted_digit = int(np.argmax(probabilities))
            confidence = float(np.max(probabilities)) * 100

            st.metric(
                label="Predicted Number",
                value=f"{predicted_digit}",
                delta=f"{confidence:.1f}% confidence"
            )

            st.write("**Confidence Across All Digits (0–9):**")
            prob_dict = {str(i): float(probabilities[i]) for i in range(10)}
            st.bar_chart(prob_dict)

            if show_debug_image:
                preview = preprocess_for_cnn(raw_img)
                st.caption("What the model actually sees (28×28 centered):")
                st.image(preview, width=112, clamp=True)
                