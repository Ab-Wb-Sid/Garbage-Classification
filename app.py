"""
TrashCan - Waste Classification web app (Streamlit)

The user uploads a photo -> the app shows the photo, the predicted waste category,
the confidence and a simple disposal tip.

The prediction uses `waste_features.WastePredictor`, the SAME code the notebook used
for training/feature extraction, so training and prediction are identical.
"""
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import waste_features as wf

ARTIFACT_DIR = Path(os.environ.get("ARTIFACT_DIR", "artifacts"))   # model + config saved by the notebook
LOW_CONFIDENCE = 0.60    # below this value the app warns the user (a simple rule, not a statistical test)

# General disposal advice per class (local rules differ!)
DISPOSAL = {
    "cardboard": ("♻️ Recycle",
                  "Flatten the box and keep it dry and clean. Remove tape and plastic packaging if you can. "
                  "Cardboard soaked with grease or food (e.g. a dirty pizza box) usually cannot be recycled."),
    "glass":     ("♻️ Recycle",
                  "Empty and rinse the bottle or jar and take off the lid. Put it in the glass collection. "
                  "Do not mix it with ceramics, mirrors or window glass, and handle broken glass carefully."),
    "metal":     ("♻️ Recycle",
                  "Empty and rinse cans and metal containers. Metal is valuable and can be recycled many times. "
                  "Spray cans, batteries and electronics need special collection points."),
    "paper":     ("♻️ Recycle",
                  "Keep paper dry and clean and put it with the paper recycling. "
                  "Tissues, greasy paper and used paper towels are usually not recyclable."),
    "plastic":   ("♻️ Check local rules",
                  "Empty and rinse plastic containers. Look for the recycling number on the bottom and check which "
                  "plastics your local collection accepts. Thin plastic bags and films are often NOT accepted in normal bins."),
    "trash":     ("🗑️ General waste",
                  "Put this item in the general waste bin. Dangerous items (batteries, electronics, medicines, "
                  "chemicals) must NOT go here: take them to a special collection point."),
}

st.set_page_config(page_title="TrashCan", page_icon="🗑️", layout="centered")


@st.cache_resource(show_spinner="Loading the model... (the first start can take a minute)")
def load_predictor():
    """Load the saved classifier + the frozen Transformer ONCE and reuse it for every user."""
    return wf.WastePredictor(str(ARTIFACT_DIR))


# ------------------------------------------------------------------ header
st.title("🗑️ TrashCan")
st.write("Upload a photo of **one waste item** and TrashCan will predict what it is made of "
         "and tell you how to dispose of it.")
st.info("⚠️ The prediction comes from a machine-learning model and **can be wrong**. "
        "Please check the item and your local recycling rules before you throw it away.")

# ------------------------------------------------------------------ load model
try:
    predictor = load_predictor()
except FileNotFoundError:
    st.error("The trained model files were not found. Run the notebook first and copy the `artifacts/` "
             "folder (with `model_config.json` and `best_model.joblib`) next to `app.py`.")
    st.stop()
except Exception as error:                                   # e.g. library version mismatch
    st.error(f"The model could not be loaded: {error}")
    st.stop()

config = predictor.config

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About this model")
    st.write(f"**Model:** {config['best_experiment']}")
    if config["feature_type"] == "deit":
        st.write(f"**Features:** frozen `{config['deit_model_id']}` (Vision Transformer, not fine-tuned)")
    else:
        st.write("**Features:** HOG + colour histogram")
    metrics = config.get("test_metrics")
    if metrics and not config.get("smoke_test"):
        st.write(f"**Test Macro-F1:** {metrics['macro_f1']:.3f}  \n**Test accuracy:** {metrics['accuracy']:.3f}")
    st.write("**Classes:** " + ", ".join(predictor.class_names))
    if config.get("smoke_test"):
        st.error("This model comes from the notebook's SMOKE-TEST mode and is not a real result.")
    st.caption("Dataset: TrashBusters/combined (Hugging Face). AIC354 semester project.")

# ------------------------------------------------------------------ upload
uploaded = st.file_uploader("Upload a photo (JPG, PNG or WEBP)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.caption("Tip: a single object, good light and a plain background work best.")
else:
    try:
        with st.spinner("Analysing the photo..."):
            started = time.perf_counter()
            result = predictor.predict(uploaded.getvalue())
            seconds = time.perf_counter() - started
    except Exception:
        st.error("Sorry, this file could not be read as an image. Please try another photo.")
        st.stop()

    label = result["label"]
    confidence = result["confidence"]
    action, advice = DISPOSAL.get(label, ("", "No advice available for this category."))

    left, right = st.columns(2)
    with left:
        st.image(result["image"], caption="Your photo")
    with right:
        st.subheader(f"Prediction: {label.capitalize()}")
        st.metric("Confidence", f"{confidence:.0%}")
        st.progress(min(max(confidence, 0.0), 1.0))
        if confidence < LOW_CONFIDENCE:
            st.warning("The model is **not very sure** about this photo. Treat the answer with extra care "
                       "or try a clearer photo of a single item.")

    st.success(f"**{action}** - {advice}")

    st.write("**All class scores**")
    scores = pd.Series(result["probabilities"]).sort_values(ascending=False)
    st.bar_chart(scores)

    if result["confidence_kind"] == "probability":
        st.caption("Confidence = the probability the model assigns to the predicted class.")
    else:
        st.caption("Confidence = the Linear SVM's scores converted to probabilities (calibrated on validation data).")
    st.caption(f"Prediction time: {seconds:.2f} s. Remember: this prediction is not guaranteed to be correct.")
