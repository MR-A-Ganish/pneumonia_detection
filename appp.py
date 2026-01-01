import streamlit as st
from roboflow import Roboflow
from PIL import Image
import os

# Roboflow API key
ROBOFLOW_API_KEY = "euIOJpcS0XGcb2OHjlzJ"

# Load Roboflow model
@st.cache_resource
def load_roboflow_model():
    try:
        rf = Roboflow(api_key=ROBOFLOW_API_KEY)
        project = rf.workspace().project("pneumonia-m0hyf")
        version = project.version(4)  # Version 4
        return version.model
    except Exception as e:
        st.error(f"Model could not be loaded: {e}")
        return None

model = load_roboflow_model()

st.title("🫁 Pneumonia Detection via Roboflow")
st.markdown("Upload a chest X-ray image to check for pneumonia using the Roboflow model.")

# Confidence threshold
confidence_threshold = st.slider("Set Confidence Threshold (%)", 0, 100, 50)

# Upload image
uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded and model:
    temp_path = "temp_image.jpg"
    with open(temp_path, "wb") as f:
        f.write(uploaded.getbuffer())

    st.image(uploaded, caption="Uploaded Image", use_container_width=True)

    try:
        prediction = model.predict(temp_path, confidence=20, overlap=30).json()

        st.subheader("Prediction Results:")
        if "predictions" in prediction and len(prediction["predictions"]) > 0:
            for obj in prediction["predictions"]:
                cls = obj["class"]
                conf = obj["confidence"] * 100
                if conf >= confidence_threshold:
                    st.success(f"✅ {cls} — Confidence: {conf:.2f}%")
                else:
                    st.warning(f"⚠️ {cls} — Confidence: {conf:.2f}% (Below Threshold)")

            # Only plot if there is a valid prediction image
            try:
                result_img = model.predict(temp_path, confidence=20, overlap=30).plot()
                if result_img is not None:
                    st.image(result_img, caption="Detection Output", use_container_width=True)
                else:
                    st.info("No annotated image available for this prediction.")
            except Exception:
                st.info("Unable to plot annotated image, but predictions are displayed above.")
        else:
            st.error("No predictions returned from the model.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# Clean up temp file
if os.path.exists("temp_image.jpg"):
    os.remove("temp_image.jpg")
