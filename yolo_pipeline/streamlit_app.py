from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO


st.set_page_config(page_title="Fire Detection - YOLOv8", layout="wide")
st.title("YOLOv8 Fire Detection")
st.caption("Upload an image or video and view fire detections.")

weights_default = "runs/detect/fire_yolov8/weights/best.pt"
weights_path = st.sidebar.text_input("Model weights path", value=weights_default)
conf = st.sidebar.slider("Confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05)

if "model" not in st.session_state:
    st.session_state.model = None

if st.sidebar.button("Load model"):
    try:
        st.session_state.model = YOLO(weights_path)
        st.sidebar.success("Model loaded")
    except Exception as ex:
        st.sidebar.error(f"Failed to load model: {ex}")

uploaded = st.file_uploader("Upload image or video", type=["jpg", "jpeg", "png", "mp4", "avi", "mov"])

if uploaded is not None:
    input_dir = Path("uploads")
    input_dir.mkdir(parents=True, exist_ok=True)
    input_path = input_dir / uploaded.name
    with open(input_path, "wb") as f:
        f.write(uploaded.getbuffer())

    if st.session_state.model is None:
        st.warning("Load the model first from the sidebar.")
    else:
        with st.spinner("Running inference..."):
            results = st.session_state.model.predict(source=str(input_path), conf=conf, save=True)

        st.success("Inference complete")

        if input_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            plotted = results[0].plot()
            st.image(plotted, channels="BGR", caption="Detection result")
        else:
            st.info("Video processed. Check runs/detect/predict* for saved output.")

        detections = 0
        for result in results:
            detections += len(result.boxes)
        st.write(f"Total detections: {detections}")
