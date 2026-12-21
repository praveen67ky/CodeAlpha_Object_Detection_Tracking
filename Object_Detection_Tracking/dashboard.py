import streamlit as st
import cv2
import time
import tempfile
import os
from ultralytics import YOLO

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Object Detection and Tracking",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Object Detection and Tracking")

st.markdown("""
### Project Information

- Model: YOLOv8 Nano
- Tracking Algorithm: ByteTrack
- Video Processing: OpenCV
- Interface: Streamlit
- Programming Language: Python
""")

st.divider()

# --------------------------------
# LOAD YOLO MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

try:
    model = load_model()
    st.success("YOLO model loaded successfully!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# --------------------------------
# SIDEBAR SETTINGS
# --------------------------------

st.sidebar.header("Detection Settings")

source = st.sidebar.selectbox(
    "Select Input Source",
    ["Webcam", "Video File"]
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.1,
    1.0,
    0.25
)

video_file = None

if source == "Video File":
    video_file = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"]
    )

# --------------------------------
# START DETECTION
# --------------------------------

start = st.button("Start Detection")

if start:

    temp_path = None

    if source == "Video File" and video_file is None:
        st.warning("Please upload a video first.")
        st.stop()

    if source == "Webcam":
        cap = cv2.VideoCapture(0)

    else:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp:
            temp.write(video_file.read())
            temp_path = temp.name

        cap = cv2.VideoCapture(temp_path)

    if not cap.isOpened():
        st.error("Unable to open video source.")
        cap.release()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        st.stop()

    frame_placeholder = st.empty()

    col1, col2, col3 = st.columns(3)

    object_metric = col1.empty()
    unique_metric = col2.empty()
    fps_metric = col3.empty()

    unique_objects = set()

    prev_time = time.time()

    stop = st.button("Stop Detection")

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=confidence,
            verbose=False
        )

        annotated_frame = results[0].plot()

        object_count = len(results[0].boxes)

        if results[0].boxes.id is not None:

            ids = results[0].boxes.id.cpu().tolist()

            for track_id in ids:
                unique_objects.add(int(track_id))

        current_time = time.time()

        fps = 1 / max(current_time - prev_time, 0.0001)

        prev_time = current_time

        annotated_frame = cv2.cvtColor(
            annotated_frame,
            cv2.COLOR_BGR2RGB
        )

        frame_placeholder.image(
            annotated_frame,
            channels="RGB",
            use_container_width=True
        )

        object_metric.metric(
            "Objects Detected",
            object_count
        )

        unique_metric.metric(
            "Unique Objects",
            len(unique_objects)
        )

        fps_metric.metric(
            "FPS",
            f"{fps:.2f}"
        )

        if stop:
            break

    cap.release()

    if temp_path and os.path.exists(temp_path):
        os.remove(temp_path)

    st.success("Detection completed!")

st.divider()

st.caption(
    "CodeAlpha Internship | Task 4 | "
    "Real-Time Object Detection and Tracking"
)
