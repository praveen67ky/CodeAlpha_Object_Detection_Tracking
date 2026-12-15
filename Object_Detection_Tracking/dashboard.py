st.markdown("""
### Project Information

- Model: YOLOv8 Nano
- Tracking Algorithm: ByteTrack
- Video Processing: OpenCV
- Interface: Streamlit
- Language: Python
""")
import streamlit as st
import cv2
import time
import tempfile
from ultralytics import YOLO

# Page configuration
st.set_page_config(
    page_title="Object Detection System",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Real-Time Object Detection & Tracking")

st.write(
    "AI-powered object detection and tracking "
    "using YOLOv8, OpenCV and ByteTrack."
)

# Load model
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# Sidebar
st.sidebar.header("Settings")

source = st.sidebar.selectbox(
    "Select Input Source",
    ["Webcam", "Video File"]
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.1, 1.0, 0.25
)

# Video input
video_file = None

if source == "Video File":
    video_file = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"]
    )

start = st.button("Start Detection")

if start:

    if source == "Video File" and video_file is None:
        st.warning("Please upload a video first.")
        st.stop()

    if source == "Webcam":
        cap = cv2.VideoCapture(0)

    else:
        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        )
        temp_file.write(video_file.read())
        temp_file.close()

        cap = cv2.VideoCapture(temp_file.name)

    if not cap.isOpened():
        st.error("Unable to open video source.")
        st.stop()

    frame_placeholder = st.empty()

    col1, col2, col3 = st.columns(3)

    object_metric = col1.empty()
    unique_metric = col2.empty()
    fps_metric = col3.empty()

    unique_objects = set()

    prev_time = time.time()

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

        # Convert frame to RGB
        annotated_frame = cv2.cvtColor(
            annotated_frame,
            cv2.COLOR_BGR2RGB
        )

        # Display frame
        frame_placeholder.image(
            annotated_frame,
            channels="RGB",
            use_container_width=True
        )

        # Update metrics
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

    cap.release()

    st.success("Detection completed!")