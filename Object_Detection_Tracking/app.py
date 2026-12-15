
import cv2
import time
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")
unique_objects = set()
# Select video source
# 0 = Webcam
# Replace 0 with "video.mp4" for video file
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Unable to open video source")
    exit()

print("Object Detection and Tracking Started")

prev_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video ended or frame unavailable")
        break

    # Object detection and tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.25,
        iou=0.5,
        imgsz=640,
        verbose=False
    )

    annotated_frame = results[0].plot()

# Count unique tracking IDs
    if results[0].boxes.id is not None:

        tracking_ids = results[0].boxes.id.cpu().numpy()

        for track_id in tracking_ids:
            unique_objects.add(int(track_id))

# Current frame object count
    object_count = len(results[0].boxes)

    # Total unique objects detected
    total_unique = len(unique_objects)

# Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time else 0
    prev_time = current_time

    # Display information
    cv2.putText(
        annotated_frame,
        f"Objects: {object_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    # Display output
    cv2.imshow(
        "CodeAlpha - Object Detection and Tracking",
        annotated_frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

print("Application Closed")
