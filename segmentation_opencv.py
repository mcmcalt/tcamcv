import cv2
from ultralytics import YOLO

model = YOLO("yolo26n-seg.pt")
cap = cv2.VideoCapture("saved_segments/media_w476705301_584.ts")

# Set up video writer using input video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
out = cv2.VideoWriter(
    "segmented_output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run segmentation on the current frame
    results = model.predict(frame, verbose=False)

    # Draw masks and bounding boxes onto the frame
    annotated_frame = results[0].plot()

    out.write(annotated_frame)
    cv2.imshow("Ultralytics Segmentation", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
