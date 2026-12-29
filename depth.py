import cv2
from ultralytics import YOLO
from ultralytics.utils.plotting import colorize_depth

# 1. Load the YOLO26n depth model
model = YOLO("yolo26n-depth.pt")

video_path = "saved_segments/media_w476705301_584.ts"
output_path = "depth_overlay.mp4"

# 2. Get video properties for the VideoWriter
cap = cv2.VideoCapture(video_path)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
cap.release()

writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)

# 3. Stream inference frame-by-frame
for result in model(video_path, imgsz=720, stream=True):
    frame = result.orig_img  # Original BGR frame (H, W, 3)
    depth_m = result.depth.data.cpu().numpy()  # Metric depth in meters (H, W)

    # Colorize depth map; lock vmin/vmax (in meters) to prevent color flickering
    depth_color = colorize_depth(
        depth_m,
        vmin=0.5,
        vmax=50.0,
        cmap="inferno",
        #mode="disparity",  # Near = warm/bright, Far = dark/cool
        mode="metric",
    )

    # Blend the depth heatmap onto the original frame (50% video, 50% depth)
    overlay = cv2.addWeighted(frame, 0.5, depth_color, 0.5, 0)

    # Optional: Print center-pixel distance on the video
    cy, cx = height // 2, width // 2
    center_dist = depth_m[cy, cx]
    cv2.circle(overlay, (cx, cy), 5, (0, 255, 0), -1)
    cv2.putText(
        overlay,
        f"Center: {center_dist:.2f}m",
        (cx + 10, cy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    writer.write(overlay)

writer.release()
print(f"Saved overlaid video to {output_path}")
