# From Gemini

import time
import cv2

# 1. Configuration
VIDEO_PATH = "saved_segments/media_w476705301_584.ts"
OUTPUT_PATH = "opencv_trackers_comparison.mp4"

# Factory functions for each tracker (supports OpenCV 4.x legacy & main APIs)
def get_tracker(name):
    if name == "CSRT":
        return cv2.TrackerCSRT_create() if hasattr(cv2, "TrackerCSRT_create") else cv2.legacy.TrackerCSRT_create()
    elif name == "KCF":
        return cv2.TrackerKCF_create() if hasattr(cv2, "TrackerKCF_create") else cv2.legacy.TrackerKCF_create()
    elif name == "MIL":
        return cv2.TrackerMIL_create() if hasattr(cv2, "TrackerMIL_create") else cv2.legacy.TrackerMIL_create()
    raise ValueError(f"Unknown tracker: {name}")

TRACKER_STYLES = {
    "CSRT": (0, 255, 0),    # Green
    "KCF": (255, 165, 0),   # Blue-ish / Cyan-Orange in BGR -> (255, 140, 0)
    "MIL": (0, 0, 255),     # Red
}

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read the first frame.")

    # 2. Manually select the initial bounding box
    print("Draw a bounding box around the target object and press ENTER/SPACE.")
    init_bbox = cv2.selectROI("Select Target Object", first_frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select Target Object")

    if init_bbox == (0, 0, 0, 0):
        print("Selection cancelled.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    # Store per-frame boxes and metrics for each tracker
    results = {}
    all_frames = []

    # Read all frames once so disk I/O doesn't skew FPS timings
    cap = cv2.VideoCapture(VIDEO_PATH)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        all_frames.append(frame)
    cap.release()

    total_frames = len(all_frames)

    # 3. Evaluate each tracker independently
    for name in TRACKER_STYLES:
        print(f"Running {name}...")
        tracker = get_tracker(name)
        tracker.init(all_frames[0], init_bbox)

        frame_boxes = [init_bbox]
        tracked_count = 1
        start_time = time.perf_counter()

        for frame in all_frames[1:]:
            ok, bbox = tracker.update(frame)
            if ok:
                frame_boxes.append(bbox)
                tracked_count += 1
            else:
                frame_boxes.append(None)

        elapsed = time.perf_counter() - start_time
        avg_fps = (total_frames - 1) / elapsed if elapsed > 0 else 0

        results[name] = {
            "boxes": frame_boxes,
            "fps": round(avg_fps, 2),
            "tracked_frames": tracked_count,
            "success_rate": round((tracked_count / total_frames) * 100, 1),
        }

    # 4. Render combined comparison video
    writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    for idx, frame in enumerate(all_frames):
        canvas = frame.copy()
        legend_y = 35

        for name, color in TRACKER_STYLES.items():
            bbox = results[name]["boxes"][idx]
            status = "TRACKING" if bbox is not None else "LOST"

            # Draw legend entry
            cv2.putText(
                canvas,
                f"{name}: {status}",
                (20, legend_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
            )
            legend_y += 30

            # Draw bounding box if active
            if bbox is not None:
                x, y, w, h = [int(v) for v in bbox]
                cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    canvas,
                    name,
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

        writer.write(canvas)

    writer.release()

    # 5. Print summary table
    print("\n--- OpenCV Single-Object Tracker Comparison ---")
    print(f"{'Tracker':<10} | {'Avg FPS':<9} | {'Tracked Frames':<16} | {'Success %'}")
    print("-" * 55)
    for name, data in results.items():
        print(
            f"{name:<10} | {data['fps']:<9} | "
            f"{data['tracked_frames']}/{total_frames:<11} | {data['success_rate']}%"
        )
    print(f"\nSaved combined comparison video to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
