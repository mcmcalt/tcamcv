# From Gemini

import time
import cv2
from ultralytics import YOLO

from ultralytics.utils import ROOT

TRACKERS_DIR = ROOT / "cfg/trackers"
ALL_TRACKERS = {
    "ByteTrack": "bytetrack.yaml",
    "BoT-SORT": "botsort.yaml",
    "OC-SORT": "ocsort.yaml",
    "Deep OC-SORT": "deepocsort.yaml",
    "FastTracker": "fasttrack.yaml",
    "TrackTrack": "tracktrack.yaml",
    "Ultralytics Tracker": "ultralytics-tracker.yaml",
}

TRACKERS = {
    name: cfg for name, cfg in ALL_TRACKERS.items() if (TRACKERS_DIR / cfg).exists()
}

# 1. Configuration
#VIDEO_PATH = "saved_segments/media_w1621386627_94197.ts"
VIDEO_PATH = "saved_segments/media_w476705301_584.ts"
MODEL_WEIGHTS = "yolo26n.pt"  # Or "yolo11n.pt" / "yolov8n.pt"

def evaluate_tracker(model_path, video_path, tracker_name, tracker_cfg):
    # Re-initialize model per run so tracker state resets completely
    model = YOLO(model_path)
    
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    out_path = f"output_{tracker_name.lower().replace('-', '_')}.mp4"
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    unique_ids = set()
    total_detections = 0
    frame_count = 0

    start_time = time.perf_counter()

    # Stream results frame-by-frame to save memory
    results = model.track(
        source=video_path,
        tracker=tracker_cfg,
        stream=True,
        verbose=False
    )

    for result in results:
        frame_count += 1
        annotated_frame = result.plot()
        
        # Overlay tracker name on the output video
        cv2.putText(
            annotated_frame,
            f"Tracker: {tracker_name}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        writer.write(annotated_frame)

        # Record tracking metrics if IDs are present
        if result.boxes is not None and result.boxes.is_track and result.boxes.id is not None:
            ids = result.boxes.id.int().tolist()
            unique_ids.update(ids)
            total_detections += len(ids)

    elapsed = time.perf_counter() - start_time
    writer.release()

    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    return {
        "tracker": tracker_name,
        "fps": round(avg_fps, 2),
        "unique_ids": len(unique_ids),
        "detections": total_detections,
        "output_file": out_path,
    }

if __name__ == "__main__":
    summary = []
    for name, cfg in TRACKERS.items():
        print(f"Running {name}...")
        metrics = evaluate_tracker(MODEL_WEIGHTS, VIDEO_PATH, name, cfg)
        summary.append(metrics)

    # Print comparison table
    print("\n--- Tracker Comparison Summary ---")
    print(f"{'Tracker':<14} | {'Avg FPS':<8} | {'Unique IDs':<10} | {'Total Boxes':<11} | {'Saved Video'}")
    print("-" * 70)
    for row in summary:
        print(
            f"{row['tracker']:<14} | {row['fps']:<8} | {row['unique_ids']:<10} | "
            f"{row['detections']:<11} | {row['output_file']}"
        )
