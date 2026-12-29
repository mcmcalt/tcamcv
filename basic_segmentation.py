from ultralytics import YOLO

# Load a pretrained segmentation model (downloads automatically on first run)
model = YOLO("yolo26n-seg.pt")

# Run inference on a video file and save the annotated output
# Output is saved to runs/segment/predict/
for result in model.predict(source="saved_segments/media_w476705301_584.ts", stream=True, save=True):
    # Access mask polygons or binary masks per frame if needed
    if result.masks is not None:
        polygons = result.masks.xy  # Pixel coordinates
        binary_masks = result.masks.data  # Tensor of shape (N, H, W)
