import cv2
from ultralytics import YOLO

seg_model = YOLO("yolo11n-seg.pt")
stream = cv2.VideoCapture("saved_segments/media_w476705301_584.ts")
while stream.isOpened():
    ok, img = stream.read()
    if not ok:
        break
    res = seg_model.track(img, persist=True, tracker="bytetrack.yaml")[0]
    cv2.imshow("SegTrack", res.plot(color_mode="instance"))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
stream.release()
