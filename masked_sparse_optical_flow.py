import cv2
import numpy as np

# 1. Load video or webcam
cap = cv2.VideoCapture('saved_segments/media_w476705301_584.ts')

feature_params = dict(
    maxCorners=100,
    qualityLevel=0.01,
    minDistance=7,
    blockSize=7
)

lk_params = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)

color = np.random.randint(0, 255, (100, 3))

# Read the first frame
ret, old_frame = cap.read()
old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)

# --- NEW: Create a Region of Interest (ROI) Mask ---
# Start with a completely white mask (255 = detect corners everywhere)
roi_mask = np.ones_like(old_gray) * 255

# Define the exclusion zone coordinates: (x1, y1) top-left to (x2, y2) bottom-right
# Example: Exclude a 200x100 box in the top-left corner
x1, y1, x2, y2 = 40, 15, 325, 135

# Fill the exclusion zone with black (0 = ignore this region)
cv2.rectangle(roi_mask, (x1, y1), (x2, y2), 0, -1)
# --------------------------------------------------

# Pass 'roi_mask' into goodFeaturesToTrack instead of None
p0 = cv2.goodFeaturesToTrack(old_gray, mask=roi_mask, **feature_params)

# Create a separate mask image for drawing motion trails
trail_mask = np.zeros_like(old_frame)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Calculate sparse optical flow
    p1, status, err = cv2.calcOpticalFlowPyrLK(
        old_gray, frame_gray, p0, None, **lk_params
    )

    if p1 is not None:
        good_new = p1[status == 1]
        good_old = p0[status == 1]

        for i, (new, old) in enumerate(zip(good_new, good_old)):
            a, b = new.ravel().astype(int)
            c, d = old.ravel().astype(int)
            
            trail_mask = cv2.line(trail_mask, (a, b), (c, d), color[i].tolist(), 2)
            frame = cv2.circle(frame, (a, b), 5, color[i].tolist(), -1)

        img = cv2.add(frame, trail_mask)
        
        # Optional: Draw a red outline on the display frame to visualize the ignored zone
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
        cv2.imshow('Sparse Optical Flow', img)

        old_gray = frame_gray.copy()
        p0 = good_new.reshape(-1, 1, 2)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()