from math import ceil

import cv2
import numpy as np
from typing import Callable, Optional

from sourcing import Frame

DEFAULT_SOURCE = "saved_segments/media_w476705301_584.ts"

# Refresh & trail settings
DETECT_INTERVAL = 15  # Find new corners every 15 frames
MAX_TRAIL_LEN = 20  # Cull old trail points older than 20 frames (keeps screen clean)
MAX_TRACKS = 300
NEW_TRACKS_CAP = 100  # Maximum number of corners to add at once.
NEW_TRACKS_MARGIN = .9  # Portion of remaining track capacity to allow adding at once.


def run(
    source,
    detect_interval: Optional[int] = None,
    max_trail_len: Optional[int] = None,
    *,
    maxCorners: Optional[int] = None,
    newTracksCap: Optional[int] = None,
    newTracksMargin: Optional[float] = None,
    qualityLevel=0.1,
    minDistance=7,
    blockSize=7,
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    old_frame: Optional[Frame] = None,
    base_roi_mask: Optional[Frame] = None,
    cull: Optional[Callable[[int, int], bool]] = None,  # Positional culling function
    max_tracks: Optional[int] = None,
):
    if maxCorners is None:
        maxCorners = MAX_TRACKS

    if newTracksCap is None:
        newTracksCap = NEW_TRACKS_CAP

    if newTracksMargin is None:
        newTracksMargin = NEW_TRACKS_MARGIN

    if detect_interval is None:
        detect_interval = DETECT_INTERVAL

    if max_trail_len is None:
        max_trail_len = MAX_TRAIL_LEN

    if max_tracks is None:
        max_tracks = MAX_TRACKS

    cap = source

    feature_params = dict(
        # maxCorners=maxCorners,
        qualityLevel=qualityLevel,
        minDistance=minDistance,
        blockSize=blockSize,
    )

    lk_params = dict(
        winSize=winSize,
        maxLevel=maxLevel,
        criteria=criteria,
    )

    if old_frame is None:
        ret, old_frame = cap.read()

    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)

    if base_roi_mask is None:
        # Static Region of Interest (ROI) Mask (255 = allowed, 0 = ignored)
        base_roi_mask = np.ones_like(old_gray) * 255

    # Each track is stored as a list of (x, y) tuples: [[(x0, y0), (x1, y1), ...], ...]
    tracks = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vis = frame.copy()

        # 2. Track existing points if we have any
        if len(tracks) > 0:
            # Get the most recent (x, y) point from each track
            p0 = np.float32([tr[-1] for tr in tracks]).reshape(-1, 1, 2)

            # Forward-backward optical flow check (optional but great for culling bad tracks)
            p1, _st, _err = cv2.calcOpticalFlowPyrLK(
                old_gray, frame_gray, p0, None, **lk_params
            )
            p0r, _st, _err = cv2.calcOpticalFlowPyrLK(
                frame_gray, old_gray, p1, None, **lk_params
            )

            # Calculate distance between original point and back-tracked point
            d = abs(p0 - p0r).reshape(-1, 2).max(-1)
            good = d < 1.0  # Keep only points with < 1 pixel drift error

            # Selectively transfer tracks into the next iteration.
            new_tracks = []
            for tr, (x, y), good_flag in zip(tracks, p1.reshape(-1, 2), good):
                if not good_flag:
                    continue

                if (cull is not None) and cull(x, y):
                    continue

                tr.append((x, y))

                # Cull old history from the tail of the track
                if len(tr) > max_trail_len:
                    del tr[0]

                # TODO: Check if trails are converging near vanishing points and
                # wasting computation. But still track the number collapsed into
                # one, for heatmaps etc.

                new_tracks.append(tr)
                cv2.circle(vis, (int(x), int(y)), 3, (0, 255, 0), -1)

            tracks = new_tracks

            print(f"Currently have {len(tracks)} tracks")

            # Draw all active trails cleanly on the current frame
            cv2.polylines(vis, [np.int32(tr) for tr in tracks], False, (0, 255, 0), 1)

        # 3. Periodically detect new corners to replenish culled ones
        if frame_idx % detect_interval == 0 and len(tracks) < maxCorners:
            # Start with our static exclusion mask
            dynamic_mask = base_roi_mask.copy()

            # Also mask out circles around currently tracked points so we don't duplicate them.
            # TODO: Maybe include the best prior point(s) so that qualityLevel can work
            # properly, then filter out the duplicate. Adjusting maxCorners based on the
            # count of currently tracked corners might also help.
            # This could also prevent dropping low quality corners for higher quality ones.
            # Maybe automatically drop the lowest quality portion of the list?
            for x, y in [np.int32(tr[-1]) for tr in tracks]:
                cv2.circle(dynamic_mask, (x, y), 7, 0, -1)

            # Add no more than the fixed limit or a portion of the remaining room.
            maxAdditions = min(
                newTracksCap, ceil(newTracksMargin * (maxCorners - len(tracks)))
            )

            p = cv2.goodFeaturesToTrack(
                frame_gray, mask=dynamic_mask, maxCorners=maxAdditions, **feature_params
            )
            if p is not None:
                for x, y in np.float32(p).reshape(-1, 2):
                    tracks.append([(x, y)])

        # Draw the static excluded zone outline
        # TODO: Provide as overlay instead
        # cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.imshow("Sparse Optical Flow (Periodic Refresh)", vis)

        frame_idx += 1
        old_gray = frame_gray.copy()

        if cv2.waitKey(30) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cap = cv2.VideoCapture(DEFAULT_SOURCE)

    # Read the first frame
    ret, old_frame = cap.read()
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)

    # Static Region of Interest (ROI) Mask (255 = allowed, 0 = ignored)
    base_roi_mask = np.ones_like(old_gray) * 255
    x1, y1, x2, y2 = 40, 15, 325, 135
    cv2.rectangle(base_roi_mask, (x1, y1), (x2, y2), 0, -1)

    # Cull point if it drifts into the excluded rectangle
    def cull(x, y):
        return x1 <= x <= x2 and y1 <= y <= y2

    run(cap, old_frame=old_frame, base_roi_mask=base_roi_mask, cull=cull)
