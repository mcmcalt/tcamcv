# From Gemini

from collections import deque
import os
import queue
import tempfile
import threading
import time
import cv2
import m3u8
import requests

STREAM_URL = "https://wzmedia.dot.ca.gov/D3/80_Truxel_Rd_OC_SAC80_EB.stream/playlist.m3u8"
#STREAM_URL = "https://wzmedia.dot.ca.gov/D3/5_Pocket_Rd_OC_SAC5_SB.stream/playlist.m3u8"
SAVE_DIR = "saved_segments"
os.makedirs(SAVE_DIR, exist_ok=True)

# Thread-safe queue passing (segment_filename, raw_bytes) from fetcher to player
segment_queue = queue.Queue(maxsize=5)
stop_event = threading.Event()


def resolve_playlist(url):
  """Handles master playlists by picking the highest bandwidth variant."""
  playlist = m3u8.load(url)
  if playlist.is_variant:
    best_variant = max(
        playlist.playlists, key=lambda p: p.stream_info.bandwidth
    )
    return best_variant.absolute_uri
  return url


def fetch_segments(media_url):
  """Polls the media playlist and downloads new segments into memory."""
  seen_segments = deque(maxlen=50)

  while not stop_event.is_set():
    try:
      playlist = m3u8.load(media_url)
      target_duration = playlist.target_duration or 4

      for seg in playlist.segments:
        if stop_event.is_set():
          break
        if seg.uri not in seen_segments:
          seen_segments.append(seg.uri)
          resp = requests.get(seg.absolute_uri, timeout=10)
          resp.raise_for_status()

          filename = os.path.basename(seg.uri.split("?")[0])
          segment_queue.put((filename, resp.content))

      # If VOD (#EXT-X-ENDLIST is present), stop polling
      if playlist.is_endlist:
        segment_queue.put((None, None))
        break

      time.sleep(max(1, target_duration / 2))

    except Exception as e:
      print(f"Fetch error: {e}")
      time.sleep(2)


def play_and_capture():
  """Decodes downloaded segments with OpenCV and saves on 's' keypress."""
  print("Controls: Press 's' to save current segment | Press 'q' to quit")

  while not stop_event.is_set():
    try:
      filename, raw_bytes = segment_queue.get(timeout=1)
    except queue.Empty:
      continue

    if filename is None:  # End of VOD stream
      break

    saved_this_segment = False

    # Write bytes to a temporary file so OpenCV's FFmpeg backend can decode it
    with tempfile.NamedTemporaryFile(suffix=".ts", delete=False) as tmp:
      tmp.write(raw_bytes)
      tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_delay = max(1, int(1000 / fps))

    while cap.isOpened() and not stop_event.is_set():
      ret, frame = cap.read()
      if not ret:
        break

      # Optional visual overlay showing current segment name
      cv2.putText(
          frame,
          f"Segment: {filename} | [S] Save  [Q] Quit",
          (15, 30),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.65,
          (0, 255, 0),
          2,
      )
      cv2.imshow("HLS Segment Viewer", frame)

      key = cv2.waitKey(frame_delay) & 0xFF
      if key == ord("q"):
        stop_event.set()
        break
      elif key == ord("s") and not saved_this_segment:
        out_path = os.path.join(SAVE_DIR, filename)
        with open(out_path, "wb") as f:
          f.write(raw_bytes)
        print(f"Saved: {out_path}")
        saved_this_segment = True

    cap.release()
    os.remove(tmp_path)

  cv2.destroyAllWindows()


if __name__ == "__main__":
  media_playlist_url = resolve_playlist(STREAM_URL)
  fetcher = threading.Thread(
      target=fetch_segments, args=(media_playlist_url,), daemon=True
  )
  fetcher.start()

  try:
    play_and_capture()
  finally:
    stop_event.set()
    fetcher.join(timeout=2)