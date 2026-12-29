"""Tools for sourcing and iterating video frames."""

import cv2
from cv2 import VideoCapture
from numpy import ndarray
from pathlib import Path
from typing import Iterable, Iterator, Optional

# A video frame.
Frame = ndarray

# A (presumed) source of video frames.
FrameSource = VideoCapture | Iterable[Frame] | Path | str


class Reader:
    """A Playlist frame reader providing a minimal approximation of OpenCV's VideoCapture."""

    iterator: Iterator[Frame]

    def __init__(self, source: Playlist):
        self.iterator = iter(source)

    def read(self):
        try:
            return True, next(self.iterator)
        except StopIteration:
            return False, None

    def release(self):
        pass


class Playlist:
    """A list of video files."""

    def __init__(self, files: Iterable[str | Path]):
        self.files = [Path(file) for file in files]

    def __iter__(self):
        for file in self.files:
            vc = None
            try:
                vc = cv2.VideoCapture(file)
                yield from iterframes(vc)
            finally:
                if vc:
                    vc.release()

    # Iterate frames using the same return signature as OpenCV VideoCapture.read().
    def reader(self):
        return Reader(self)

    @classmethod
    def rglob(cls, base: Path | str, pattern: str = "*"):
        return cls(Path(base).rglob(pattern))


def itervc(vc: VideoCapture, ms: Optional[int] = None) -> Iterator[Frame]:
    if ms is not None:
        vc.set(cv2.CAP_PROP_POS_MSEC, ms)

    while True:
        status, frame = vc.read()
        if status:
            yield frame
        else:
            return


def iterframes(source: FrameSource, start: Optional[int] = None) -> Iterator[Frame]:
    if isinstance(source, (str | Path)):
        # FIXME: Handle bad path appropriately.
        source = cv2.VideoCapture(source)

    if isinstance(source, VideoCapture):
        return itervc(source, start)
    else:
        return iter(source)
