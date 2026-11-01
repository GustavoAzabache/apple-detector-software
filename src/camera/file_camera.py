import cv2
import numpy as np
from typing import Optional


class FileCamera:
    """Fuente desde archivo de video/imagen — útil para tests y replay sin hardware."""

    def __init__(self, path: str, loop: bool = True):
        self.path = path
        self.loop = loop
        self.capture = cv2.VideoCapture(path)

    def is_opened(self) -> bool:
        return self.capture.isOpened()

    def read(self) -> Optional[np.ndarray]:
        success, frame = self.capture.read()
        if not success:
            if self.loop:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = self.capture.read()
                if not success:
                    return None
                return frame
            return None
        return frame

    def release(self) -> None:
        self.capture.release()

    def get_config(self) -> dict:
        return {"type": "file", "path": self.path, "loop": self.loop}
