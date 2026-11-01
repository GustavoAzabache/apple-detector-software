import sys
from typing import Optional

import cv2
import numpy as np


class LocalCamera:
    """Cámara local física: nativa de la laptop (webcam) o externa por USB.

    Ambas se abren igual (cv2.VideoCapture(índice)); solo cambia el índice.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        # Backend explícito en Linux: evita warnings/negociaciones raras de GStreamer
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(camera_index, backend)
        if self.capture.isOpened():
            # MJPG primero: muchas cámaras USB solo entregan 720p fluido en este formato
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.capture.set(cv2.CAP_PROP_FPS, fps)

    def is_opened(self) -> bool:
        return self.capture.isOpened()

    def read(self) -> Optional[np.ndarray]:
        success, frame = self.capture.read()
        if not success:
            return None
        return frame

    def release(self) -> None:
        self.capture.release()

    def get_config(self) -> dict:
        return {
            "type": "local",
            "camera_index": self.camera_index,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }
