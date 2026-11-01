from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int
    class_name: str
    tracker_id: Optional[int] = None


class AppleDetector:
    """Detector de manzanas con YOLO (única implementación, sin fallbacks).

    - Pesos COCO (yolov8n): clase 47 = apple.
    - Tracking con ByteTrack interno de Ultralytics (estado persistente entre frames).
    """

    APPLE_CLASS_ID = 47  # COCO apple
    ALIAS_CLASS_IDS = (54, 55)  # COCO donut/cake — parche temporal, ver track()

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.35):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "ultralytics no está instalado. Instálalo con: pip install ultralytics"
            ) from e
        self._model = YOLO(model_path)

    def track(self, frame: np.ndarray) -> List[Detection]:
        """Detección + tracking (ByteTrack) de un frame.

        UNA sola llamada al tracker por frame: llamarlo dos veces desincroniza
        el estado interno de ByteTrack.
        """
        results = self._model.track(
            source=frame,
            conf=self.conf_threshold,
            persist=True,
            verbose=False,
            classes=[self.APPLE_CLASS_ID, *self.ALIAS_CLASS_IDS],
            tracker="bytetrack.yaml",
        )
        detections = self._parse_results(results)

        # Parche temporal COCO: manzanas deformadas/podridas a veces se clasifican
        # como donut(54)/cake(55). Se devuelven TODAS: manzanas + alias normalizados.
        # (Devolver solo las 47 cuando existían descartaba podridas en frames mixtos.)
        # TODO: eliminar cuando se entrene un YOLO propio (clase única "apple").
        apples = [d for d in detections if d.class_id == self.APPLE_CLASS_ID]
        aliases = [d for d in detections if d.class_id in self.ALIAS_CLASS_IDS]
        for d in aliases:
            d.class_name = "apple"
        return apples + aliases

    def _parse_results(self, results) -> List[Detection]:
        detections: List[Detection] = []
        if not results:
            return detections
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return detections
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            name = self._model.names.get(cls, str(cls))
            tid = int(box.id[0]) if box.id is not None else None
            detections.append(
                Detection(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    confidence=conf, class_id=cls, class_name=name, tracker_id=tid,
                )
            )
        return detections