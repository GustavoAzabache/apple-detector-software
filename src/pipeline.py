import sys
from pathlib import Path
# Asegura que src esté en path tanto si se ejecuta como `python src/main.py` o `python -m src.main`
_src = Path(__file__).resolve().parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))
if str(_src.parent) not in sys.path:
    sys.path.insert(0, str(_src.parent))

import cv2
import numpy as np
from typing import List, Tuple

try:
    from detection.detector import AppleDetector, Detection
    from classification.classifier import AppleClassifier
except ImportError:
    from src.detection.detector import AppleDetector, Detection  # type: ignore
    from src.classification.classifier import AppleClassifier  # type: ignore


class ApplePipeline:
    """
    Pipeline desacoplado: frames -> YOLO (detección + ByteTrack) -> clasificador -> renderer.
    No conoce tipo de cámara: solo recibe frames.
    """

    def __init__(
        self,
        detector: AppleDetector,
        classifier: AppleClassifier,
        draw_labels: bool = True,
    ):
        self.detector = detector
        self.classifier = classifier
        self.draw_labels = draw_labels

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Detection]]:
        """
        Procesa un frame y retorna (frame_anotado, detections).
        """
        # 1. Detect + Track (YOLO + ByteTrack interno)
        detections = self.detector.track(frame)

        # 2. Clasificar cada bbox
        annotated = frame.copy()
        for det in detections:
            # Crop con padding
            pad = 5
            x1 = max(0, det.x1 - pad)
            y1 = max(0, det.y1 - pad)
            x2 = min(frame.shape[1], det.x2 + pad)
            y2 = min(frame.shape[0], det.y2 + pad)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            label, conf = self.classifier.predict(crop)

            # Color por estado
            color = (0, 255, 0) if label == "fresh" else (0, 0, 255)  # BGR
            # BBox
            cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2), color, 2)
            # Label + tracker_id
            txt = f"{label} {conf:.2f}"
            if det.tracker_id is not None:
                txt = f"ID:{det.tracker_id} {txt}"
            # Fondo texto
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (det.x1, det.y1 - th - 8), (det.x1 + tw + 6, det.y1), color, -1)
            cv2.putText(annotated, txt, (det.x1 + 3, det.y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            # Guarda label en detection para uso externo
            det.class_name = label
            det.confidence = conf

        return annotated, detections