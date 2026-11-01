import argparse
import sys
from pathlib import Path

# Asegura imports funcionen desde project root y desde src/
_src = Path(__file__).resolve().parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))
if str(_src.parent) not in sys.path:
    sys.path.insert(0, str(_src.parent))

import cv2

try:
    from camera.factory import create_camera
    from detection.detector import AppleDetector
    from classification.classifier import AppleClassifier
    from pipeline import ApplePipeline
except ImportError:
    from src.camera.factory import create_camera  # type: ignore
    from src.detection.detector import AppleDetector  # type: ignore
    from src.classification.classifier import AppleClassifier  # type: ignore
    from src.pipeline import ApplePipeline  # type: ignore


def parse_args():
    parser = argparse.ArgumentParser(description="Apple Detector - Pipeline desacoplado")
    parser.add_argument("--camera", type=str, default="webcam", choices=["webcam", "usb", "file"],
                        help="Fuente de video: webcam (nativa laptop), usb (externa) o file (video en disco)")
    parser.add_argument("--camera-index", type=int, default=None,
                        help="Override del índice de cámara (por defecto: webcam=0, usb=1)")
    parser.add_argument("--path", type=str, default="", help="Ruta del video para --camera file")
    parser.add_argument("--loop", action="store_true", help="Repetir el video en bucle (solo --camera file)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--classifier", type=str, default="models/apple_classifier.pt",
                        help="Path del modelo clasificador entrenado (.pt)")
    parser.add_argument("--conf", type=float, default=0.35, help="Conf threshold detector")
    parser.add_argument("--no-display", action="store_true", help="No mostrar ventana (para tests/cinta)")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Crear cámara desacoplada vía factory
    if args.camera == "file":
        if not args.path:
            print("ERROR: --path requerido para --camera file (ej: --path videos/cinta.mp4)")
            return
        cam_config = {"type": "file", "path": args.path, "loop": args.loop}
    else:
        # webcam (índice 0) | usb (índice 1); --camera-index sobreescribe
        cam_config = {"type": args.camera, "camera_index": args.camera_index}

    camera = create_camera(cam_config)

    if not camera.is_opened():
        print(f"No se pudo abrir la cámara: {cam_config}")
        print("Tips:")
        print("  - Linux: revisa cámaras disponibles con `ls /dev/video*`")
        print("  - Si webcam y usb están invertidas, prueba --camera-index 0 o 1")
        print("  - Sin cámara a mano: --camera file --path tu_video.mp4")
        return

    print(f"Cámara iniciada: {camera.get_config()}")
    print("Presiona 'q' para salir.")

    # 2. Pipeline desacoplado (YOLO fijo + ByteTrack interno)
    detector = AppleDetector(model_path=args.model, conf_threshold=args.conf)
    try:
        classifier = AppleClassifier(model_path=args.classifier)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
        return
    pipeline = ApplePipeline(detector=detector, classifier=classifier)

    print(f"Detector: YOLO {args.model}")
    print(f"Classifier: {args.classifier}")
    print(f"Tracker: ByteTrack (interno de YOLO)")

    while True:
        frame = camera.read()
        if frame is None:
            print("No se pudo obtener frame (fin de video o cámara desconectada).")
            break

        annotated, detections = pipeline.process(frame)

        if not args.no_display:
            cv2.imshow("Apple Detector - Pipeline", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            # Modo cinta: solo log cada 30 frames para no spamear
            if len(detections) > 0:
                for d in detections:
                    print(f"ID:{d.tracker_id} {d.class_name} {d.confidence:.2f} bbox=({d.x1},{d.y1},{d.x2},{d.y2})")

    camera.release()
    if not args.no_display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
