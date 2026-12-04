import json
import sys
import warnings
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

# Asegura que el módulo de las arquitecturas sea importable para torch.load
# (el checkpoint guarda CustomCNN como "architectures.CustomCNN")
_cls_dir = str(Path(__file__).resolve().parent)
if _cls_dir not in sys.path:
    sys.path.insert(0, _cls_dir)
try:
    import architectures  # noqa: F401  — registra la clase para el unpickle
except ImportError:
    pass


class AppleClassifier:
    """
    Clasificador fresh/rotten con modelo entrenado — ÚNICO clasificador funcional.

    - Carga obligatoria: sin checkpoint el sistema no arranca (error claro, sin fallbacks).
    - Nuevos checkpoints: state_dict + configuración verificada.
    - Compatibilidad con modelos completos históricos de fuentes confiables.
    """

    CLASSES = ["fresh", "rotten"]
    DEFAULT_MODEL_PATH = "models/apple_classifier.pt"

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"No existe el modelo clasificador: {model_path}\n"
                "Entrénalo con: python src/classification/train.py\n"
                "O indica otro checkpoint con: --classifier RUTA"
            )
        self._model = None
        self._transform = None
        self._load_model(model_path)

    def _load_model(self, path: str):
        import torch
        import pickle
        from architectures import CustomCNN, build_transform, validate_config
        from experiment import load_checkpoint
        from torchvision import transforms

        # New checkpoints use weights_only=True; only historical full modules need pickle.
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
        except pickle.UnpicklingError:
            warnings.warn("Checkpoint histórico completo: cargar solo archivos de confianza", UserWarning)
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict):
            self._model, self.config, _ = load_checkpoint(path, self.device)
            inner = build_transform(self.config, train=False)
            self._transform = transforms.Compose([transforms.ToPILImage(), inner])
        else:
            if not isinstance(ckpt, torch.nn.Module):
                raise ValueError("Checkpoint no reconocido")
            self._model = ckpt.to(self.device)
            sidecar = Path(path).with_name(Path(path).stem + "_config.json")
            if not sidecar.exists() and (isinstance(ckpt, CustomCNN) or ckpt.__class__.__name__ == "CustomCNN"):
                raise ValueError("CustomCNN histórico sin configuración: no se puede inferir RGB/HSV de los pesos")
            if sidecar.exists():
                self.config = json.loads(sidecar.read_text(encoding="utf-8"))
                validate_config(self.config)
            else:
                warnings.warn("Modelo histórico sin sidecar: RGB224 ImageNet no verificado", UserWarning)
                self.config = {"input_size": 224, "color": "rgb", "normalize": "imagenet"}
            self._transform = self._build_transform_from_sidecar(path)
        self._model.eval()
        size = self.config["input_size"]
        with torch.inference_mode():
            output = self._model(torch.zeros(1, 3, size, size, device=self.device))
        if tuple(output.shape) != (1, 2):
            raise ValueError("Checkpoint incompatible con entrada/configuración y dos clases")
        print(f"[AppleClassifier] Modelo cargado desde {path}")

    def _build_transform_from_sidecar(self, model_path: str):
        """Transform según el sidecar <checkpoint>_config.json (sincronía train<->inferencia).

        Si el sidecar no existe (checkpoints antiguos), usa el pipeline clásico
        RGB 224 + normalización ImageNet (compatibilidad retro).
        """
        from architectures import ARCH_CONFIG, build_transform

        sidecar = Path(model_path).with_name(Path(model_path).stem + "_config.json")
        if sidecar.exists():
            cfg = json.loads(sidecar.read_text(encoding="utf-8"))
            print(f"[AppleClassifier] Config desde {sidecar.name}: "
                  f"arch={cfg.get('arch')} color={cfg.get('color')} "
                  f"input={cfg.get('input_size')}x{cfg.get('input_size')}")
            # predict() entrega numpy RGB; ToPILImage adapta la entrada al pipeline
            from torchvision import transforms as _tf
            inner = build_transform(cfg, train=False)
            return _tf.Compose([_tf.ToPILImage()] + list(inner.transforms))

        print("[AppleClassifier] Sin sidecar _config.json: usando transform por defecto (RGB 224 + ImageNet)")
        from torchvision import transforms
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def predict(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        """Retorna (label, confidence) para crop BGR. Único camino: modelo entrenado."""
        import torch
        import torch.nn.functional as F

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        tensor = self._transform(rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self._model(tensor)
            probs = F.softmax(logits, dim=1)
            conf, pred = torch.max(probs, dim=1)
            label = self.CLASSES[int(pred.item())]
            return label, float(conf.item())

    def _predict_heuristic(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        """
        DESCONECTADO — baseline heurístico HSV, conservado para comparación futura.
        Ningún camino del sistema lo llama: el único clasificador funcional es el modelo entrenado.
        """
        if crop_bgr.size == 0:
            return "fresh", 0.5
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        # Máscara de píxeles oscuros/marrones (podrido)
        # Marrón ~ H 10-20, S alta, V media-baja + negros
        lower_brown = np.array([8, 50, 20])
        upper_brown = np.array([20, 255, 150])
        lower_dark = np.array([0, 0, 0])
        upper_dark = np.array([180, 255, 50])

        mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)
        mask_dark = cv2.inRange(hsv, lower_dark, upper_dark)
        mask_rotten = cv2.bitwise_or(mask_brown, mask_dark)

        total = crop_bgr.shape[0] * crop_bgr.shape[1]
        rotten_ratio = cv2.countNonZero(mask_rotten) / max(total, 1)

        # Umbral empírico
        if rotten_ratio > 0.12:
            conf = min(0.55 + rotten_ratio, 0.95)
            return "rotten", float(conf)
        else:
            conf = min(0.60 + (0.12 - rotten_ratio), 0.95)
            return "fresh", float(conf)
