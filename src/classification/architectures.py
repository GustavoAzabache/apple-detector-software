"""Arquitecturas del clasificador fresh/rotten.

- CustomCNN: modelo propio entrenado desde cero (diseño equivalente al
  prototipo Proyecto_Pevico/modelo_cnn.py, portado de Keras a PyTorch).
  Entrada: HSV 128x128 (representación de color propia).
- Las demás (mobilenet/resnet18/efficientnet): baselines con transfer
  learning (ImageNet), entrada RGB 224x224 + normalización ImageNet.

ARCH_CONFIG es la fuente de verdad de la sincronía train <-> inferencia:
train.py la usa para armar los transforms y AppleClassifier la lee desde
el sidecar <checkpoint>_config.json al cargar el modelo.
"""

import torch.nn as nn
from torchvision import transforms

ARCH_CONFIG = {
    "custom": {
        "input_size": 128,
        "color": "hsv",
        "pretrained": False,
        "normalize": None,  # sin normalización ImageNet (entrada HSV)
    },
    "mobilenet": {
        "input_size": 224,
        "color": "rgb",
        "pretrained": True,
        "normalize": "imagenet",
    },
    "resnet18": {
        "input_size": 224,
        "color": "rgb",
        "pretrained": True,
        "normalize": "imagenet",
    },
    "efficientnet": {
        "input_size": 224,
        "color": "rgb",
        "pretrained": True,
        "normalize": "imagenet",
    },
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RGB2HSV:
    """PIL RGB -> PIL HSV (misma representación del prototipo cv2.COLOR_RGB2HSV)."""

    def __call__(self, img):
        return img.convert("HSV")


def build_transform(arch_cfg: dict, train: bool = False):
    """Transforms para una arquitectura dada.

    - color "hsv":  Resize(input_size) -> [aumentación] -> HSV -> ToTensor
      (sin normalización ImageNet: la entrada es el espacio de color HSV)
    - color "rgb":  pipeline clásico con normalización ImageNet
    Usado por train.py y por AppleClassifier (vía el sidecar _config.json)
    para garantizar sincronía exacta entre entrenamiento e inferencia.
    """
    size = arch_cfg["input_size"]
    if arch_cfg["color"] == "hsv":
        ops = [transforms.Resize((size, size))]
        if train:
            ops += [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ]
        ops += [RGB2HSV(), transforms.ToTensor()]
        return transforms.Compose(ops)

    if train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CustomCNN(nn.Module):
    """CNN propia desde cero (sin pesos preentrenados).

    Espejo fiel del prototipo Keras:
      Conv2D(32,3)+ReLU -> MaxPool -> Conv2D(64,3)+ReLU -> MaxPool ->
      Conv2D(128,3)+ReLU -> MaxPool -> Flatten -> Dense(128,relu) ->
      Dropout(0.5) -> Dense(num_classes)
    Entrada: 3x128x128 (HSV escalado a [0,1]).
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, 128),  # 128px -> 3 pool -> 14x14
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
