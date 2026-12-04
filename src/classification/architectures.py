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
from torchvision import models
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
        "eval_resize": 256,
        "eval_center_crop": True,
    },
    "resnet18": {
        "input_size": 224,
        "color": "rgb",
        "pretrained": True,
        "normalize": "imagenet",
        "eval_resize": 256,
        "eval_center_crop": True,
    },
    "efficientnet": {
        "input_size": 224,
        "color": "rgb",
        "pretrained": True,
        "normalize": "imagenet",
    },
}

# Both experiments instantiate the exact same CustomCNN, not an ImageNet RGB branch.
ARCH_CONFIG["custom_hsv"] = dict(ARCH_CONFIG["custom"])
ARCH_CONFIG["custom_rgb"] = {**ARCH_CONFIG["custom"], "color": "rgb"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RGB2HSV:
    """Pillow HSV uint8; H,S,V / 255 via ToTensor (not OpenCV H / 179)."""

    def __call__(self, img):
        return img.convert("HSV")


def build_transform(arch_cfg: dict, train: bool = False):
    """Transforms para una arquitectura dada.

    - normalize=None: Resize(input_size) -> [aumentación RGB] -> [HSV] -> ToTensor.
      CustomCNN RGB/HSV difieren únicamente en la conversión final de color.
    - normalize="imagenet": pipeline RGB224 para arquitecturas preentrenadas.
    Usado por train.py y por AppleClassifier (vía el sidecar _config.json)
    para garantizar sincronía exacta entre entrenamiento e inferencia.
    """
    size = arch_cfg["input_size"]
    if arch_cfg["normalize"] is None:
        ops = [transforms.Resize((size, size))]
        if train:
            ops += [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ]
        if arch_cfg["color"] == "hsv":
            ops.append(RGB2HSV())
        ops.append(transforms.ToTensor())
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
    spatial = ([transforms.Resize(arch_cfg["eval_resize"]), transforms.CenterCrop(size)]
               if arch_cfg.get("eval_center_crop") else [transforms.Resize((size, size))])
    return transforms.Compose(spatial + [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CustomCNN(nn.Module):
    """CNN propia desde cero (sin pesos preentrenados).

    Espejo fiel del prototipo Keras:
      Conv2D(32,3)+ReLU -> MaxPool -> Conv2D(64,3)+ReLU -> MaxPool ->
      Conv2D(128,3)+ReLU -> MaxPool -> Flatten -> Dense(128,relu) ->
      Dropout(0.5) -> Dense(num_classes)
    Entrada: 3x128x128 (RGB o HSV escalado a [0,1]).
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


def build_model(arch, num_classes=2, pretrained=True):
    if arch in ("custom", "custom_hsv", "custom_rgb"):
        return CustomCNN(num_classes)
    if arch == "mobilenet":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "efficientnet":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return model


def validate_config(config):
    """Reject incompatible preprocessing rather than guessing from a filename."""
    arch = config["arch"]
    if arch not in ARCH_CONFIG:
        raise ValueError(f"Unknown architecture: {arch}")
    for key in ("input_size", "color", "normalize"):
        if config.get(key) != ARCH_CONFIG[arch][key]:
            raise ValueError(f"Incompatible {key} for {arch}")
    if config.get("classes") != ["fresh", "rotten"]:
        raise ValueError("Class order must be fresh=0, rotten=1")
    if config.get("normalize") == "imagenet":
        if config.get("mean") != IMAGENET_MEAN or config.get("std") != IMAGENET_STD:
            raise ValueError("ImageNet normalization mismatch")
