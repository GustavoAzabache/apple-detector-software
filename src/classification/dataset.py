from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset

# Mapeo: freshapples -> 0 (fresh), rottenapples -> 1 (rotten)
CLASS_MAP = {"freshapples": 0, "rottenapples": 1}
ID_TO_NAME = {0: "fresh", 1: "rotten"}


class AppleDataset(Dataset):
    def __init__(self, root: Path, split: str = "Train", transform=None):
        """
        root: Path("dataset")
        split: Train o Test
        """
        self.root = Path(root) / split
        self.transform = transform
        self.samples = []
        for class_dir in self.root.iterdir():
            if not class_dir.is_dir():
                continue
            label = CLASS_MAP.get(class_dir.name)
            if label is None:
                continue
            for img_path in class_dir.rglob("*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            # Unifica RGBA -> RGB con fondo blanco
            if img.mode == "RGBA":
                bg = Image.new("RGB", img.size, (255, 255, 255))
                bg.paste(img, mask=img.split()[3])
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")

            if self.transform:
                img = self.transform(img)

        return img, label, str(path)
