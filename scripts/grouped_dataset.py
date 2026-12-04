"""Read the frozen manifests without copying images or resplitting groups."""

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


class GroupedAppleDataset:
    """Map-style dataset compatible with torch DataLoader; transform is caller-owned.

    No training seed is accepted. Samples are exactly those frozen in the protocol.
    Run create_group_split.py --verify-only before a new experimental campaign.
    """

    def __init__(self, split="train", transform=None):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        self.transform = transform
        summary = json.loads((ROOT / "docs/tesis/split_summary.json").read_text(encoding="utf-8"))
        manifest = ROOT / "docs/tesis/split_manifest.csv"
        self.manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if self.manifest_sha256 != summary["manifest_sha256"]:
            raise ValueError("Frozen manifest fingerprint mismatch")
        with manifest.open(encoding="utf-8", newline="") as stream:
            expected = [r for r in csv.DictReader(stream)
                        if r["incluir"] == "True" and r["nueva_particion"] == split]
        with (ROOT / "dataset_grouped" / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        if self.rows != expected:
            raise ValueError("Partition CSV disagrees with frozen master manifest")
        self.samples = [(ROOT / r["ruta_relativa"], int(r["etiqueta"])) for r in self.rows]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.rows[index]["sha256"]:
            raise ValueError(f"Original image changed: {path}")
        with Image.open(path) as image:
            image.load()
            if image.mode == "RGBA":
                rgb = Image.new("RGB", image.size, "white")
                rgb.paste(image, mask=image.getchannel("A"))
            else:
                rgb = image.convert("RGB")
        if self.transform:
            rgb = self.transform(rgb)
        return rgb, label, str(path)
