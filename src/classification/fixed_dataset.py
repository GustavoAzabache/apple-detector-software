"""Frozen split reader: no splitting RNG and no image-level resampling."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class FixedPartitions:
    def __init__(self, manifest=None, grouped_dir=None, root=ROOT):
        self.root = Path(root).resolve()
        self.manifest = Path(manifest or ROOT / "docs/tesis/split_manifest.csv").resolve()
        summary_path = self.manifest.with_name("split_summary.json")
        self.summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.manifest_sha256 = sha256(self.manifest)
        if self.manifest_sha256 != self.summary["manifest_sha256"]:
            raise ValueError("Frozen manifest SHA256 mismatch")
        self.split_seed = self.summary["split_seed"]
        rows = read_csv(self.manifest)
        if len({r["ruta_relativa"] for r in rows}) != len(rows):
            raise ValueError("Duplicate paths in master manifest")
        seen = {field: defaultdict(set) for field in ("id_grupo", "sha256", "sha256_rgb")}
        self.rows = {split: [] for split in SPLITS}
        for row in rows:
            split = row["nueva_particion"]
            if split not in (*SPLITS, "excluded"):
                raise ValueError(f"Unknown partition: {split}")
            if row["clase"] not in ("fresh", "rotten") or int(row["etiqueta"]) != (row["clase"] == "rotten"):
                raise ValueError("Invalid class/label mapping")
            if split in SPLITS:
                if not row["id_grupo"]:
                    raise ValueError("Unresolved group in assigned data")
                for field, buckets in seen.items():
                    buckets[row[field]].add(split)
                if row["incluir"] == "True":
                    self.rows[split].append(row)
            elif row["incluir"] == "True":
                raise ValueError("Excluded image marked active")
        if any(len(splits) > 1 for buckets in seen.values() for splits in buckets.values()):
            raise ValueError("Shared groups or exact hashes between partitions")
        for split, values in self.rows.items():
            if set(Counter(int(r["etiqueta"]) for r in values)) != {0, 1}:
                raise ValueError(f"Missing class in {split}")
            if len({r["sha256_rgb"] for r in values}) != len(values):
                raise ValueError(f"Active duplicate RGB in {split}")
            for row in values:
                if not (self.root / row["ruta_relativa"]).resolve().is_relative_to(self.root / "dataset"):
                    raise ValueError("Image path outside original dataset")
            if grouped_dir is not None and read_csv(Path(grouped_dir) / f"{split}.csv") != values:
                raise ValueError(f"Grouped CSV disagrees with master manifest: {split}")

    def dataset(self, split, transform=None):
        return FixedAppleDataset(self.root, self.rows[split], transform)


class FixedAppleDataset(Dataset):
    def __init__(self, root, rows, transform=None):
        self.root, self.rows, self.transform = Path(root), list(rows), transform
        self.samples = [(self.root / r["ruta_relativa"], int(r["etiqueta"])) for r in self.rows]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        if sha256(path) != self.rows[index]["sha256"]:
            raise ValueError(f"Original image hash mismatch: {path}")
        with Image.open(path) as image:
            image.load()
            if image.mode == "RGBA":
                rgb = Image.new("RGB", image.size, "white")
                rgb.paste(image, mask=image.getchannel("A"))
            else:
                rgb = image.convert("RGB")
        return self.transform(rgb) if self.transform else rgb, label, str(path)
