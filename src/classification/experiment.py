"""Shared experiment provenance, safe checkpoints, metrics and export."""

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .architectures import build_model, build_transform, validate_config
    from .fixed_dataset import ROOT, sha256
except ImportError:
    from architectures import build_model, build_transform, validate_config
    from fixed_dataset import ROOT, sha256


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def environment():
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "torchvision", "numpy", "pillow", "scikit-learn", "scipy", "matplotlib", "opencv-python")}
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    try:
        commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        commit, status = None, "unavailable"
    source = {p.relative_to(ROOT).as_posix(): sha256(p)
              for p in (ROOT / "src/classification").glob("*.py")}
    return {"python": platform.python_version(), "platform": platform.platform(),
            "versions": versions, "git_commit": commit, "git_status": status,
            "source_sha256": source, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "determinism": "seeded; deterministic algorithms warn_only; cross-platform bitwise identity not guaranteed"}


def choose_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    return torch.device("cuda" if name == "cuda" or name == "auto" and torch.cuda.is_available() else "cpu")


def class_weights(rows):
    counts = np.bincount([int(r["etiqueta"]) for r in rows], minlength=2)
    if np.any(counts == 0):
        raise ValueError("Training must include both classes")
    return (len(rows) / (2 * counts)).tolist(), counts.tolist()


def run_epoch(model, loader, device, weights, optimizer=None):
    model.train(optimizer is not None)
    numerator = denominator = correct = total = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            # Sum weighted losses / sum sample weights: exact epoch weighted CE,
            # independent of batch composition (unlike mean(batch_mean * batch_size)).
            loss_sum = F.cross_entropy(logits, labels, weight=weights, reduction="sum")
            batch_weight = weights[labels].sum()
            if optimizer is not None:
                (loss_sum / batch_weight).backward()
                optimizer.step()
            numerator += loss_sum.item()
            denominator += batch_weight.item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.numel()
    return {"loss": numerator / denominator, "accuracy": correct / total}


def load_checkpoint(path, device="cpu"):
    path = Path(path)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Expected new experimental state_dict checkpoint")
    config = checkpoint["config"]
    sidecar = path.with_name(path.stem + "_config.json")
    if not sidecar.exists():
        raise ValueError("Checkpoint configuration sidecar is required")
    external = json.loads(sidecar.read_text(encoding="utf-8"))
    if external != config or config_hash(config) != checkpoint["config_sha256"]:
        raise ValueError("Checkpoint and preprocessing configuration disagree")
    validate_config(config)
    if config.get("preprocessing_version") != 1:
        raise ValueError("Unknown preprocessing implementation version")
    model = build_model(config["arch"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, config, checkpoint


def classification_metrics(truth, predicted):
    cm = np.zeros((2, 2), dtype=int)
    for true, pred in zip(truth, predicted):
        cm[true, pred] += 1
    n = int(cm.sum())
    if not n:
        raise ValueError("Empty evaluation dataset")
    def ratio(a, b):
        return float(a / b) if b else 0.0
    per_class = {}
    for i, label in enumerate(("fresh", "rotten")):
        tp, fn, fp = int(cm[i, i]), int(cm[i].sum() - cm[i, i]), int(cm[:, i].sum() - cm[i, i])
        tn = n - tp - fn - fp
        precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
        per_class[label] = {"precision": precision, "recall": recall,
                            "f1": ratio(2 * precision * recall, precision + recall),
                            "specificity": ratio(tn, tn + fp), "support": tp + fn}
    return {"accuracy": float(cm.trace() / n), "per_class": per_class,
            "f1_macro": sum(c["f1"] for c in per_class.values()) / 2,
            "balanced_accuracy": sum(c["recall"] for c in per_class.values()) / 2,
            "specificity": per_class["rotten"]["specificity"], "positive_class": "rotten",
            "confusion_matrix": cm.tolist(), "matrix_order": ["fresh", "rotten"],
            "errors": int(n - cm.trace()), "samples": n, "zero_division": 0,
            "unit": "image content, not independent physical fruit"}


def predict_rows(model, loader, dataset, device):
    by_path = {str(path): row for (path, _), row in zip(dataset.samples, dataset.rows)}
    rows = []
    model.eval()
    with torch.inference_mode():
        for images, labels, paths in loader:
            probabilities = model(images.to(device)).softmax(1).cpu()
            for label, path, probs in zip(labels.tolist(), paths, probabilities.tolist()):
                pred = int(probs[1] > probs[0])
                row = by_path[path]
                rows.append({"ruta_relativa": row["ruta_relativa"], "id_grupo": row["id_grupo"],
                             "true_label": label, "true_class": ("fresh", "rotten")[label],
                             "predicted_label": pred, "predicted_class": ("fresh", "rotten")[pred],
                             "prob_fresh": probs[0], "prob_rotten": probs[1]})
    return rows


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_onnx(model, config, path):
    path = Path(path)
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(f"Refusing to overwrite ONNX artifact: {path}")
    size = config["input_size"]
    device = next(model.parameters()).device
    dummy = torch.zeros(1, 3, size, size, device=device)
    model.eval()
    torch.onnx.export(model, dummy, str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    save_json(path.with_suffix(".json"), {"input_shape": [None, 3, size, size],
                                         "preprocessing_external": True, "config": config,
                                         "config_sha256": config_hash(config)})
