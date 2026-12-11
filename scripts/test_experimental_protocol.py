"""CPU smoke/regression suite. Reads training pixels only; no final-test inference.

Saves the exact executed commands and results under docs/tesis.
"""

import copy
import csv
import json
import subprocess
import sys
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from torchvision import transforms, models

from src.classification.architectures import ARCH_CONFIG, CustomCNN, build_model, build_transform, validate_config
from src.classification.classifier import AppleClassifier
from src.classification.experiment import (class_weights, classification_metrics, config_hash,
                                           export_onnx, load_checkpoint, seed_everything, sha256)
from src.classification.fixed_dataset import FixedPartitions

RUN_ROOT = ROOT / "runs" / ("protocol_smoke_" + uuid.uuid4().hex[:10])
COMMANDS = []


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.partitions = FixedPartitions(grouped_dir=ROOT / "dataset_grouped")
        cls.image = cls.partitions.dataset("train")[0][0]

    def test_original_architecture_unchanged(self):
        model = CustomCNN()
        self.assertEqual(sum(isinstance(m, torch.nn.Conv2d) for m in model.modules()), 3)
        self.assertEqual(sum(isinstance(m, torch.nn.MaxPool2d) for m in model.modules()), 3)
        self.assertEqual(sum(isinstance(m, torch.nn.Linear) for m in model.modules()), 2)
        self.assertEqual([m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)], [0.5])
        with torch.inference_mode():
            self.assertEqual(tuple(model.features(torch.zeros(2, 3, 128, 128)).shape), (2, 128, 14, 14))
            self.assertEqual(tuple(model(torch.zeros(2, 3, 128, 128)).shape), (2, 2))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 3304898)

    def test_identical_initial_weights_rgb_hsv(self):
        seed_everything(17)
        hsv = build_model("custom_hsv").state_dict()
        seed_everything(17)
        rgb = build_model("custom_rgb").state_dict()
        self.assertTrue(all(torch.equal(hsv[k], rgb[k]) for k in hsv))

    def test_rgb_hsv_shapes_ranges_and_augmentation_parity(self):
        rgb_transform = build_transform(ARCH_CONFIG["custom_rgb"], train=True)
        hsv_transform = build_transform(ARCH_CONFIG["custom_hsv"], train=True)
        self.assertEqual([repr(t) for t in rgb_transform.transforms[:-1]],
                         [repr(t) for t in hsv_transform.transforms[:-2]])
        seed_everything(91)
        rgb = rgb_transform(self.image)
        seed_everything(91)
        hsv = hsv_transform(self.image)
        expected = transforms.ToTensor()(transforms.ToPILImage()(rgb).convert("HSV"))
        self.assertTrue(torch.equal(hsv, expected))
        for tensor in (rgb, hsv):
            self.assertEqual(tuple(tensor.shape), (3, 128, 128))
            self.assertGreaterEqual(tensor.min().item(), 0)
            self.assertLessEqual(tensor.max().item(), 1)
        self.assertFalse(torch.equal(rgb, hsv))

    def test_pillow_hsv_encoding_known_primary_colors(self):
        image = Image.new("RGB", (128, 128), (0, 255, 0))
        tensor = build_transform(ARCH_CONFIG["custom_hsv"])(image)
        self.assertTrue(torch.allclose(tensor[:, 0, 0], torch.tensor([85 / 255, 1., 1.])))

    def test_partition_is_independent_of_training_seed(self):
        seed_everything(1)
        a = FixedPartitions()
        seed_everything(777)
        b = FixedPartitions()
        self.assertEqual(a.rows, b.rows)
        self.assertEqual(a.manifest_sha256, b.manifest_sha256)
        self.assertEqual(a.split_seed, 42)
        self.assertEqual({s: len(v) for s, v in a.rows.items()}, {"train": 1881, "val": 405, "test": 405})

    def test_train_only_class_weights(self):
        weights, counts = class_weights(self.partitions.rows["train"])
        self.assertEqual(counts, [666, 1215])
        self.assertEqual(weights, [1881 / (2 * 666), 1881 / (2 * 1215)])

    def test_mobilenet_dimensions_and_official_eval_preprocessing(self):
        model = build_model("mobilenet", pretrained=False).eval()
        transform = build_transform(ARCH_CONFIG["mobilenet"])
        sample = transform(self.image)
        expected = models.MobileNet_V3_Small_Weights.DEFAULT.transforms()(self.image)
        self.assertTrue(torch.equal(sample, expected))
        with torch.inference_mode():
            self.assertEqual(tuple(model(sample.unsqueeze(0)).shape), (1, 2))

    def test_metrics_against_known_counts_and_sklearn(self):
        truth, pred = [0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 0, 1, 1, 1]
        result = classification_metrics(truth, pred)
        self.assertEqual(result["confusion_matrix"], [[2, 1], [1, 3]])
        self.assertEqual(result["errors"], 2)
        self.assertAlmostEqual(result["specificity"], 2 / 3)
        self.assertAlmostEqual(result["balanced_accuracy"], balanced_accuracy_score(truth, pred))
        self.assertAlmostEqual(result["f1_macro"], f1_score(truth, pred, average="macro"))
        self.assertEqual(classification_metrics([0, 1], [0, 0])["per_class"]["rotten"]["precision"], 0)

    def test_incompatible_custom_rgb_config_rejected(self):
        cfg = {**ARCH_CONFIG["custom_rgb"], "arch": "custom_rgb", "classes": ["fresh", "rotten"]}
        validate_config(cfg)
        cfg["input_size"] = 224
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_smoke_cli_checkpoint_eval_and_inference(self):
        for arch in ("custom_hsv", "custom_rgb", "mobilenet"):
            out = RUN_ROOT / arch
            command = [sys.executable, "-B", "src/classification/train.py", "--arch", arch,
                       "--run-dir", str(out.relative_to(ROOT)), "--train-seed", "123",
                       "--batch", "2", "--device", "cpu", "--smoke-test"]
            completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
            COMMANDS.append({"argv": command, "stdout": completed.stdout, "stderr": completed.stderr})
            checkpoint = out / "best.pt"
            model, config, saved = load_checkpoint(checkpoint)
            self.assertEqual(saved["epoch"], 1)
            self.assertEqual(config["split_seed"], 42)
            self.assertEqual(config["train_seed"], 123)
            self.assertEqual(config["class_weight_counts_full_train"], [666, 1215])
            self.assertFalse(config["test_evaluated"])
            self.assertTrue(config["smoke_test"])
            self.assertEqual(config["config_sha256"] if "config_sha256" in config else config_hash(config), saved["config_sha256"])
            allowed = {r["ruta_relativa"] for r in self.partitions.rows["train"]}
            self.assertTrue(set(config["used_train_paths"] + config["used_validation_paths"]) <= allowed)
            with (out / "history.csv").open(newline="", encoding="utf-8") as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual(len(history), 1)
            for key in ("train_loss", "train_acc", "val_loss", "val_acc", "lr", "lr_next", "duration_seconds"):
                self.assertTrue(np.isfinite(float(history[0][key])))
            self.assertTrue((out / "curves.png").exists())
            self.assertTrue((out / "training_summary.json").exists())
            # Separate process exercises standalone evaluation; ONLY train-only smoke rows.
            evaluation = out / "evaluation_train_only"
            command = [sys.executable, "-B", "src/classification/evaluate.py", "--checkpoint", str(checkpoint.relative_to(ROOT)),
                       "--split", "train", "--output-dir", str(evaluation.relative_to(ROOT)), "--device", "cpu", "--batch", "2"]
            completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
            COMMANDS.append({"argv": command, "stdout": completed.stdout, "stderr": completed.stderr})
            metrics = json.loads((evaluation / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["samples"], 4)
            self.assertTrue(metrics["smoke_test"])
            with (evaluation / "predictions.csv").open(encoding="utf-8", newline="") as stream:
                predictions = list(csv.DictReader(stream))
            self.assertTrue({r["ruta_relativa"] for r in predictions} <= allowed)
            for row in predictions:
                self.assertTrue(row["id_grupo"])
                self.assertAlmostEqual(float(row["prob_fresh"]) + float(row["prob_rotten"]), 1, places=6)
            classifier = AppleClassifier(str(checkpoint))
            rgb = np.array(self.image)
            expected_tensor = build_transform(config)(self.image)
            self.assertTrue(torch.equal(classifier._transform(rgb), expected_tensor))
            label, probability = classifier.predict(rgb[:, :, ::-1].copy())
            self.assertIn(label, ("fresh", "rotten"))
            self.assertTrue(0 <= probability <= 1)
            # Exporter is mocked because onnx is an optional, currently absent dependency.
            with patch("torch.onnx.export") as exporter:
                export_onnx(model, config, out / "shape_test.onnx")
                self.assertEqual(tuple(exporter.call_args.args[1].shape), (1, 3, config["input_size"], config["input_size"]))
            before = sha256(checkpoint)
            # Reusing a run directory must fail without altering the checkpoint.
            retry = subprocess.run(COMMANDS[-2]["argv"], cwd=ROOT, capture_output=True)
            self.assertNotEqual(retry.returncode, 0)
            self.assertEqual(sha256(checkpoint), before)
            # Corrupted or missing sidecars are rejected; keep original artifacts intact.
            sidecar = out / "best_config.json"
            original = sidecar.read_bytes()
            tampered = copy.deepcopy(config)
            tampered["color"] = "rgb" if config["color"] == "hsv" else "hsv"
            try:
                sidecar.write_text(json.dumps(tampered), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_checkpoint(checkpoint)
            finally:
                sidecar.write_bytes(original)
            command = [sys.executable, "-B", "src/classification/evaluate.py", "--checkpoint", str(checkpoint),
                       "--split", "test", "--confirm-final-test", "--output-dir", str(out / "forbidden_test")]
            rejected = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertFalse((out / "forbidden_test").exists())


if __name__ == "__main__":
    start = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ProtocolTests))
    summary = {"tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
               "success": result.wasSuccessful(), "duration_seconds": time.perf_counter() - start,
               "test_pixels_used": False, "validation_pixels_used": False,
               "smoke_root": str(RUN_ROOT.relative_to(ROOT)), "commands": COMMANDS,
               "note": "Smoke metrics are functional checks, not experimental model performance. ONNX exporter mocked; no ONNX runtime validation."}
    (ROOT / "docs/tesis/experimental_smoke_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.exit(0 if result.wasSuccessful() else 1)
