"""Tests of orchestration only; no model training or dataset pixels."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_thesis_training as runner


class RunnerTests(unittest.TestCase):
    def test_requested_order_is_seed_interleaved(self):
        self.assertEqual([r[0] for r in runner.ORDER], [f"E{i}_S{s}" for s in (42, 43, 44) for i in (1, 2, 3)])

    def test_command_uses_real_cli_and_no_resume_or_smoke(self):
        from src.classification.train import parse_args
        for run_id, arch, seed in runner.ORDER:
            argv = runner.command(arch, seed, runner.BASE / run_id)
            args = parse_args(argv[4:])
            self.assertEqual((args.arch, args.train_seed, args.epochs, args.batch, args.lr), (arch, seed, 30, 32, 0.001))
            self.assertEqual((args.device, args.workers, args.smoke_test), ("cpu", 0, False))
            self.assertNotIn("--checkpoint", argv)
            self.assertNotIn("--confirm-final-test", argv)

    def test_atomic_files_and_ledger_have_all_pending_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            docs = root / "docs"
            docs.mkdir()
            state = {"executor_status": "preparada", "runs": [
                {"run_id": rid, "arch": arch, "seed": seed, "attempt": 1,
                 "status": "pendiente", "phase": "pendiente", "epochs_completed": 0}
                for rid, arch, seed in runner.ORDER]}
            with patch.object(runner, "STATE", root / "state.json"), patch.object(runner, "DOCS", docs):
                runner.save(state)
                self.assertEqual(len(json.loads((root / "state.json").read_text())["runs"]), 9)
                with (docs / "training_runs.csv").open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([r["status"] for r in rows], ["pendiente"] * 9)
                self.assertIn("Test no evaluado", (docs / "09B_registro_entrenamientos.md").read_text(encoding="utf-8"))
                self.assertFalse(list(root.glob("*.tmp")))

    def test_logged_child_updates_epoch_and_preserves_console(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, "save"):
            log = Path(folder) / "console.log"
            record = {}
            seconds = runner.run_logged([sys.executable, "-B", "-c", "print({'epoch': 1, 'val_acc': 0.5})"], log, record, {}, training=True)
            self.assertEqual(record["epochs_completed"], 1)
            self.assertIsNone(record["child_pid"])
            self.assertGreater(seconds, 0)
            self.assertIn("'val_acc': 0.5", log.read_text())
            with self.assertRaises(FileExistsError):
                runner.run_logged([sys.executable, "-c", "pass"], log, {}, {})

    def test_child_failure_is_not_silently_completed(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, "save"):
            with self.assertRaises(subprocess.CalledProcessError):
                runner.run_logged([sys.executable, "-B", "-c", "raise RuntimeError('unit-test failure')"], Path(folder) / "failed.log", {}, {})

    def test_current_process_is_detected(self):
        self.assertTrue(runner.pid_alive(os.getpid()))
        self.assertFalse(runner.pid_alive(None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
