"""Sequential, durable 09B executor. Never evaluates Test or changes training code.

Run with env/Scripts/python.exe -B scripts/run_thesis_training.py.
Restarting skips completed runs; interrupted training is repeated in a NEW directory.
"""

import argparse
import ast
import csv
import ctypes
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = ROOT / "models/runs/tesis_v2"
DOCS = ROOT / "docs/tesis"
STATE = BASE / "execution_state.json"
PLAN_HASH = "d63435d13d44ba429fd6bde4badd66fed6d98b070c3c187ebb3d7663cb0e343a"
ORDER = [(f"E{i}_S{seed}", arch, seed) for seed in (42, 43, 44)
         for i, arch in ((1, "custom_hsv"), (2, "custom_rgb"), (3, "mobilenet"))]
FIELDS = ["run_id", "arch", "seed", "attempt", "status", "phase", "epochs_completed",
          "run_dir", "started_utc", "finished_utc", "training_seconds", "epoch_seconds_sum",
          "total_seconds", "best_epoch", "best_val_acc", "val_f1_macro", "val_recall_rotten",
          "total_parameters", "trainable_parameters", "manifest_sha256", "checkpoint_sha256",
          "console_log", "command", "failure_reason"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def atomic_text(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_json(path, data):
    atomic_text(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def preflight():
    import torch
    import torchvision
    from src.classification.fixed_dataset import FixedPartitions
    from src.classification.experiment import environment

    plan_path = DOCS / "experimental_plan.json"
    if sha(plan_path) != PLAN_HASH:
        raise ValueError("Frozen experimental plan changed; explicit review required")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    expected = {**plan["provenance_sha256"], **plan["verification"]["historical_checkpoint_sha256"]}
    expected["docs/tesis/experiment_commands.txt"] = plan["verification"]["command_validation"]["sha256"]
    bad = [name for name, digest in expected.items() if not (ROOT / name).is_file() or sha(ROOT / name) != digest]
    if bad:
        raise ValueError(f"Frozen source/manifests/historical artifacts differ: {bad}")
    if plan["status"] != "ready_for_nine_definitive_training_runs" or plan["verification"]["critical_inconsistencies"]:
        raise ValueError("09A does not approve definitive training")
    report = (DOCS / "09A_verificacion_previa.md").read_text(encoding="utf-8")
    if PLAN_HASH not in report or "21 pruebas aprobadas" not in report:
        raise ValueError("09A report does not match approved plan")
    current = environment()
    for name, version in plan["verification"]["environment"]["versions"].items():
        import importlib.metadata
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Dependency version changed: {name}")
    if platform.python_version() != plan["verification"]["environment"]["python"]:
        raise ValueError("Python version changed")
    if torch.__version__ != "2.14.0+cpu" or torchvision.__version__ != "0.29.0+cpu":
        raise ValueError("CPU PyTorch/torchvision build changed")
    if shutil.disk_usage(BASE if BASE.exists() else ROOT).free < 2 * 2**30:
        raise ValueError("Less than 2 GiB free; stopping before training")
    weights = plan["experiments"][2]
    if not Path(weights["weights_cache"]).is_file() or sha(weights["weights_cache"]) != weights["weights_sha256"]:
        raise ValueError("Official pretrained MobileNet weights missing or changed")
    partitions = FixedPartitions(grouped_dir=ROOT / "dataset_grouped")
    for split, rows in partitions.rows.items():
        counts = [sum(r["etiqueta"] == str(i) for r in rows) for i in (0, 1)]
        wanted = plan["dataset"]["counts"][split]
        if counts != [wanted["fresh"], wanted["rotten"]]:
            raise ValueError(f"Unexpected {split} counts")
    cfg = __import__("src.classification.architectures", fromlist=["ARCH_CONFIG"]).ARCH_CONFIG
    if {k: v for k, v in cfg["custom_hsv"].items() if k != "color"} != {k: v for k, v in cfg["custom_rgb"].items() if k != "color"}:
        raise ValueError("CustomCNN configurations differ beyond color")
    # Protect application modules too, without importing YOLO, cameras or pipeline.
    sources = sorted([*ROOT.joinpath("src").rglob("*.py"), Path(__file__),
                      ROOT / "scripts/run_thesis_training.ps1", ROOT / "scripts/test_thesis_runner.py"])
    current["source_sha256"].update({relative(p): sha(p) for p in sources})
    return plan, partitions, current


def command(arch, seed, run_dir):
    return [sys.executable, "-B", "-u", "src/classification/train.py", "--arch", arch,
            "--manifest", "docs/tesis/split_manifest.csv", "--grouped-dir", "dataset_grouped",
            "--train-seed", str(seed), "--epochs", "30", "--batch", "32", "--lr", "0.001",
            "--workers", "0", "--device", "cpu", "--run-dir", relative(run_dir)]


def save(state):
    state["updated_utc"] = utc()
    atomic_json(STATE, state)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(state["runs"])
    atomic_text(DOCS / "training_runs.csv", stream.getvalue())
    latest = {row["run_id"]: row for row in state["runs"]}
    lines = ["# 09B — Registro de entrenamientos definitivos", "",
             f"Actualización UTC: {state['updated_utc']}. Estado del ejecutor: **{state['executor_status']}**.", "",
             "Objetivo: clasificar el estado de conservación observable de manzanas mediante imágenes digitales.",
             "**Test no evaluado.** Entrenamiento y comprobación final usan exclusivamente train/val congelados.", "",
             "## Protocolo y autorización", "",
             "09A fue satisfactoria (21 pruebas aprobadas). Se contrastan sus huellas antes de cada corrida; no se repiten auditorías ni smoke.",
             "Antes del primer lanzamiento se aprobaron seis pruebas nuevas del ejecutor (orden, CLI, persistencia, logs, errores y detección de procesos), sin entrenar modelos ni leer píxeles.",
             "El Prompt 9B autoriza cambiar únicamente el orden (por semilla) y las rutas a `models/runs/tesis_v2/`; el plan 09A y sus comandos permanecen intactos como evidencia histórica.",
             "Orden: E1_S42, E2_S42, E3_S42, E1_S43, E2_S43, E3_S43, E1_S44, E2_S44, E3_S44.",
             "E1: CustomCNN HSV128 desde cero. E2: CustomCNN RGB128 desde cero. E3: MobileNetV3-small RGB224, ImageNet y ajuste de todas las capas.",
             "30 épocas, batch 32, Adam lr inicial 0.001, betas=(0.9,0.999), eps=1e-8, weight_decay=0, pérdida ponderada, workers=0, CPU.",
             "Scheduler ReduceLROnPlateau: val_acc, max, patience=2, factor=0.5. Pesos train: fresh=1.412162162162162, rotten=0.774074074074074.",
             "Mejor checkpoint: máxima val_acc; empate conserva época más temprana. F1 macro principal y recall rotten complementario NO sustituyen ese criterio.",
             "Cada corrida inicia un proceso y modelo nuevos; E1/E2 no cargan ningún checkpoint previo y solo difieren en color. E3 usa exclusivamente la inicialización ImageNet aprobada.",
             "Entrenamientos desacoplados de cámara/YOLO/ByteTrack/pipeline. Sus módulos y la arquitectura neuronal no se modifican.", "",
             "## Estado actual", "",
             "| Corrida | Estado | Fase | Épocas | Intento | Mejor época | val_acc | F1 macro val | Recall rotten val |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for run_id, _, _ in ORDER:
        r = latest[run_id]
        lines.append("| " + " | ".join(str(r.get(k, "")) for k in ("run_id", "status", "phase", "epochs_completed", "attempt", "best_epoch", "best_val_acc", "val_f1_macro", "val_recall_rotten")) + " |")
    lines += ["", "No se declara una corrida completada hasta verificar 30 épocas, recarga estricta del mejor checkpoint, compatibilidad con AppleClassifier y métricas exclusivamente de validación.", "",
              "## Artefactos y trazabilidad", "",
              "`training_runs.csv` conserva una fila por intento, incluidos fallidos; `execution_state.json` conserva el estado y eventos en `_execution/events.jsonl`.",
              "Cada directorio de corrida contiene best.pt, best_config.json, history.csv, training_summary.json, curves.png y, al finalizar, execution_record.json.",
              "Los logs y el comando exacto se guardan ANTES de arrancar el entrenamiento en `_execution/<corrida>_attemptNN/`; el CSV enlaza cada consola completa (stdout+stderr).",
              "La configuración del checkpoint incluye semilla, partición, versiones, aumentos, pesos, commit, estado Git y huellas de fuentes; execution_manifest.json añade hardware, fuentes del ejecutor y huellas de 09A.",
              "execution_record.json incluye parámetros totales/entrenables, duración del proceso de entrenamiento, suma de duraciones de épocas, duración total incluyendo verificación/validación y SHA-256 de los artefactos.",
              "F1 macro y recall rotten NO están implementados por época en train.py. Se calculan sobre las 405 imágenes de val para el best.pt ya seleccionado mediante evaluate.py, sin cambiar selección. Se guardan métricas, predicciones y matriz en eval_val_best (o un nuevo sufijo si se interrumpe).",
              "El CSV por época conserva exactitud/pérdidas train/val, lr usada y siguiente, duración e is_best; no se fabrican F1 por época.", "",
              "## Continuación e interrupciones", "",
              "Desde la raíz del repositorio, PowerShell:", "", "```powershell", ".\\scripts\\run_thesis_training.ps1", "```", "",
              "El mismo comando continúa pendientes y omite completadas tras comprobar sus huellas. No lanzar otro ejecutor mientras haya uno activo: un bloqueo exclusivo lo impide.",
              "No existe reanudación reproducible de optimizador/scheduler/RNG en train.py. Un entrenamiento interrumpido se marca fallido, se conserva íntegro y el siguiente lanzamiento crea E*_S*_attempt02 (o superior), repitiendo desde la misma semilla, nunca desde best.pt.",
              "Si las 30 épocas y sus artefactos están completos, se recupera únicamente la verificación/evaluación pendiente sin volver a entrenar. Una evaluación interrumpida usa un directorio nuevo.",
              "Ante fallo el ejecutor se detiene; no oculta fallos ni intenta indefinidamente hasta obtener métricas favorables. Un apagado abrupto se detecta al relanzar; no se inventa su causa.",
              "La suspensión/apagado no permite entrenar: mantener el equipo encendido y conectado. Los estados quedan persistidos por época; cerrar forzosamente puede perder la época en curso.", "",
              "## Limitaciones", "",
              "El fenómeno evaluado es el estado de conservación observable en estas imágenes, no inocuidad microbiológica ni una medición física certificada.",
              "No se certifica independencia entre frutas físicas. IMG agrupa origen de imagen; permanecen sesgo de exclusión, procedencia/licencia no resueltas y límites del análisis de fuga.",
              "Las métricas de val no son resultados finales de Test. No se ejecutan los comandos Test preparados en 09A. No se hace push.", "",
              "## Intentos, comandos e incidencias", ""]
    for r in state["runs"]:
        lines.append(f"- **{r['run_id']} intento {r['attempt']}**: {r['status']}; directorio `{r.get('run_dir','')}`; consola `{r.get('console_log','')}`.")
        if r.get("command"):
            lines += ["", "```powershell", r["command"], "```", ""]
        if r.get("failure_reason"):
            lines.append("  Motivo registrado: " + r["failure_reason"].replace("\n", " "))
    if state.get("last_error"):
        lines += ["", "Última incidencia del ejecutor: " + state["last_error"].replace("\n", " ")]
    atomic_text(DOCS / "09B_registro_entrenamientos.md", "\n".join(lines) + "\n")


def event(kind, **kwargs):
    with (BASE / "_execution/events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": utc(), "event": kind, **kwargs}, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def pid_alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            if ctypes.get_last_error() == 5:
                raise RuntimeError(f"Cannot inspect process {pid}; refusing concurrent execution")
            return False
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                raise RuntimeError(f"Cannot inspect process {pid}")
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False


def run_logged(argv, log_path, record, state, training=False):
    start = time.perf_counter()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    with Path(log_path).open("x", encoding="utf-8") as log:
        log.write(f"UTC {utc()}\nCOMMAND {subprocess.list2cmdline(argv)}\n")
        log.flush()
        child = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
        record["child_pid"] = child.pid
        save(state)
        try:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
                if training and line.startswith("{'epoch':"):
                    row = ast.literal_eval(line.strip())
                    record["epochs_completed"] = int(row["epoch"])
                    os.fsync(log.fileno())
                    save(state)
            code = child.wait()
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise
        finally:
            child.stdout.close()
            record["child_pid"] = None
            save(state)
        if code:
            raise subprocess.CalledProcessError(code, argv)
    return time.perf_counter() - start


def verify_training(record, partitions):
    from src.classification.experiment import load_checkpoint
    from src.classification.classifier import AppleClassifier
    import torch
    out = ROOT / record["run_dir"]
    for name in ("best.pt", "best_config.json", "history.csv", "training_summary.json", "curves.png"):
        if not (out / name).is_file() or not (out / name).stat().st_size:
            raise ValueError(f"Missing training artifact: {out / name}")
    with (out / "history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    if [int(r["epoch"]) for r in history] != list(range(1, 31)):
        raise ValueError("History must contain exactly epochs 1..30")
    for row in history:
        for field in ("train_loss", "val_loss", "train_acc", "val_acc", "lr", "lr_next", "duration_seconds"):
            if not math.isfinite(float(row[field])):
                raise ValueError(f"Nonfinite history field: {field}")
        if row["validation_source"] != "val":
            raise ValueError("Not definitive validation")
    model, config, checkpoint = load_checkpoint(out / "best.pt", "cpu")
    arch = record["arch"]
    expected = {"arch": arch, "train_seed": record["seed"], "split_seed": 42,
                "epochs": 30, "batch": 32, "lr": 0.001, "optimizer": "Adam", "device": "cpu",
                "workers": 0, "pretrained": arch == "mobilenet", "smoke_test": False,
                "test_evaluated": False, "validation_source": "val", "selection_metric": "val_acc",
                "tie_break": "earliest_epoch", "class_weight_counts_full_train": [666, 1215],
                "class_weights": [1881 / (2 * 666), 1881 / (2 * 1215)],
                "scheduler": {"name": "ReduceLROnPlateau", "mode": "max", "patience": 2, "factor": 0.5},
                "manifest_sha256": partitions.manifest_sha256}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Checkpoint configuration mismatch: {key}")
    for split, key in (("train", "used_train_paths"), ("val", "used_validation_paths")):
        if config[key] != [r["ruta_relativa"] for r in partitions.rows[split]]:
            raise ValueError("Checkpoint used unexpected split membership")
    best = max(history, key=lambda row: float(row["val_acc"]))  # stable: earliest tied epoch
    if checkpoint["epoch"] != int(best["epoch"]) or checkpoint["val_acc"] != float(best["val_acc"]):
        raise ValueError("Checkpoint violates established selection/tie rule")
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    if summary["epochs_completed"] != 30 or summary["best_epoch"] != checkpoint["epoch"] or summary["test_evaluated"]:
        raise ValueError("Invalid final training summary")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if total != trainable or total != (1519906 if arch == "mobilenet" else 3304898):
        raise ValueError("Unexpected parameter count")
    with torch.inference_mode():
        logits = model(torch.zeros(1, 3, config["input_size"], config["input_size"]))
    if tuple(logits.shape) != (1, 2) or not torch.isfinite(logits).all():
        raise ValueError("Checkpoint forward failed")
    # Loading the integration adapter exercises configuration compatibility; no camera/YOLO/frame.
    AppleClassifier(str(out / "best.pt"), device="cpu")
    record.update(epochs_completed=30, best_epoch=checkpoint["epoch"], best_val_acc=checkpoint["val_acc"],
                  total_parameters=total, trainable_parameters=trainable,
                  epoch_seconds_sum=sum(float(r["duration_seconds"]) for r in history),
                  checkpoint_sha256=sha(out / "best.pt"), manifest_sha256=partitions.manifest_sha256)
    return config


def complete(record, state, partitions):
    out = ROOT / record["run_dir"]
    config = verify_training(record, partitions)
    record["phase"] = "validacion_best"
    save(state)
    evaluation = out / "eval_val_best"
    index = 1
    while evaluation.exists():
        metrics_path = evaluation / "metrics.json"
        if metrics_path.is_file() and (evaluation / "predictions.csv").is_file() and (evaluation / "evaluation_config.json").is_file() and (evaluation / "confusion_matrix.png").is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics.get("checkpoint_sha256") == record["checkpoint_sha256"] and metrics.get("manifest_sha256") == partitions.manifest_sha256 and metrics.get("split") == "val":
                break
        index += 1
        evaluation = out / f"eval_val_best_attempt{index:02d}"
    if not evaluation.exists():
        argv = [sys.executable, "-B", "-u", "src/classification/evaluate.py", "--checkpoint", relative(out / "best.pt"),
                "--manifest", "docs/tesis/split_manifest.csv", "--grouped-dir", "dataset_grouped", "--split", "val",
                "--batch", "32", "--device", "cpu", "--output-dir", relative(evaluation)]
        record["validation_command"] = subprocess.list2cmdline(argv)
        log_path = BASE / "_execution" / f"{record['run_id']}_attempt{record['attempt']:02d}" / f"{evaluation.name}.log"
        # Recovery may encounter a log from an attempt that failed before making its output directory.
        if log_path.exists():
            log_path = log_path.with_name(log_path.stem + "_" + str(time.time_ns()) + ".log")
        record["validation_log"] = relative(log_path)
        save(state)
        run_logged(argv, log_path, record, state)
    metrics = json.loads((evaluation / "metrics.json").read_text(encoding="utf-8"))
    if (metrics["split"] != "val" or metrics["samples"] != 405 or metrics["smoke_test"]
            or metrics["checkpoint_sha256"] != record["checkpoint_sha256"]
            or metrics["manifest_sha256"] != partitions.manifest_sha256
            or abs(metrics["accuracy"] - record["best_val_acc"]) > 1e-10):
        raise ValueError("Validation verification failed")
    record.update(val_f1_macro=metrics["f1_macro"], val_recall_rotten=metrics["per_class"]["rotten"]["recall"],
                  validation_dir=relative(evaluation))
    record["artifact_sha256"] = {relative(p): sha(p) for p in out.rglob("*") if p.is_file() and p.name != "execution_record.json"}
    record["finished_utc"] = utc()
    record["total_seconds"] = (datetime.fromisoformat(record["finished_utc"]) - datetime.fromisoformat(record["started_utc"])).total_seconds()
    record["total_seconds_note"] = "Wall elapsed since attempt start, including interruptions if recovered; training_seconds is measured child-process runtime when available."
    record["status"], record["phase"] = "completada", "verificada"
    record["failure_reason"] = ""
    record["test_evaluated"] = False
    atomic_json(out / "execution_record.json", {**record, "environment": config["environment"]})
    event("completed", run_id=record["run_id"], attempt=record["attempt"], checkpoint_sha256=record["checkpoint_sha256"])
    save(state)


def hardware():
    if os.name == "nt":
        command_text = "[PSCustomObject]@{CPU=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);OS=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,TotalVisibleMemorySize,FreePhysicalMemory)} | ConvertTo-Json -Depth 4"
        result = subprocess.run(["powershell", "-NoProfile", "-Command", command_text], capture_output=True, text=True)
        if result.returncode == 0:
            return json.loads(result.stdout)
    return {"processor": platform.processor(), "logical_processors": os.cpu_count()}


def execute():
    plan, partitions, provenance = preflight()
    if STATE.exists():
        state = json.loads(STATE.read_text(encoding="utf-8"))
        if state["plan_sha256"] != PLAN_HASH:
            raise ValueError("Execution ledger belongs to another plan")
        manifest = json.loads((BASE / "execution_manifest.json").read_text(encoding="utf-8"))
        for path, digest in manifest["environment"]["source_sha256"].items():
            if sha(ROOT / path) != digest:
                raise ValueError(f"Source changed during definitive experiment: {path}")
    else:
        if any(BASE.glob("E*_S*")) or (DOCS / "training_runs.csv").exists() or (DOCS / "09B_registro_entrenamientos.md").exists():
            raise ValueError("Existing runs/report without execution ledger; refusing overwrite")
        state = {"schema_version": 1, "created_utc": utc(), "plan_sha256": PLAN_HASH,
                 "executor_status": "preparada", "test_evaluated": False, "runs": []}
        for run_id, arch, seed in ORDER:
            state["runs"].append({"run_id": run_id, "arch": arch, "seed": seed, "attempt": 1,
                                  "status": "pendiente", "phase": "pendiente", "epochs_completed": 0})
        atomic_json(BASE / "execution_manifest.json", {"created_utc": utc(), "plan_sha256": PLAN_HASH,
                    "report_09A_sha256": sha(DOCS / "09A_verificacion_previa.md"), "environment": provenance,
                    "hardware": hardware(), "disk_usage_bytes": list(shutil.disk_usage(BASE)),
                    "authorised_09B_overrides": {"order": [r[0] for r in ORDER], "base_dir": relative(BASE)},
                    "source_initialization": "fresh process per run; CustomCNN from scratch; MobileNet official ImageNet weights, new seeded head",
                    "test_policy": "No Test inference; validation-only evaluation of selected best.pt"})
    state["executor_pid"] = os.getpid()
    state["executor_status"] = "en_ejecucion"
    state["last_error"] = ""
    save(state)
    current = None
    try:
        for run_id, arch, seed in ORDER:
            current = [r for r in state["runs"] if r["run_id"] == run_id][-1]
            if current["status"] == "completada":
                for path, digest in current["artifact_sha256"].items():
                    if not (ROOT / path).is_file() or sha(ROOT / path) != digest:
                        raise ValueError(f"Completed run artifact changed: {path}")
                print(f"SKIP completed {run_id}", flush=True)
                continue
            if pid_alive(current.get("child_pid")):
                raise RuntimeError(f"Previous child {current['child_pid']} may still be running; refusing duplicate")
            # Training already finished: recover postprocessing without rerunning any epoch.
            if current.get("run_dir"):
                out = ROOT / current["run_dir"]
                hist = out / "history.csv"
                rows = list(csv.DictReader(hist.open(encoding="utf-8", newline=""))) if hist.exists() else []
                if [int(r["epoch"]) for r in rows] == list(range(1, 31)):
                    # Interrupted after epoch 30: recover only the plot, never repeat training.
                    if not (out / "curves.png").exists():
                        import matplotlib
                        matplotlib.use("Agg")
                        import matplotlib.pyplot as plt
                        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                        for ax, metric in zip(axes, ("loss", "acc")):
                            for split in ("train", "val"):
                                ax.plot(range(1, 31), [float(r[f"{split}_{metric}"]) for r in rows], label=split, marker="o")
                            ax.set(xlabel="Epoch", ylabel=metric)
                            ax.legend()
                        fig.suptitle(arch)
                        fig.tight_layout()
                        fig.savefig(out / "curves.png", dpi=150)
                        plt.close(fig)
                        event("recovered_plot_after_epoch30", run_id=run_id, attempt=current["attempt"])
                    current["status"] = "iniciada"
                    complete(current, state, partitions)
                    continue
                current.update(status="fallida", phase="interrumpida", finished_utc=utc(),
                               failure_reason=current.get("failure_reason") or "Prior executor stopped before all training artifacts were complete; precise cause unknown.")
                event("interrupted_attempt_preserved", run_id=run_id, attempt=current["attempt"])
                current = {"run_id": run_id, "arch": arch, "seed": seed, "attempt": current["attempt"] + 1,
                           "status": "pendiente", "phase": "pendiente", "epochs_completed": 0}
                state["runs"].append(current)
                save(state)
            plan, partitions, _ = preflight()
            frozen_execution = json.loads((BASE / "execution_manifest.json").read_text(encoding="utf-8"))
            for path, digest in frozen_execution["environment"]["source_sha256"].items():
                if sha(ROOT / path) != digest:
                    raise ValueError(f"Source changed during definitive experiment: {path}")
            suffix = "" if current["attempt"] == 1 else f"_attempt{current['attempt']:02d}"
            out = BASE / (run_id + suffix)
            if out.exists():
                raise FileExistsError(f"Refusing existing run directory: {out}")
            control = BASE / "_execution" / f"{run_id}_attempt{current['attempt']:02d}"
            control.mkdir(exist_ok=False)
            argv = command(arch, seed, out)
            current.update(status="iniciada", phase="entrenamiento", started_utc=utc(), run_dir=relative(out),
                           console_log=relative(control / "console.log"), command=subprocess.list2cmdline(argv), argv=argv,
                           manifest_sha256=partitions.manifest_sha256, failure_reason="")
            atomic_json(control / "launch.json", {**current, "runner_sha256": sha(__file__)})
            event("started", run_id=run_id, attempt=current["attempt"], argv=argv)
            save(state)
            print(f"START {run_id}: {current['command']}", flush=True)
            current["training_seconds"] = run_logged(argv, control / "console.log", current, state, training=True)
            current["phase"] = "verificacion"
            save(state)
            complete(current, state, partitions)
        preflight()  # final protection of frozen/historical files
        state["executor_status"] = "completada"
        state["executor_pid"] = None
        save(state)
        event("all_nine_completed", test_evaluated=False)
        print("ALL NINE TRAININGS COMPLETED AND VERIFIED. TEST NOT EVALUATED.", flush=True)
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if current and current["status"] != "completada" and not pid_alive(current.get("child_pid")):
            current.update(status="fallida", finished_utc=utc(), failure_reason=reason)
        state["executor_status"] = "detenida"
        state["executor_pid"] = None
        state["last_error"] = reason
        event("executor_stopped", reason=reason)
        save(state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Read-only preflight; no training, state or report writes")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.check_only:
        _, _, env = preflight()
        print(json.dumps({"preflight": "passed", "plan_sha256": PLAN_HASH, "device": "cpu",
                          "order": [r[0] for r in ORDER], "environment": env}, indent=2))
        return
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "_execution").mkdir(exist_ok=True)
    # OS file lock is released automatically on process death; lock file is not deleted.
    with (BASE / "executor.lock").open("a+b") as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another thesis executor is already running; do not start a second") from exc
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute()


if __name__ == "__main__":
    main()
