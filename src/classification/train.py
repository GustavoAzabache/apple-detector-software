import argparse
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import models

from dataset import AppleDataset
from architectures import ARCH_CONFIG, IMAGENET_MEAN, IMAGENET_STD, CustomCNN, build_transform

# Fallback si sklearn no está: split manual
try:
    from sklearn.model_selection import StratifiedShuffleSplit
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def seed_everything(seed: int):
    """Fija la semilla en todos los generadores para corridas reproducibles.

    Llamar ANTES de construir datasets, loaders y modelo.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Determinismo: error si una operación no tiene implementación determinista
    # (warn_only=True: avisa en vez de crashear, para no romper en CPU/GPU)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    """Siembra random/np en cada worker del DataLoader.

    Sin esto, las aumentaciones aleatorias (flip/rotación/color) de los
    workers rompen el determinismo aunque se fije torch.manual_seed.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_transforms(train: bool, arch: str = "custom"):
    """Transforms según arquitectura (fuente única: architectures.build_transform)."""
    return build_transform(ARCH_CONFIG[arch], train=train)


def build_model(arch: str, num_classes: int = 2, pretrained: bool = True):
    if arch == "custom":
        # Modelo propio: se entrena desde cero (sin pesos preentrenados)
        return CustomCNN(num_classes=num_classes)
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "mobilenet":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif arch == "efficientnet":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"arch desconocido: {arch}")
    return m


def main():
    parser = argparse.ArgumentParser(description="Entrena clasificador fresh/rotten")
    parser.add_argument("--data", type=str, default="dataset", help="Path dataset root")
    parser.add_argument("--arch", type=str, default="custom", choices=["custom", "resnet18", "mobilenet", "efficientnet"],
                        help="custom = modelo propio desde cero (default); las demás = baselines con transfer learning")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2, help="Fracción Train->Val")
    parser.add_argument("--out", type=str, default="models/apple_classifier.pt")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42,
                        help="Semilla de reproducibilidad (default 42). Cambiar solo para corridas de varianza")
    args = parser.parse_args()

    # Reproducibilidad: semilla fija por defecto (replicabilidad del aporte)
    seed_everything(args.seed)

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    print(f"Device: {device} | Arch: {args.arch} | Epochs: {args.epochs} | Seed: {args.seed}")

    data_root = Path(args.data)
    full_train = AppleDataset(data_root, split="Train", transform=None)
    # Prepara labels para stratified split
    labels = [lbl for _, lbl in [(p, l) for p, l in full_train.samples]]

    if HAS_SKLEARN:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=args.val_split, random_state=args.seed)
        train_idx, val_idx = next(sss.split([0]*len(labels), labels))
    else:
        # Split aleatorio simple
        idxs = list(range(len(labels)))
        random.shuffle(idxs)
        n_val = int(len(idxs) * args.val_split)
        val_idx, train_idx = idxs[:n_val], idxs[n_val:]

    train_ds_raw = Subset(full_train, train_idx)
    val_ds_raw = Subset(full_train, val_idx)

    # Wrappers con transforms distintos (truco: dos datasets con mismo samples pero transform distinto)
    train_ds = AppleDataset(data_root, split="Train", transform=get_transforms(train=True, arch=args.arch))
    val_ds = AppleDataset(data_root, split="Train", transform=get_transforms(train=False, arch=args.arch))
    # Reemplaza samples para que Subset apunte a transform correcto
    train_ds.samples = full_train.samples
    val_ds.samples = full_train.samples
    train_ds = Subset(train_ds, train_idx)
    val_ds = Subset(val_ds, val_idx)

    # Dataset test holdout (no se toca en train)
    test_ds = AppleDataset(data_root, split="Test", transform=get_transforms(train=False, arch=args.arch))

    # DataLoaders (generator + worker_init_fn => determinismo en shuffle y aumentaciones)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2,
                              generator=gen, worker_init_fn=seed_worker)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2,
                            generator=gen, worker_init_fn=seed_worker)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=2,
                             generator=gen, worker_init_fn=seed_worker)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # Modelo (pretrained solo aplica a las baselines; custom siempre desde cero)
    model = build_model(args.arch, num_classes=2, pretrained=ARCH_CONFIG[args.arch]["pretrained"]).to(device)

    # Class weights por desbalance 2424 vs 3248
    from collections import Counter
    cnt = Counter(labels[i] for i in train_idx)
    total = len(train_idx)
    # weight = total / (2 * cnt)
    w0 = total / (2 * cnt[0])
    w1 = total / (2 * cnt[1])
    class_weights = torch.tensor([w0, w1], dtype=torch.float).to(device)
    print(f"Class weights: fresh {w0:.3f}, rotten {w1:.3f} | cnt {dict(cnt)}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)

    best_val_acc = 0.0
    best_path = Path(args.out)
    best_path.parent.mkdir(parents=True, exist_ok=True)

    # Sidecar de configuración: sincroniza train <-> inferencia (AppleClassifier lo lee)
    cfg = ARCH_CONFIG[args.arch]
    config_path = best_path.with_name(best_path.stem + "_config.json")
    config_path.write_text(json.dumps({
        "arch": args.arch,
        "input_size": cfg["input_size"],
        "color": cfg["color"],
        "normalize": cfg["normalize"],
        "mean": IMAGENET_MEAN if cfg["normalize"] == "imagenet" else None,
        "std": IMAGENET_STD if cfg["normalize"] == "imagenet" else None,
        "classes": ["fresh", "rotten"],
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "val_split": args.val_split,
        "data": str(data_root),
        "seed": args.seed,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))
    print(f"Config de arquitectura guardada en {config_path}")

    # Bitácora de épocas (A): se reescribe cada época para no perder datos si se interrumpe
    history_path = best_path.with_name(best_path.stem + "_history.csv")
    history_header = "epoch,train_loss,val_loss,val_acc,lr,tiempo_s"
    history_rows = []
    final_train_loss = final_val_loss = final_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t0 = time.time()
        for imgs, labels_b, _ in train_loader:
            imgs, labels_b = imgs.to(device), labels_b.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels_b)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        train_loss = running_loss / len(train_ds)

        # Val
        model.eval()
        correct = 0
        val_loss = 0.0
        with torch.no_grad():
            for imgs, labels_b, _ in val_loader:
                imgs, labels_b = imgs.to(device), labels_b.to(device)
                logits = model(imgs)
                loss = criterion(logits, labels_b)
                val_loss += loss.item() * imgs.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == labels_b).sum().item()
        val_loss /= len(val_ds)
        val_acc = correct / len(val_ds)
        scheduler.step(val_acc)

        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch}/{args.epochs} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | {elapsed:.1f}s | lr {lr_now:.2e}")

        # Acumula para history.csv
        history_rows.append(f"{epoch},{train_loss:.6f},{val_loss:.6f},{val_acc:.6f},{lr_now:.6e},{elapsed:.1f}")
        history_path.write_text(history_header + "\n" + "\n".join(history_rows) + "\n")
        final_train_loss, final_val_loss, final_val_acc = train_loss, val_loss, val_acc

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model, str(best_path))
            print(f"  -> Guardado mejor modelo val_acc {best_val_acc:.4f} en {best_path}")

    print(f"Mejor val_acc: {best_val_acc:.4f}")

    # Eval test con mejor modelo: accuracy, matriz de confusión y métricas
    if best_path.exists():
        try:
            best_model = torch.load(str(best_path), map_location=device, weights_only=False)
        except TypeError:
            best_model = torch.load(str(best_path), map_location=device)
        best_model.eval()
        from collections import defaultdict
        per_class = defaultdict(lambda: {"ok": 0, "total": 0})
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels_b, _ in test_loader:
                imgs = imgs.to(device)
                logits = best_model(imgs)
                preds = logits.argmax(dim=1).cpu()
                for p, t in zip(preds, labels_b):
                    t, p = int(t), int(p)
                    y_true.append(t)
                    y_pred.append(p)
                    per_class[t]["total"] += 1
                    if p == t:
                        per_class[t]["ok"] += 1
        correct = len([1 for t, p in zip(y_true, y_pred) if t == p])
        test_acc = correct / len(test_ds)
        print(f"Test acc: {test_acc:.4f} | fresh {per_class[0]['ok']}/{per_class[0]['total']} | rotten {per_class[1]['ok']}/{per_class[1]['total']}")

        # Brecha train/val/test (indicador de overfitting)
        gap_val_test = best_val_acc - test_acc
        print(f"Brecha train->val (loss): {final_train_loss:.4f} -> {final_val_loss:.4f} | val->test (acc): {best_val_acc:.4f} -> {test_acc:.4f} ({gap_val_test:+.4f})")

        # Matriz de confusión (filas = real, columnas = predicho; 0 = fresh, 1 = rotten)
        # tn = fresh->fresh | fp = fresh->rotten | fn = rotten->fresh | tp = rotten->rotten
        try:
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            tn, fp, fn, tp = (int(v) for v in cm.ravel())
        except ImportError:
            tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
            fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
            fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)

        print("Matriz de confusión Test (filas = real, columnas = predicho):")
        print(f"  [[fresh->fresh {tn:4d}  fresh->rotten {fp:4d}]")
        print(f"   [rotten->fresh {fn:4d}  rotten->rotten {tp:4d}]]")
        print(f"  TN (fresca correcta) {tn} | FP (fresca rechazada) {fp} | FN (podrida que pasó) {fn} | TP (podrida correcta) {tp}")

        def _prf(ok_pred_ok, ok_pred_wrong, wrong_pred_right):
            precision = ok_pred_ok / (ok_pred_ok + ok_pred_wrong) if (ok_pred_ok + ok_pred_wrong) else 0.0
            recall = ok_pred_ok / (ok_pred_ok + wrong_pred_right) if (ok_pred_ok + wrong_pred_right) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            return precision, recall, f1

        p_fresh, r_fresh, f1_fresh = _prf(tn, fn, fp)
        p_rot, r_rot, f1_rot = _prf(tp, fp, fn)
        print(f"  fresh:  precision {p_fresh:.4f} | recall {r_fresh:.4f} | f1 {f1_fresh:.4f}")
        print(f"  rotten: precision {p_rot:.4f} | recall {r_rot:.4f} | f1 {f1_rot:.4f}")

        # Artefactos junto al checkpoint (D-1 del roadmap): metrics.json + confusion_matrix.png
        metrics = {
            "checkpoint": str(best_path),
            "arch": args.arch,
            "epochs": args.epochs,
            "batch": args.batch,
            "lr": args.lr,
            "val_split": args.val_split,
            "data": str(data_root),
            "seed": args.seed,
            "best_val_acc": round(best_val_acc, 4),
            "test_acc": round(test_acc, 4),
            "final_train_loss": round(final_train_loss, 4),
            "final_val_loss": round(final_val_loss, 4),
            "gap_val_test_acc": round(gap_val_test, 4),
            "history_csv": str(history_path),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "per_class": {
                "fresh": {"precision": round(p_fresh, 4), "recall": round(r_fresh, 4), "f1": round(f1_fresh, 4)},
                "rotten": {"precision": round(p_rot, 4), "recall": round(r_rot, 4), "f1": round(f1_rot, 4)},
            },
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        metrics_path = best_path.with_name(best_path.stem + "_metrics.json")
        metrics_path.write_text(json.dumps(metrics, indent=2))
        print(f"  Métricas guardadas en {metrics_path}")

        # Informe .md auto-generado con la corrida actual (A2)
        train_cnt = Counter(labels)
        test_cnt = Counter(lbl for _, lbl in test_ds.samples)
        n_train, n_val, n_test = len(train_ds), len(val_ds), len(test_ds)
        n_total = n_train + n_val + n_test
        fresh_all = train_cnt[0] + test_cnt[0]
        rotten_all = train_cnt[1] + test_cnt[1]
        ratio = rotten_all / fresh_all if fresh_all else 0.0
        baseline = max(test_cnt[0], test_cnt[1]) / n_test if n_test else 0.0
        md_lines = [
            f"# Informe de entrenamiento — {best_path.stem}",
            "",
            f"- **Fecha:** {metrics['timestamp']}",
            f"- **Checkpoint:** `{best_path}`",
            f"- **Arquitectura:** `{args.arch}` | épocas {args.epochs} | batch {args.batch} | lr {args.lr} | val_split {args.val_split} | **semilla {args.seed}**",
            f"- **Versiones:** torch {torch.__version__} | torchvision {torchvision.__version__}",
            "",
            "## Dataset y división",
            "",
            "| Conjunto | fresh | rotten | Total |",
            "|---|---:|---:|---:|",
            f"| Train | {train_cnt[0]} | {train_cnt[1]} | {len(full_train)} |",
            f"| Test | {test_cnt[0]} | {test_cnt[1]} | {n_test} |",
            f"| **Total** | **{fresh_all}** | **{rotten_all}** | **{fresh_all + rotten_all}** |",
            "",
            f"- División aplicada: **80/20 estratificado** sobre Train -> train {n_train} ({n_train / n_total:.1%}) / val {n_val} ({n_val / n_total:.1%}); Test holdout {n_test} ({n_test / n_total:.1%}) del total.",
            f"- Balance: fresh {fresh_all / n_total:.1%} vs rotten {rotten_all / n_total:.1%} (razón 1:{ratio:.2f}) -> "
            + ("**balanceado razonablemente** (ninguna clase es mayoría abrumadora)." if ratio < 2 else "**desbalanceado**."),
            f"- Baseline de mayoría (predecir siempre la clase mayoritaria en Test): **{baseline:.2%}**.",
            "",
            "## Matriz de confusión (Test)",
            "",
            "Filas = real, columnas = predicho; clase positiva = rotten.",
            "",
            "| | Predijo fresh | Predijo rotten |",
            "|---|---:|---:|",
            f"| **Era fresh** | {tn} (TN) | {fp} (FP) |",
            f"| **Era rotten** | {fn} (FN) | {tp} (TP) |",
            "",
            f"- **TN** {tn} (fresca correcta) | **FP** {fp} (fresca rechazada) | **FN** {fn} (podrida que pasó) | **TP** {tp} (podrida correcta)",
            f"- **Accuracy Test:** {test_acc:.2%} ({correct}/{n_test}) | **best val_acc:** {best_val_acc:.4f}",
            f"- **Brecha val->test (acc):** {gap_val_test:+.4f} | **train_loss/val_loss finales:** {final_train_loss:.4f} / {final_val_loss:.4f}",
            "",
            "## Métricas por clase",
            "",
            "| Clase | Precisión | Recall | F1 |",
            "|---|---:|---:|---:|",
            f"| fresh | {p_fresh:.4f} | {r_fresh:.4f} | {f1_fresh:.4f} |",
            f"| rotten | {p_rot:.4f} | {r_rot:.4f} | {f1_rot:.4f} |",
            "",
            "## Artefactos",
            "",
            f"- `{metrics_path}`",
            f"- `{history_path}`",
            f"- `{best_path.with_name(best_path.stem + '_curves.png')}`",
            f"- `{best_path.with_name(best_path.stem + '_confusion_matrix.png')}`",
            "",
        ]
        report_path = best_path.with_name(best_path.stem + "_report.md")
        report_path.write_text("\n".join(md_lines))
        print(f"  Informe guardado en {report_path}")

        # Curvas de aprendizaje (A): loss y accuracy por época
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            eps = [int(r.split(",")[0]) for r in history_rows]
            tr_l = [float(r.split(",")[1]) for r in history_rows]
            va_l = [float(r.split(",")[2]) for r in history_rows]
            va_a = [float(r.split(",")[3]) for r in history_rows]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
            ax1.plot(eps, tr_l, marker="o", label="train_loss")
            ax1.plot(eps, va_l, marker="o", label="val_loss")
            ax1.set_xlabel("Época"); ax1.set_ylabel("Loss"); ax1.set_title("Pérdida"); ax1.legend(); ax1.grid(alpha=0.3)
            ax2.plot(eps, va_a, marker="o", label="val_acc")
            ax2.axhline(test_acc, color="red", linestyle="--", label=f"test_acc {test_acc:.4f}")
            ax2.set_xlabel("Época"); ax2.set_ylabel("Accuracy"); ax2.set_title("Exactitud"); ax2.legend(); ax2.grid(alpha=0.3)
            fig.tight_layout()
            curves_path = best_path.with_name(best_path.stem + "_curves.png")
            fig.savefig(curves_path, dpi=150)
            plt.close(fig)
            print(f"  Curvas guardadas en {curves_path}")
        except Exception as e:
            print(f"  Curvas de aprendizaje fallaron: {e}")

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(5, 4))
            cm_img = [[tn, fp], [fn, tp]]
            im = ax.imshow(cm_img, cmap="Blues")
            ax.set_xticks([0, 1], ["fresh", "rotten"])
            ax.set_yticks([0, 1], ["fresh", "rotten"])
            ax.set_xlabel("Predicho")
            ax.set_ylabel("Real")
            ax.set_title(f"Matriz de confusión Test (acc {test_acc:.4f})")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm_img[i][j]), ha="center", va="center",
                            color="white" if cm_img[i][j] > (max(tn, fp, fn, tp) / 2) else "black")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            cm_path = best_path.with_name(best_path.stem + "_confusion_matrix.png")
            fig.savefig(cm_path, dpi=150)
            plt.close(fig)
            print(f"  Matriz guardada en {cm_path}")
        except Exception as e:
            print(f"  Gráfico de matriz falló: {e}")

    # Export ONNX opcional
    try:
        dummy = torch.randn(1, 3, 224, 224).to(device)
        onnx_path = best_path.with_suffix(".onnx")
        export_model = best_model if best_path.exists() else model
        torch.onnx.export(export_model, dummy, str(onnx_path), input_names=["input"], output_names=["output"], dynamic_axes={"input": {0: "batch"}})
        print(f"ONNX exportado a {onnx_path}")
    except Exception as e:
        print(f"ONNX export falló: {e}")


if __name__ == "__main__":
    main()
