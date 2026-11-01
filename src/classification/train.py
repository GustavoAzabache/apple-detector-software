import argparse
from pathlib import Path
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, models
from sklearn.model_selection import StratifiedShuffleSplit

from dataset import AppleDataset

# Fallback si sklearn no está: split manual
try:
    from sklearn.model_selection import StratifiedShuffleSplit
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


def build_model(arch: str, num_classes: int = 2, pretrained: bool = True):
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
    parser.add_argument("--arch", type=str, default="mobilenet", choices=["resnet18", "mobilenet", "efficientnet"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2, help="Fracción Train->Val")
    parser.add_argument("--out", type=str, default="models/apple_classifier.pt")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    print(f"Device: {device} | Arch: {args.arch} | Epochs: {args.epochs}")

    data_root = Path(args.data)
    full_train = AppleDataset(data_root, split="Train", transform=None)
    # Prepara labels para stratified split
    labels = [lbl for _, lbl in [(p, l) for p, l in full_train.samples]]

    if HAS_SKLEARN:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=args.val_split, random_state=42)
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
    train_ds = AppleDataset(data_root, split="Train", transform=get_transforms(train=True))
    val_ds = AppleDataset(data_root, split="Train", transform=get_transforms(train=False))
    # Reemplaza samples para que Subset apunte a transform correcto
    train_ds.samples = full_train.samples
    val_ds.samples = full_train.samples
    train_ds = Subset(train_ds, train_idx)
    val_ds = Subset(val_ds, val_idx)

    # Dataset test holdout (no se toca en train)
    test_ds = AppleDataset(data_root, split="Test", transform=get_transforms(train=False))

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=2)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # Modelo
    model = build_model(args.arch, num_classes=2, pretrained=True).to(device)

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
        print(f"Epoch {epoch}/{args.epochs} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | {elapsed:.1f}s | lr {optimizer.param_groups[0]['lr']:.2e}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model, str(best_path))
            print(f"  -> Guardado mejor modelo val_acc {best_val_acc:.4f} en {best_path}")

    print(f"Mejor val_acc: {best_val_acc:.4f}")

    # Eval test con mejor modelo
    if best_path.exists():
        try:
            best_model = torch.load(str(best_path), map_location=device, weights_only=False)
        except TypeError:
            best_model = torch.load(str(best_path), map_location=device)
        best_model.eval()
        correct = 0
        from collections import defaultdict
        per_class = defaultdict(lambda: {"ok": 0, "total": 0})
        with torch.no_grad():
            for imgs, labels_b, _ in test_loader:
                imgs = imgs.to(device)
                logits = best_model(imgs)
                preds = logits.argmax(dim=1).cpu()
                for p, t in zip(preds, labels_b):
                    per_class[int(t)]["total"] += 1
                    if int(p) == int(t):
                        per_class[int(t)]["ok"] += 1
                        correct += 1
        test_acc = correct / len(test_ds)
        print(f"Test acc: {test_acc:.4f} | fresh {per_class[0]['ok']}/{per_class[0]['total']} | rotten {per_class[1]['ok']}/{per_class[1]['total']}")

    # Export ONNX opcional
    try:
        dummy = torch.randn(1, 3, 224, 224).to(device)
        onnx_path = best_path.with_suffix(".onnx")
        torch.onnx.export(best_model if 'best_model' in locals() else model, dummy, str(onnx_path), input_names=["input"], output_names=["output"], dynamic_axes={"input": {0: "batch"}})
        print(f"ONNX exportado a {onnx_path}")
    except Exception as e:
        print(f"ONNX export falló: {e}")


if __name__ == "__main__":
    main()
