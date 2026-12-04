"""Train on fixed audited groups. Test is never evaluated here."""

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from .architectures import ARCH_CONFIG, IMAGENET_MEAN, IMAGENET_STD, build_model, build_transform
    from .fixed_dataset import FixedPartitions, FixedAppleDataset, ROOT
    from .experiment import (seed_everything, seed_worker, choose_device, environment,
                             class_weights, run_epoch, save_json, write_csv, config_hash,
                             load_checkpoint, export_onnx)
except ImportError:
    from architectures import ARCH_CONFIG, IMAGENET_MEAN, IMAGENET_STD, build_model, build_transform
    from fixed_dataset import FixedPartitions, FixedAppleDataset, ROOT
    from experiment import (seed_everything, seed_worker, choose_device, environment,
                            class_weights, run_epoch, save_json, write_csv, config_hash,
                            load_checkpoint, export_onnx)


def get_transforms(train, arch="custom"):
    return build_transform(ARCH_CONFIG[arch], train=train)


def train(args):
    if args.epochs < 1 or args.batch < 1 or args.lr <= 0 or args.workers < 0:
        raise ValueError("Invalid training hyperparameters")
    seed_everything(args.train_seed)
    device = choose_device(args.device)
    partitions = FixedPartitions(args.manifest, args.grouped_dir, args.data_root)
    cfg = ARCH_CONFIG[args.arch]
    weights, counts = class_weights(partitions.rows["train"])
    train_rows, val_rows = partitions.rows["train"], partitions.rows["val"]
    epochs = 1 if args.smoke_test else args.epochs
    if args.smoke_test:
        # Only training pixels; these are NOT validation performance estimates.
        fit, check = [], []
        for label in ("0", "1"):
            distinct = {}
            for row in train_rows:
                if row["etiqueta"] == label:
                    distinct.setdefault(row["id_grupo"], row)
            selected = list(distinct.values())[:4]
            if len(selected) < 4:
                raise ValueError("Smoke test needs four training groups per class")
            fit.extend(selected[:2])
            check.extend(selected[2:])
        train_rows, val_rows = fit, check
    train_ds = FixedAppleDataset(partitions.root, train_rows, get_transforms(True, args.arch))
    val_ds = FixedAppleDataset(partitions.root, val_rows, get_transforms(False, args.arch))
    train_gen = torch.Generator().manual_seed(args.train_seed)
    val_gen = torch.Generator().manual_seed(args.train_seed + 1)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              worker_init_fn=seed_worker, generator=train_gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                            worker_init_fn=seed_worker, generator=val_gen)
    out = Path(args.run_dir)
    # Exclusive directory creation protects EVERY historical checkpoint, including failed runs.
    out.mkdir(parents=True, exist_ok=False)
    pretrained = cfg["pretrained"] and not args.smoke_test
    config = {
        "schema_version": 1, "arch": args.arch, **cfg,
        "pretrained": pretrained, "preprocessing_version": 1,
        "mean": IMAGENET_MEAN if cfg["normalize"] == "imagenet" else None,
        "std": IMAGENET_STD if cfg["normalize"] == "imagenet" else None,
        "classes": ["fresh", "rotten"], "split_seed": partitions.split_seed,
        "train_seed": args.train_seed, "manifest": str(partitions.manifest),
        "manifest_sha256": partitions.manifest_sha256, "data_root": str(partitions.root),
        "grouped_dir": str(Path(args.grouped_dir).resolve()) if args.grouped_dir else None,
        "epochs": epochs, "batch": args.batch, "lr": args.lr, "workers": args.workers,
        "optimizer": "Adam", "weight_decay": 0, "betas": [0.9, 0.999], "eps": 1e-8,
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "max", "patience": 2, "factor": 0.5},
        "selection_metric": "val_acc", "selection_mode": "max", "tie_break": "earliest_epoch",
        "class_weights": weights, "class_weight_counts_full_train": counts,
        "loss": "weighted_cross_entropy; epoch=sum(weighted_loss)/sum(target_weight)",
        "augmentation": {"horizontal_flip": 0.5, "rotation_degrees": 15,
                         "brightness": 0.2, "contrast": 0.2, "saturation": 0.2,
                         "custom_order": "RGB resize128, augment in RGB, optional Pillow HSV, ToTensor /255",
                         "rotation_fill": 0, "rotation_interpolation": "nearest", "resize_interpolation": "bilinear"},
        "smoke_test": args.smoke_test, "validation_source": "train_only_smoke" if args.smoke_test else "val",
        "used_train_paths": [r["ruta_relativa"] for r in train_rows],
        "used_validation_paths": [r["ruta_relativa"] for r in val_rows],
        "test_evaluated": False, "device": str(device),
        "created_utc": datetime.now(timezone.utc).isoformat(), "environment": environment(),
    }
    save_json(out / "best_config.json", config)
    model = build_model(args.arch, pretrained=pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    tensor_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    history, best_acc, best_epoch = [], -1.0, None
    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        lr_used = optimizer.param_groups[0]["lr"]
        training = run_epoch(model, train_loader, device, tensor_weights, optimizer)
        validation = run_epoch(model, val_loader, device, tensor_weights)
        scheduler.step(validation["accuracy"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        improved = validation["accuracy"] > best_acc
        if improved:
            best_acc, best_epoch = validation["accuracy"], epoch
            torch.save({"format_version": 1, "state_dict": model.state_dict(), "config": config,
                        "config_sha256": config_hash(config), "epoch": epoch,
                        "val_acc": best_acc, "val_loss": validation["loss"]}, out / "best.pt")
        history.append({"epoch": epoch, "train_loss": training["loss"], "train_acc": training["accuracy"],
                        "val_loss": validation["loss"], "val_acc": validation["accuracy"],
                        "lr": lr_used, "lr_next": optimizer.param_groups[0]["lr"],
                        "duration_seconds": time.perf_counter() - start, "is_best": improved,
                        "validation_source": config["validation_source"]})
        write_csv(out / "history.csv", history)
        save_json(out / "training_summary.json", {"best_epoch": best_epoch, "best_val_acc": best_acc,
                                                   "selection_metric": "val_acc", "epochs_completed": epoch,
                                                   "smoke_test": args.smoke_test, "test_evaluated": False,
                                                   "manifest_sha256": partitions.manifest_sha256})
        print(history[-1], flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, suffix in zip(axes, ("loss", "acc")):
        for split in ("train", "val"):
            ax.plot([r["epoch"] for r in history], [r[f"{split}_{suffix}"] for r in history], label=split, marker="o")
        ax.set(xlabel="Epoch", ylabel=suffix)
        ax.legend()
    fig.suptitle("TRAIN-ONLY SMOKE (not experimental performance)" if args.smoke_test else args.arch)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)
    if args.export_onnx:
        best, config, _ = load_checkpoint(out / "best.pt", device)
        export_onnx(best, config, out / "best.onnx")
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=list(ARCH_CONFIG), default="custom_hsv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs/tesis/split_manifest.csv")
    parser.add_argument("--grouped-dir", type=Path, help="Optional grouped CSVs, checked against master manifest")
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Repository root for relative image paths")
    parser.add_argument("--run-dir", type=Path, required=True, help="Must not already exist")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-seed", "--seed", dest="train_seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--smoke-test", action="store_true", help="One epoch, eight training images only; no val/test pixels")
    parser.add_argument("--export-onnx", action="store_true", help="Optional dependency onnx required")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
