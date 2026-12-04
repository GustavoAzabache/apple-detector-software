"""Evaluate a frozen checkpoint without training; final test requires explicit opt-in."""

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

try:
    from .architectures import build_transform
    from .fixed_dataset import FixedPartitions, FixedAppleDataset, sha256
    from .experiment import (load_checkpoint, choose_device, predict_rows, classification_metrics,
                             save_json, write_csv, environment, seed_everything)
except ImportError:
    from architectures import build_transform
    from fixed_dataset import FixedPartitions, FixedAppleDataset, sha256
    from experiment import (load_checkpoint, choose_device, predict_rows, classification_metrics,
                            save_json, write_csv, environment, seed_everything)


def evaluate(args):
    if args.batch < 1:
        raise ValueError("Batch size must be positive")
    device = choose_device(args.device)
    model, config, checkpoint = load_checkpoint(args.checkpoint, device)
    if args.split == "test" and (not args.confirm_final_test or config["smoke_test"]):
        raise ValueError("Final test needs --confirm-final-test and a non-smoke checkpoint")
    if config["smoke_test"] and args.split != "train":
        raise ValueError("Smoke checkpoints may only be checked on training images")
    seed_everything(config["train_seed"])
    partitions = FixedPartitions(args.manifest or config["manifest"], args.grouped_dir,
                                 args.data_root or config["data_root"])
    if partitions.manifest_sha256 != config["manifest_sha256"] or partitions.split_seed != config["split_seed"]:
        raise ValueError("Evaluation split differs from checkpoint's frozen split")
    rows = partitions.rows[args.split]
    if config["smoke_test"]:
        allowed = set(config["used_validation_paths"])
        rows = [r for r in rows if r["ruta_relativa"] in allowed]
    dataset = FixedAppleDataset(partitions.root, rows, build_transform(config, train=False))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    predictions = predict_rows(model, DataLoader(dataset, batch_size=args.batch, shuffle=False), dataset, device)
    metrics = classification_metrics([r["true_label"] for r in predictions], [r["predicted_label"] for r in predictions])
    metrics.update({"split": args.split, "checkpoint_sha256": sha256(args.checkpoint),
                    "manifest_sha256": partitions.manifest_sha256, "checkpoint_epoch": checkpoint["epoch"],
                    "smoke_test": config["smoke_test"],
                    "selection_use": "smoke_only" if config["smoke_test"] else "forbidden" if args.split == "test" else "validation_only",
                    "environment": environment()})
    write_csv(out / "predictions.csv", predictions)
    save_json(out / "metrics.json", metrics)
    save_json(out / "evaluation_config.json", {"checkpoint_config": config, "split": args.split,
                                               "confirm_final_test": args.confirm_final_test,
                                               "batch": args.batch, "device": str(device)})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(metrics["confusion_matrix"], cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(metrics["confusion_matrix"][i][j]), ha="center", va="center")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["fresh", "rotten"],
           yticklabels=["fresh", "rotten"], xlabel="Predicted", ylabel="True", title=args.split)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print({k: metrics[k] for k in ("accuracy", "f1_macro", "balanced_accuracy", "errors", "samples", "smoke_test")})
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True, help="Must not exist")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--grouped-dir", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args(argv)


if __name__ == "__main__":
    evaluate(parse_args())
