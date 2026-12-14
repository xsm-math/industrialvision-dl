import csv
import logging
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
import yaml
from torch import nn

from industrialvision.checkpoint import save_checkpoint
from industrialvision.config import Config
from industrialvision.data import (
    SYNTHETIC_CLASSES,
    NeuClsDataset,
    SyntheticDataset,
    image_transform,
    make_loader,
)
from industrialvision.engine import evaluate_epoch, train_epoch
from industrialvision.models import RESNET_ARCHITECTURES, TransferResNet18, build_model
from industrialvision.reporting import plot_confusion, plot_history, write_json
from industrialvision.runtime import configure_training, environment, resolve_device
from industrialvision.splits import CLASSES, load_manifest

LOGGER = logging.getLogger(__name__)
HISTORY_FIELDS = (
    "epoch",
    "learning_rate",
    "backbone_lr",
    "seconds",
    "train_loss",
    "train_accuracy",
    "train_macro_f1",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
)


def make_optimizer(model: nn.Module, config: Config) -> torch.optim.AdamW:
    parameters = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": parameters, "lr": config.learning_rate}]
    if isinstance(model, TransferResNet18) and model.finetune:
        groups = [
            {"params": model.backbone.fc.parameters(), "lr": config.learning_rate},
            {"params": model.backbone.layer4.parameters(), "lr": config.backbone_lr},
        ]
    return torch.optim.AdamW(groups, weight_decay=config.weight_decay)


def train(config: Config, output: Path, *, synthetic: bool = False) -> dict:
    device = resolve_device("cpu" if synthetic else config.device)
    configure_training(config.seed, config.cpu_threads, config.deterministic)
    training_transform = image_transform(
        config.image_size,
        architecture=config.architecture,
        augment=config.augment,
        brightness_jitter=config.brightness_jitter,
    )
    validation_transform = image_transform(
        config.image_size, architecture=config.architecture
    )
    manifest_sha256 = None
    if synthetic:
        if (
            config.data_root is not None
            or config.device != "cpu"
            or config.architecture != "simple_cnn"
        ):
            raise ValueError(
                "Smoke requires device: cpu, simple_cnn and no dataset paths"
            )
        dataset = "synthetic"
        classes = SYNTHETIC_CLASSES
        training_data = SyntheticDataset(12, config.seed, training_transform)
        validation_data = SyntheticDataset(4, config.seed + 1, validation_transform)
    else:
        if config.data_root is None or config.manifest is None:
            raise ValueError(
                "NEU-CLS training requires data_root and manifest. See docs/data.md."
            )
        dataset = "neu-cls"
        classes = CLASSES
        manifest = load_manifest(Path(config.manifest))
        manifest_sha256 = manifest.sha256
        root = Path(config.data_root)
        training_data = NeuClsDataset(
            root, manifest.for_split("train"), training_transform
        )
        validation_data = NeuClsDataset(
            root, manifest.for_split("val"), validation_transform
        )
    loader_options = {
        "batch_size": config.batch_size,
        "workers": config.num_workers,
        "device": device,
    }
    training_loader = make_loader(
        training_data, seed=config.seed, shuffle=True, **loader_options
    )
    validation_loader = make_loader(
        validation_data, seed=config.seed + 1, shuffle=False, **loader_options
    )

    output.mkdir(exist_ok=False, parents=True)
    (output / "config.yaml").write_text(
        yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8"
    )
    write_json(output / "environment.json", environment(device))
    pretrained = config.architecture in RESNET_ARCHITECTURES
    model = build_model(
        config.architecture, len(classes), config.dropout, pretrained=pretrained
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, config)
    scheduler = None
    if config.scheduler_patience is not None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
            threshold=0.001,
            threshold_mode="abs",
        )
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    LOGGER.info(
        "dataset=%s architecture=%s seed=%d device=%s train=%d val=%d trainable_parameters=%d",
        dataset,
        config.architecture,
        config.seed,
        device,
        len(training_data),
        len(validation_data),
        param_count,
    )

    history = []
    best_key = (-1.0, float("-inf"))
    best_validation = None
    best_epoch = None
    first_step = None
    stale_epochs = 0
    stopped_early = False
    started = perf_counter()
    with (output / "history.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, HISTORY_FIELDS)
        writer.writeheader()
        for epoch in range(1, config.epochs + 1):
            epoch_start = perf_counter()
            training, probe = train_epoch(
                model,
                training_loader,
                criterion,
                optimizer,
                device,
                classes,
                check_first_step=epoch == 1,
            )
            if probe is not None:
                first_step = probe
                LOGGER.info("first optimizer step: %s", probe)
            validation = evaluate_epoch(
                model, validation_loader, criterion, device, classes
            )
            row = {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "backbone_lr": optimizer.param_groups[1]["lr"]
                if len(optimizer.param_groups) == 2
                else None,
                "seconds": perf_counter() - epoch_start,
            }
            for prefix, metrics in (("train", training), ("val", validation)):
                for name in ("loss", "accuracy", "macro_f1"):
                    row[f"{prefix}_{name}"] = metrics[name]
            writer.writerow(row)
            handle.flush()
            history.append(row)
            LOGGER.info(
                "epoch %02d/%02d %.2fs | train loss=%.4f acc=%.4f f1=%.4f | val loss=%.4f acc=%.4f f1=%.4f",
                epoch,
                config.epochs,
                row["seconds"],
                training["loss"],
                training["accuracy"],
                training["macro_f1"],
                validation["loss"],
                validation["accuracy"],
                validation["macro_f1"],
            )

            selection_key = (validation["macro_f1"], -validation["loss"])
            if selection_key > best_key:
                best_key = selection_key
                best_epoch = epoch
                best_validation = validation
                stale_epochs = 0
                save_checkpoint(
                    output / "best.pt",
                    model,
                    {
                        "epoch": epoch,
                        "dataset": dataset,
                        "architecture": config.architecture,
                        "manifest_sha256": manifest_sha256,
                        "class_names": list(classes),
                        "image_size": config.image_size,
                        "dropout": config.dropout,
                    },
                )
            else:
                stale_epochs += 1

            if scheduler is not None:
                scheduler.step(validation["macro_f1"])
            if (
                config.early_stopping_patience is not None
                and stale_epochs >= config.early_stopping_patience
            ):
                stopped_early = epoch < config.epochs
                if stopped_early:
                    LOGGER.info("early stopping at epoch %d", epoch)
                break

    summary = {
        "dataset": dataset,
        "device": str(device),
        "architecture": config.architecture,
        "initial_weights": "ImageNet1K_V1" if pretrained else "random",
        "seed": config.seed,
        "manifest_sha256": manifest_sha256,
        "train_samples": len(training_data),
        "val_samples": len(validation_data),
        "trainable_parameters": param_count,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "optimizer": "AdamW",
        "epochs": len(history),
        "max_epochs": config.epochs,
        "stopped_early": stopped_early,
        "training_seconds": perf_counter() - started,
        "first_step": first_step,
        "best_epoch": best_epoch,
        "selection": "highest validation macro_f1, then lowest validation loss, then earliest epoch",
        "validation": best_validation,
    }
    title = (
        "Synthetic smoke test"
        if synthetic
        else f"NEU-CLS | {config.architecture.replace('_', ' ')}"
    )
    plot_history(history, output / "learning_curves.png", title)
    plot_confusion(
        best_validation,
        output / "val_confusion.png",
        f"{title} | Validation, epoch {best_epoch}",
    )
    write_json(output / "summary.json", summary)
    LOGGER.info("saved epoch %d checkpoint and reports to %s", best_epoch, output)
    return summary
