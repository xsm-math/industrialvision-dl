from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn

from industrialvision.checkpoint import load_checkpoint
from industrialvision.config import Config
from industrialvision.data import NeuClsDataset, image_transform, make_loader
from industrialvision.engine import evaluate_epoch
from industrialvision.reporting import file_sha256, plot_confusion, write_json
from industrialvision.runtime import resolve_device
from industrialvision.splits import CLASSES, load_manifest


def evaluate_neu_checkpoint(
    config: Config, checkpoint: Path, split: str, output: Path
) -> dict:
    if config.data_root is None or config.manifest is None:
        raise ValueError("NEU-CLS evaluation requires data_root and manifest")
    device = resolve_device(config.device)
    torch.set_num_threads(config.cpu_threads)
    manifest = load_manifest(Path(config.manifest))
    model, info = load_checkpoint(checkpoint, device)
    if info["dataset"] != "neu-cls" or info["manifest_sha256"] != manifest.sha256:
        raise ValueError("Checkpoint must be trained with this NEU-CLS manifest")
    dataset = NeuClsDataset(
        Path(config.data_root),
        manifest.for_split(split),
        image_transform(info["image_size"], architecture=info["architecture"]),
    )
    loader = make_loader(
        dataset,
        batch_size=config.batch_size,
        workers=config.num_workers,
        seed=config.seed,
        shuffle=False,
        device=device,
    )
    if output.exists():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    metrics = evaluate_epoch(model, loader, nn.CrossEntropyLoss(), device, CLASSES)
    report = {
        "dataset": "neu-cls",
        "split": split,
        "epoch": info["epoch"],
        "architecture": info["architecture"],
        "checkpoint_sha256": file_sha256(checkpoint),
        "device": str(device),
        "manifest_sha256": manifest.sha256,
        **metrics,
    }
    output.mkdir(exist_ok=False, parents=True)
    write_json(output / "metrics.json", report)
    plot_confusion(
        metrics, output / "confusion.png", f"NEU-CLS | {split}, epoch {info['epoch']}"
    )
    return report


@torch.inference_mode()
def predict_image(
    checkpoint: Path, image_path: Path, *, device_name: str, cpu_threads: int
) -> dict:
    if cpu_threads < 1:
        raise ValueError("cpu_threads must be >= 1")
    torch.set_num_threads(cpu_threads)
    device = resolve_device(device_name)
    model, info = load_checkpoint(checkpoint, device)
    transform = image_transform(info["image_size"], architecture=info["architecture"])
    with Image.open(image_path) as image:
        images = transform(ImageOps.exif_transpose(image)).unsqueeze(0).to(device)
    probabilities = model(images).softmax(dim=1)[0].cpu()
    labels = info["class_names"]
    return {
        "dataset": info["dataset"],
        "device": str(device),
        "epoch": info["epoch"],
        "label": labels[probabilities.argmax().item()],
        "probabilities": dict(zip(labels, probabilities.tolist(), strict=True)),
    }
