from pathlib import Path

import torch
from torch import nn

from industrialvision.data import SYNTHETIC_CLASSES
from industrialvision.models import ARCHITECTURES, build_model
from industrialvision.splits import CLASSES


def save_checkpoint(path: Path, model: nn.Module, metadata: dict) -> None:
    temporary = path.with_suffix(".tmp")
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(
        {
            "format_version": 1,
            "architecture": "simple_cnn",
            "model_state": state,
            **metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("format_version") != 1
        or payload.get("architecture") not in ARCHITECTURES
    ):
        raise ValueError(f"Unsupported IndustrialVision-DL checkpoint: {path}")
    classes_by_dataset = {
        "neu-cls": list(CLASSES),
        "synthetic": list(SYNTHETIC_CLASSES),
    }
    if (
        payload.get("dataset") not in classes_by_dataset
        or payload.get("class_names") != classes_by_dataset[payload["dataset"]]
    ):
        raise ValueError(f"Invalid dataset or class order in checkpoint: {path}")
    if type(payload.get("image_size")) is not int or payload["image_size"] < 16:
        raise ValueError(f"Invalid image size in checkpoint: {path}")
    model = build_model(
        payload["architecture"], len(payload["class_names"]), dropout=payload["dropout"]
    )
    model.load_state_dict(payload.pop("model_state"))
    return model.to(device).eval(), payload
