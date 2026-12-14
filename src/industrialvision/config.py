from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml

from industrialvision.models import ARCHITECTURES

DEVICES = ("auto", "cpu", "cuda", "mps")


@dataclass(frozen=True)
class Config:
    seed: int
    device: str
    cpu_threads: int
    num_workers: int
    deterministic: bool
    image_size: int
    augment: bool
    dropout: float
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    data_root: str | None = None
    manifest: str | None = None
    architecture: str = "simple_cnn"
    backbone_lr: float | None = None
    brightness_jitter: float = 0.0
    scheduler_patience: int | None = None
    scheduler_factor: float = 0.5
    early_stopping_patience: int | None = None

    def __post_init__(self) -> None:
        minimums = {
            "seed": 0,
            "cpu_threads": 1,
            "num_workers": 0,
            "image_size": 16,
            "batch_size": 1,
            "epochs": 1,
        }
        for field, minimum in minimums.items():
            value = getattr(self, field)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field} must be an integer >= {minimum}")
        if self.seed >= 2**32:
            raise ValueError("seed must be < 2**32")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {', '.join(DEVICES)}")
        for field in ("deterministic", "augment"):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be a YAML boolean")
        for field in (
            "dropout",
            "learning_rate",
            "weight_decay",
            "brightness_jitter",
            "scheduler_factor",
        ):
            value = getattr(self, field)
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{field} must be a finite number")
        if (
            not 0 <= self.dropout < 1
            or self.learning_rate <= 0
            or self.weight_decay < 0
        ):
            raise ValueError(
                "require 0 <= dropout < 1, learning_rate > 0, weight_decay >= 0"
            )
        for field in ("data_root", "manifest"):
            value = getattr(self, field)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field} must be a non-empty path")
        if (self.data_root is None) != (self.manifest is None):
            raise ValueError("data_root and manifest must be set together")
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {', '.join(ARCHITECTURES)}")
        if self.architecture == "resnet18_finetune":
            if (
                type(self.backbone_lr) not in (float, int)
                or not isfinite(self.backbone_lr)
                or self.backbone_lr <= 0
            ):
                raise ValueError("resnet18_finetune requires a finite backbone_lr > 0")
        elif self.backbone_lr is not None:
            raise ValueError("backbone_lr applies to resnet18_finetune")
        if not 0 <= self.brightness_jitter <= 1 or not 0 < self.scheduler_factor < 1:
            raise ValueError(
                "require brightness_jitter in [0, 1] and scheduler_factor in (0, 1)"
            )
        for field, minimum in (
            ("scheduler_patience", 0),
            ("early_stopping_patience", 1),
        ):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < minimum):
                raise ValueError(f"{field} must be an integer >= {minimum} or null")


def load_config(path: Path) -> Config:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict):
            raise TypeError("expected a YAML mapping")
        return Config(**values)
    except (yaml.YAMLError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid config {path}: {exc}") from exc
