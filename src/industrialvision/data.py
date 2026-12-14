import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from industrialvision.models import RESNET_ARCHITECTURES
from industrialvision.splits import CLASS_INDEX, SplitRow, pixel_sha256, read_neu_image

SYNTHETIC_CLASSES = (
    "vertical_stripes",
    "horizontal_stripes",
    "descending_stripes",
    "ascending_stripes",
    "checkerboard",
    "disk",
)


def preprocessing(architecture: str) -> tuple[int, list[float], list[float]]:
    if architecture in RESNET_ARCHITECTURES:
        return 3, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    return 1, [0.5], [0.5]


def image_transform(
    image_size: int,
    *,
    architecture: str = "simple_cnn",
    augment: bool = False,
    brightness_jitter: float = 0.0,
) -> v2.Compose:
    channels, mean, std = preprocessing(architecture)
    operations = [
        v2.ToImage(),
        v2.Grayscale(num_output_channels=channels),
        v2.Resize((image_size, image_size), antialias=True),
    ]
    if augment:
        operations.extend(
            [v2.RandomHorizontalFlip(p=0.5), v2.RandomVerticalFlip(p=0.5)]
        )
        if brightness_jitter:
            operations.append(
                v2.RandomApply([v2.ColorJitter(brightness=brightness_jitter)], p=0.5)
            )
    operations.extend(
        [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=mean, std=std)]
    )
    return v2.Compose(operations)


class NeuClsDataset(Dataset):
    def __init__(self, root: Path, rows: list[SplitRow], transform: v2.Compose) -> None:
        if not root.is_dir():
            raise FileNotFoundError(
                f"NEU-CLS directory {root} is missing. See docs/data.md."
            )
        self.root = root
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image = read_neu_image(self.root / row.path)
        if pixel_sha256(image) != row.pixel_sha256:
            raise ValueError(
                f"Image pixels differ from the manifest: {self.root / row.path}"
            )
        return self.transform(image), CLASS_INDEX[row.label]


class SyntheticDataset(Dataset):
    """Geometric patterns for verifying the pipeline with no dataset download."""

    def __init__(
        self, samples_per_class: int, seed: int, transform: v2.Compose
    ) -> None:
        self.samples_per_class = samples_per_class
        self.seed = seed
        self.transform = transform
        y, x = np.mgrid[:32, :32]
        self.masks = (
            x % 8 < 3,
            y % 8 < 3,
            (x + y) % 10 < 3,
            (x - y) % 10 < 3,
            (x // 6 + y // 6) % 2 == 0,
            (x - 16) ** 2 + (y - 16) ** 2 < 81,
        )

    def __len__(self) -> int:
        return len(SYNTHETIC_CLASSES) * self.samples_per_class

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        label = index // self.samples_per_class
        rng = np.random.default_rng([self.seed, index])
        pixels = 48.0 + 142.0 * self.masks[label] + rng.normal(0, 12.0, size=(32, 32))
        image = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
        return self.transform(image), label


def seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    workers: int,
    seed: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=seed_worker,
    )
