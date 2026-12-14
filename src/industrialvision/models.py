import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

RESNET_ARCHITECTURES = ("resnet18_frozen", "resnet18_finetune")
ARCHITECTURES = ("simple_cnn", *RESNET_ARCHITECTURES)


class SpatialAveragePool(nn.AdaptiveAvgPool2d):
    def __init__(self) -> None:
        super().__init__((2, 2))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not features.is_cuda or not torch.are_deterministic_algorithms_enabled():
            return super().forward(features)
        # CUDA adaptive-pool backward is unavailable in strict deterministic mode.
        height, width = features.shape[-2:]
        cells = []
        for row in range(2):
            top, bottom = row * height // 2, ((row + 1) * height + 1) // 2
            for col in range(2):
                left, right = col * width // 2, ((col + 1) * width + 1) // 2
                cells.append(features[..., top:bottom, left:right].mean(dim=(-2, -1)))
        return torch.stack(cells, dim=-1).reshape(*features.shape[:-2], 2, 2)


class SimpleCNN(nn.Module):
    """Three convolution blocks with a small spatial classification head."""

    def __init__(self, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            SpatialAveragePool(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 2 * 2, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


class TransferResNet18(nn.Module):
    """Train the classification head, optionally together with stage 4."""

    def __init__(
        self, num_classes: int, dropout: float, *, finetune: bool, pretrained: bool
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.requires_grad_(False)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(self.backbone.fc.in_features, num_classes)
        )
        self.finetune = finetune
        if finetune:
            self.backbone.layer4.requires_grad_(True)

    def train(self, mode: bool = True) -> "TransferResNet18":
        super().train(mode)
        if mode:
            # Keep frozen BatchNorm buffers fixed as well as frozen parameters.
            self.backbone.eval()
            self.backbone.fc.train()
            if self.finetune:
                self.backbone.layer4.train()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)


def build_model(
    architecture: str, num_classes: int, dropout: float, *, pretrained: bool = False
) -> nn.Module:
    if architecture == "simple_cnn":
        return SimpleCNN(num_classes, dropout)
    if architecture in RESNET_ARCHITECTURES:
        return TransferResNet18(
            num_classes,
            dropout,
            finetune=architecture == "resnet18_finetune",
            pretrained=pretrained,
        )
    raise ValueError(f"Unknown classification architecture: {architecture}")
