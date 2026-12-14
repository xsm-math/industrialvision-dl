import pytest
import torch
from PIL import Image
from torch import nn

from industrialvision.data import image_transform
from industrialvision.models import build_model


@pytest.mark.parametrize(
    "architecture,unfreeze", [("resnet18_frozen", False), ("resnet18_finetune", True)]
)
def test_resnet_only_updates_intended_parameters_and_bn(
    architecture: str, unfreeze: bool
) -> None:
    torch.set_num_threads(2)
    model = build_model(architecture, 6, 0.15).train()
    backbone = model.backbone
    first_running_mean = backbone.bn1.running_mean.clone()
    last_running_mean = backbone.layer4[0].bn1.running_mean.clone()
    logits = model(torch.randn(4, 3, 32, 32))
    nn.CrossEntropyLoss()(logits, torch.tensor([0, 1, 2, 3])).backward()
    assert logits.shape == (4, 6)
    assert torch.equal(backbone.bn1.running_mean, first_running_mean)
    assert torch.equal(backbone.layer4[0].bn1.running_mean, last_running_mean) is (
        not unfreeze
    )
    assert backbone.conv1.weight.grad is None
    assert (backbone.layer4[0].conv1.weight.grad is not None) is unfreeze
    assert backbone.fc[1].weight.grad is not None
    model.eval()
    assert not model.backbone.fc.training and not model.backbone.layer4.training


def test_grayscale_is_replicated_then_normalized_per_imagenet_channel() -> None:
    image = Image.new("L", (200, 200), color=128)
    sample = image_transform(96, architecture="resnet18_frozen")(image)
    expected = [
        (128 / 255 - m) / s
        for m, s in zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), strict=True)
    ]
    assert sample.shape == (3, 96, 96)
    assert sample[:, 0, 0].tolist() == pytest.approx(expected)
