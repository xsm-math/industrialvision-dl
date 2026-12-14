from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from industrialvision import runtime
from industrialvision.config import load_config
from industrialvision.data import NeuClsDataset, image_transform
from industrialvision.metrics import ClassificationMetrics
from industrialvision.models import SimpleCNN
from industrialvision.splits import SplitRow, pixel_sha256


def test_loader_grayscale_and_content_verification(tmp_path: Path) -> None:
    image = Image.new("L", (200, 200), 127)
    path = tmp_path / "Cr_1.bmp"
    image.save(path)
    dataset = NeuClsDataset(
        tmp_path,
        [SplitRow(path.name, "crazing", pixel_sha256(image), "val")],
        image_transform(32),
    )
    pixels, label = dataset[0]
    assert pixels.shape == (1, 32, 32)
    assert label == 0
    assert pixels.dtype == torch.float32
    assert pixels.mean().item() == pytest.approx(2 * (127 / 255) - 1, abs=1e-6)
    Image.new("L", (200, 200), 128).save(path)
    with pytest.raises(ValueError, match="differ from the manifest"):
        dataset[0]


def test_eval_transform_is_fixed_even_when_rng_changes() -> None:
    sample = Image.fromarray(np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1)))
    clean = image_transform(32)
    torch.manual_seed(0)
    expected = clean(sample)
    torch.manual_seed(4)
    assert torch.equal(expected, clean(sample))
    torch.manual_seed(0)
    assert not torch.equal(expected, image_transform(32, augment=True)(sample))


def test_cnn_outputs_logits_and_gradients() -> None:
    torch.set_num_threads(2)
    model = SimpleCNN(6, 0.15)
    logits = model(torch.randn(4, 1, 32, 32))
    assert logits.shape == (4, 6)
    nn.CrossEntropyLoss()(logits, torch.tensor([0, 1, 1, 5])).backward()
    assert torch.isfinite(model.features[0].weight.grad).all()
    assert model.features[0].weight.grad.norm() > 0


def test_metrics_weight_samples_and_handle_missing_predictions() -> None:
    metrics = ClassificationMetrics(("a", "b", "c"))
    metrics.update(
        torch.tensor([[4, 2, 0], [3, 2, 0], [0, 4, 1]]), torch.tensor([0, 1, 1]), 1.0
    )
    metrics.update(torch.tensor([[0, 4, 2]]), torch.tensor([2]), 2.0)
    report = metrics.compute()
    assert report["confusion_matrix"] == [[1, 0, 0], [1, 1, 0], [0, 1, 0]]
    assert report["loss"] == 1.25
    assert report["accuracy"] == 0.5
    assert report["macro_f1"] == pytest.approx((2 / 3 + 1 / 2) / 3)
    assert report["per_class"]["c"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 1,
    }


def test_device_auto_resolves_available_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime, "available_devices", lambda: {"cuda": False, "mps": True, "cpu": True}
    )
    assert runtime.resolve_device("auto").type == "mps"
    assert runtime.resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        runtime.resolve_device("cuda")


def test_yaml_rejects_unknown_settings(tmp_path: Path) -> None:
    config = tmp_path / "typo.yaml"
    config.write_text("learn_rate: 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="learn_rate"):
        load_config(config)
