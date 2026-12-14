import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image

from industrialvision.checkpoint import load_checkpoint
from industrialvision.cli import main
from industrialvision.config import load_config
from industrialvision.inference import evaluate_neu_checkpoint, predict_image
from industrialvision.splits import load_manifest, prepare_neu_cls
from industrialvision.train import train

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_smoke_cli_updates_weights_and_writes_checkpoint(tmp_path: Path) -> None:
    run = tmp_path / "smoke"
    assert (
        main(["smoke", "--config", str(CONFIGS / "smoke.yaml"), "--output", str(run)])
        == 0
    )
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["dataset"] == "synthetic"
    assert summary["validation"]["samples"] == 24
    assert summary["first_step"]["gradient_l2"] > 0
    assert summary["first_step"]["update_l2"] > 0
    for name in (
        "best.pt",
        "config.yaml",
        "environment.json",
        "history.csv",
        "learning_curves.png",
        "val_confusion.png",
    ):
        assert (run / name).stat().st_size > 0
    model, checkpoint = load_checkpoint(run / "best.pt", torch.device("cpu"))
    assert not model.training
    assert checkpoint["epoch"] == summary["best_epoch"]

    sample = tmp_path / "sample.png"
    Image.new("L", (32, 32), 100).save(sample)
    result = predict_image(run / "best.pt", sample, device_name="cpu", cpu_threads=2)
    assert result["dataset"] == "synthetic"
    assert len(result["probabilities"]) == 6
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["label"] == max(
        result["probabilities"], key=result["probabilities"].get
    )


def test_training_leaves_test_alone_and_eval_binds_split(
    example_neu: Path, tmp_path: Path
) -> None:
    manifest_path = tmp_path / "manifest.csv"
    prepare_neu_cls(example_neu, manifest_path, seed=42)
    manifest = load_manifest(manifest_path)
    for row in manifest.for_split("test"):
        (example_neu / row.path).unlink()
    config = replace(
        load_config(CONFIGS / "smoke.yaml"),
        epochs=1,
        data_root=str(example_neu),
        manifest=str(manifest_path),
    )
    run = tmp_path / "train"
    summary = train(config, run)
    actual = evaluate_neu_checkpoint(config, run / "best.pt", "val", tmp_path / "val")
    assert actual["confusion_matrix"] == summary["validation"]["confusion_matrix"]
    assert actual["loss"] == pytest.approx(summary["validation"]["loss"])
    with manifest_path.open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="trained with this NEU-CLS manifest"):
        evaluate_neu_checkpoint(config, run / "best.pt", "val", tmp_path / "mismatch")
