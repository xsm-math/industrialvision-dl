"""Evaluate seeded, paired image corruptions on a fixed NEU-CLS holdout."""

import hashlib
import logging
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch import nn

from industrialvision.checkpoint import load_checkpoint
from industrialvision.data import image_transform, preprocessing
from industrialvision.metrics import ClassificationMetrics
from industrialvision.reporting import plot_robustness, write_csv, write_json
from industrialvision.runtime import environment, resolve_device
from industrialvision.splits import (
    CLASS_INDEX,
    CLASSES,
    load_manifest,
    pixel_sha256,
    read_neu_image,
)
from industrialvision.suite import verified_suite_runs

LOGGER = logging.getLogger(__name__)
LEVELS = {
    "noise": (0.03, 0.06, 0.12),
    "blur": (0.75, 1.5, 3.0),
    "brightness": (0.5, 0.75, 1.25, 1.5),
}


def corrupt(
    image: Image.Image, family: str, strength: float, *, seed: int, filename: str
) -> Image.Image:
    if family == "clean":
        return image
    if family == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=strength))
    pixels = np.asarray(image, dtype=np.float32)
    if family == "noise":
        key = hashlib.blake2b(f"{seed}:{filename}".encode(), digest_size=8).digest()
        rng = np.random.default_rng(int.from_bytes(key, "little"))
        pixels = pixels + (strength * 255) * rng.standard_normal(
            pixels.shape, dtype=np.float32
        )
    elif family == "brightness":
        pixels = pixels * strength
    else:
        raise ValueError(f"Unknown perturbation: {family}")
    return Image.fromarray(np.rint(np.clip(pixels, 0, 255)).astype(np.uint8))


@torch.inference_mode()
def score_batch(
    model: nn.Module, images: torch.Tensor, targets: torch.Tensor, batch_size: int
) -> tuple[dict, list[int]]:
    criterion = nn.CrossEntropyLoss()
    metrics = ClassificationMetrics(CLASSES)
    predictions = []
    for inputs, labels in zip(
        images.split(batch_size), targets.split(batch_size), strict=True
    ):
        logits = model(inputs)
        metrics.update(logits, labels, criterion(logits, labels).item())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return metrics.compute(), predictions


def draw_error(
    original: Image.Image,
    changed: Image.Image,
    filename: str,
    expected: str,
    predicted: str,
    case: str,
    path: Path,
) -> None:
    canvas = Image.new("RGB", (492, 284), "#14232d")
    for image, left in ((original, 0), (changed, 252)):
        canvas.paste(image.resize((240, 240)).convert("RGB"), (left, 44))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    draw.text((6, 5), filename, font=font, fill="white")
    draw.text((6, 24), f"Clean | {expected}", font=font, fill="white")
    draw.text((258, 24), f"{case} | {predicted}", font=font, fill="#ffb347")
    canvas.save(path)


def evaluate_robustness(
    suite_root: Path, output: Path, device_name: str, seed: int
) -> dict:
    if not (suite_root / "comparison.csv").is_file():
        raise FileNotFoundError(
            "Complete the frozen classification test stage before robustness evaluation"
        )
    selection, runs = verified_suite_runs(suite_root)
    device = resolve_device(device_name)
    first_config = runs[0][1]
    torch.set_num_threads(first_config.cpu_threads)
    manifest = load_manifest(Path(first_config.manifest))
    rows = manifest.for_split("test")
    originals = [
        read_neu_image(Path(first_config.data_root) / row.path) for row in rows
    ]
    if any(
        pixel_sha256(image) != row.pixel_sha256
        for row, image in zip(rows, originals, strict=True)
    ):
        raise ValueError("Test pixels differ from the fixed NEU-CLS manifest")
    labels = [CLASS_INDEX[row.label] for row in rows]
    targets = torch.tensor(labels, device=device)

    transforms = {}
    models = []
    for record, config, run in runs:
        model, info = load_checkpoint(run / "best.pt", device)
        channels, _, _ = preprocessing(info["architecture"])
        key = (channels, info["image_size"])
        if key not in transforms:
            transforms[key] = image_transform(
                info["image_size"], architecture=info["architecture"]
            )
        models.append((record, config.batch_size, key, model))

    output.mkdir(exist_ok=False, parents=True)
    case_dir = output / "cases"
    case_dir.mkdir()
    results = []
    errors = []
    examples = []
    clean_predictions = {}
    conditions = [
        ("clean", 0.0),
        *((kind, level) for kind, levels in LEVELS.items() for level in levels),
    ]
    reference = (selection["selected_variant"], selection["reference_seed"])
    for family, strength in conditions:
        changed = [
            corrupt(image, family, strength, seed=seed, filename=row.path)
            for row, image in zip(rows, originals, strict=True)
        ]
        tensors = {
            key: torch.stack([transform(image) for image in changed]).to(device)
            for key, transform in transforms.items()
        }
        for record, batch_size, key, model in models:
            report, predicted = score_batch(model, tensors[key], targets, batch_size)
            variant_seed = (record["variant"], record["seed"])
            if family == "clean":
                clean_predictions[variant_seed] = predicted
            result = {
                "variant": record["variant"],
                "seed": record["seed"],
                "corruption": family,
                "strength": strength,
                "samples": report["samples"],
                "accuracy": report["accuracy"],
                "macro_f1": report["macro_f1"],
            }
            results.append(result)
            saved = 0
            for i, (row, true, guess) in enumerate(
                zip(rows, labels, predicted, strict=True)
            ):
                if true == guess:
                    continue
                was_correct = clean_predictions[variant_seed][i] == true
                error = {
                    "variant": record["variant"],
                    "seed": record["seed"],
                    "corruption": family,
                    "strength": strength,
                    "path": row.path,
                    "true": CLASSES[true],
                    "predicted": CLASSES[guess],
                    "clean_correct": was_correct,
                }
                errors.append(error)
                if (
                    variant_seed == reference
                    and saved < 2
                    and (family == "clean" or was_correct)
                ):
                    name = f"{family}-{strength:g}-{Path(row.path).stem}.png"
                    draw_error(
                        originals[i],
                        changed[i],
                        row.path,
                        CLASSES[true],
                        CLASSES[guess],
                        f"{family} {strength:g}",
                        case_dir / name,
                    )
                    examples.append({**error, "file": name})
                    saved += 1
        LOGGER.info(
            "completed %s %.3g on %d checkpoints", family, strength, len(models)
        )

    grouped = defaultdict(list)
    for row in results:
        grouped[row["variant"], row["corruption"], row["strength"]].append(row)
    aggregate = []
    for (variant, family, strength), group in grouped.items():
        record = {
            "variant": variant,
            "corruption": family,
            "strength": strength,
            "repeats": len(group),
        }
        for metric in ("accuracy", "macro_f1"):
            values = [row[metric] for row in group]
            record[f"mean_{metric}"] = fmean(values)
            record[f"sd_{metric}"] = stdev(values) if len(values) > 1 else 0.0
        aggregate.append(record)
    clean = {row["variant"]: row for row in aggregate if row["corruption"] == "clean"}
    for row in aggregate:
        for metric in ("accuracy", "macro_f1"):
            row[f"delta_{metric}"] = (
                row[f"mean_{metric}"] - clean[row["variant"]][f"mean_{metric}"]
            )
    write_csv(output / "robustness.csv", results)
    write_csv(output / "aggregate.csv", aggregate)
    if errors:
        write_csv(output / "errors.csv", errors)
    for metric in ("accuracy", "macro_f1"):
        plot_robustness(aggregate, metric, output / f"{metric}.png")
    report = {
        "dataset": "neu-cls",
        "split": "test",
        "manifest_sha256": manifest.sha256,
        "perturbation_seed": seed,
        "checkpoints": len(models),
        "image_count_per_condition": len(rows),
        "environment": environment(device),
        "conditions": conditions,
        "levels": LEVELS,
        "selected_variant": reference[0],
        "reference_seed": reference[1],
        "error_examples": examples,
        "errors_total": len(errors),
    }
    write_json(output / "summary.json", report)
    return {key: value for key, value in report.items() if key != "error_examples"}
