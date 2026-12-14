"""Local YOLO11n training, evaluation and class-aware error inspection."""

import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

from industrialvision.det_dataset import Box, pair_names, read_yolo_boxes
from industrialvision.reporting import file_sha256, read_json, write_json
from industrialvision.runtime import environment, resolve_device
from industrialvision.splits import CLASSES, IMAGE_SIZE


def make_yolo(weights: Path):
    if not weights.is_file():
        raise FileNotFoundError(
            f"Local detector weights missing: {weights}. See docs/data.md."
        )
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("data/ultralytics").resolve()))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    try:
        from ultralytics import YOLO, settings
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install the detection extra with pip install -e '.[detect]'"
        ) from exc
    settings.update({"sync": False})
    return YOLO(str(weights))


def detector_data(data: Path) -> tuple[Path, dict]:
    audit = read_json(data / "audit.json")
    if (
        audit["dataset"] != "NEU-DET"
        or file_sha256(data / "manifest.csv") != audit["manifest_sha256"]
    ):
        raise ValueError(f"Invalid detection split manifest: {data}")
    return (data / "dataset.yaml").resolve(), audit


def detector_config(path: Path) -> tuple[Path, dict]:
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        weights = Path(config.pop("weights"))
        if set(config) & {
            "data",
            "device",
            "project",
            "name",
            "exist_ok",
            "save",
            "plots",
            "val",
            "split",
        }:
            raise ValueError("use CLI for data, output, device and split")
    except (ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid detector config {path}: {exc}") from exc
    return weights, config


def backend(device: torch.device) -> int | str:
    return 0 if device.type == "cuda" else device.type


def train_detector(
    data: Path, config_path: Path, output: Path, device_name: str
) -> dict:
    dataset, audit = detector_data(data)
    weights, config = detector_config(config_path)
    device = resolve_device(device_name)
    torch.set_num_threads(4)
    model = make_yolo(weights)
    output.mkdir(exist_ok=False, parents=True)
    started = perf_counter()
    model.train(
        data=str(dataset),
        device=backend(device),
        project=str(output.resolve()),
        name="fit",
        exist_ok=False,
        val=True,
        save=True,
        plots=False,
        **config,
    )
    best = output / "fit" / "weights" / "best.pt"
    result = {
        "dataset": "NEU-DET",
        "mode": "full",
        "model": "YOLO11n",
        "manifest_sha256": audit["manifest_sha256"],
        "initial_weights_sha256": file_sha256(weights),
        "best_checkpoint_sha256": file_sha256(best),
        "training_seconds": perf_counter() - started,
        "parameters": sum(param.numel() for param in model.model.parameters()),
        "ultralytics": version("ultralytics"),
        "environment": environment(device),
        "config": config,
    }
    write_json(output / "training.json", result)
    return result


def examples(data: Path, split: str) -> list[Path]:
    return sorted((data / "images" / split).glob("*.jpg"))


def smoke_detector(data: Path, config_path: Path, output: Path) -> dict:
    _, audit = detector_data(data)
    weights, config = detector_config(config_path)
    torch.set_num_threads(4)
    model = make_yolo(weights)
    first_per_class = {}
    for image in examples(data, "val"):
        first_per_class.setdefault(pair_names(image.stem)[0], image)
    inputs = list(first_per_class.values())
    if len(inputs) != len(CLASSES):
        raise ValueError("Expected all NEU-DET primary classes in validation")
    samples = []
    for path in inputs:
        with Image.open(path) as image:
            pixels = np.asarray(
                image.convert("RGB").resize((config["imgsz"], config["imgsz"]))
            )
        samples.append(pixels)
    batch = torch.from_numpy(np.stack(samples)).permute(0, 3, 1, 2).float() / 255
    with torch.inference_mode():
        head_output = model.model.eval()(batch)
    head = head_output[0] if isinstance(head_output, tuple) else head_output
    if head.ndim != 3 or head.shape[0] != len(inputs) or not torch.isfinite(head).all():
        raise RuntimeError(
            "Detector smoke forward produced invalid raw boxes or class scores"
        )
    outputs = model.predict(
        source=[str(path) for path in inputs],
        device="cpu",
        imgsz=config["imgsz"],
        conf=0.25,
        verbose=False,
        save=False,
    )
    checks = []
    for path, prediction in zip(inputs, outputs, strict=True):
        truth = read_yolo_boxes(
            data / "labels" / "val" / f"{path.stem}.txt", IMAGE_SIZE
        )
        if (
            prediction.orig_shape != IMAGE_SIZE
            or not torch.isfinite(prediction.boxes.data).all()
        ):
            raise RuntimeError(f"Invalid detector output for {path}")
        checks.append(
            {
                "image": path.name,
                "annotation_boxes": len(truth),
                "output_boxes": len(prediction.boxes),
            }
        )
    output.mkdir(exist_ok=False, parents=True)
    result = {
        "kind": "load_and_forward_smoke",
        "device": "cpu",
        "manifest_sha256": audit["manifest_sha256"],
        "checkpoint_sha256": file_sha256(weights),
        "images": checks,
        "weights_task": model.task,
        "finite_raw_head_shape": list(head.shape),
    }
    write_json(output / "smoke.json", result)
    return result


def iou(first: Box, second: Box) -> float:
    x1, y1, x2, y2 = first.xyxy
    a1, b1, a2, b2 = second.xyxy
    overlap = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - overlap
    return overlap / union if union > 0 else 0.0


def unmatched(
    truth: list[Box], predictions: list[tuple[Box, float]]
) -> tuple[set[int], set[int]]:
    available = set(range(len(truth)))
    false_positive = set()
    for index in sorted(range(len(predictions)), key=lambda i: (-predictions[i][1], i)):
        box, _ = predictions[index]
        matches = [
            (iou(box, truth[i]), -i)
            for i in available
            if truth[i].class_id == box.class_id
        ]
        best, negative_index = max(matches, default=(0.0, 0))
        if best >= 0.5:
            available.remove(-negative_index)
        else:
            false_positive.add(index)
    return false_positive, available


def draw_example(
    path: Path,
    truth: list[Box],
    predictions: list[tuple[Box, float]],
    fp: set[int],
    fn: set[int],
    output: Path,
) -> None:
    with Image.open(path) as image:
        image = image.convert("RGB").resize((400, 400), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (812, 446), "#15232d")
    canvas.paste(image, (0, 46))
    canvas.paste(image, (412, 46))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    draw.text((8, 4), path.name, font=font, fill="white")
    draw.text((8, 24), "Ground truth (red: missed)", font=font, fill="white")
    draw.text((420, 24), "Prediction (orange: false positive)", font=font, fill="white")
    for offset, boxes, errors, error_color in (
        (0, [(box, None) for box in truth], fn, "#ff6680"),
        (412, predictions, fp, "#ffb347"),
    ):
        for index, (box, score) in enumerate(boxes):
            x1, y1, x2, y2 = box.xyxy
            left, top = x1 * 2 + offset, y1 * 2 + 46
            color = error_color if index in errors else "#55e4cd"
            draw.rectangle(
                (left, top, min(x2 * 2 + offset, offset + 399), min(y2 * 2 + 46, 445)),
                outline=color,
                width=2,
            )
            label = CLASSES[box.class_id] + (
                f" {score:.2f}" if score is not None else ""
            )
            left = min(left, offset + 397 - draw.textlength(label, font=font))
            draw.text(
                (left, top),
                label,
                font=font,
                fill=color,
                stroke_width=1,
                stroke_fill="#14232b",
            )
    canvas.save(output)


def detection_cases(
    model, data: Path, split: str, output: Path, device: torch.device, imgsz: int
) -> dict:
    paths = examples(data, split)
    by_name = {path.name: path for path in paths}
    results = model.predict(
        source=str(data / "images" / split),
        batch=16,
        device=backend(device),
        imgsz=imgsz,
        conf=0.25,
        iou=0.7,
        verbose=False,
        save=False,
        stream=True,
    )
    candidates = []
    counts = Counter()
    for prediction in results:
        path = by_name[Path(prediction.path).name]
        truth = read_yolo_boxes(
            data / "labels" / split / f"{path.stem}.txt", IMAGE_SIZE
        )
        coords = prediction.boxes.xyxy.cpu().tolist()
        classes = prediction.boxes.cls.cpu().tolist()
        confidence = prediction.boxes.conf.cpu().tolist()
        boxes = [
            (Box(int(label), tuple(xyxy)), score)
            for xyxy, label, score in zip(coords, classes, confidence, strict=True)
        ]
        fp, fn = unmatched(truth, boxes)
        counts.update(
            images=1,
            false_positive=len(fp),
            false_negative=len(fn),
            matched=len(truth) - len(fn),
        )
        candidates.append((path, truth, boxes, fp, fn))
    if counts["images"] != len(paths):
        raise RuntimeError(
            f"Predicted {counts['images']} of {len(paths)} detection images"
        )
    case_dir = output / "cases"
    case_dir.mkdir()
    index = []
    for kind, error_index in (("false-positive", 3), ("false-negative", 4)):
        ranked = sorted(
            candidates, key=lambda row: (-len(row[error_index]), row[0].name)
        )
        for path, truth, boxes, fp, fn in ranked[:6]:
            if not (fp if error_index == 3 else fn):
                continue
            filename = f"{kind}-{path.stem}.png"
            draw_example(path, truth, boxes, fp, fn, case_dir / filename)
            index.append(
                {
                    "kind": kind,
                    "source": path.name,
                    "file": filename,
                    "false_positive": len(fp),
                    "false_negative": len(fn),
                }
            )
    first_per_class = {}
    for row in sorted(
        candidates, key=lambda item: (len(item[3]) + len(item[4]), item[0].name)
    ):
        first_per_class.setdefault(pair_names(row[0].stem)[0], row)
    for label, (path, truth, boxes, fp, fn) in first_per_class.items():
        filename = f"prediction-{label}.png"
        draw_example(path, truth, boxes, fp, fn, case_dir / filename)
        index.append(
            {
                "kind": "prediction",
                "source": path.name,
                "file": filename,
                "false_positive": len(fp),
                "false_negative": len(fn),
            }
        )
    return {
        "confidence": 0.25,
        "nms_iou": 0.7,
        "match_iou": 0.5,
        "counts": dict(counts),
        "examples": index,
    }


def evaluate_detector(
    data: Path,
    config_path: Path,
    checkpoint: Path,
    output: Path,
    split: str,
    device_name: str,
    *,
    save_cases: bool,
) -> dict:
    dataset, audit = detector_data(data)
    _, config = detector_config(config_path)
    device = resolve_device(device_name)
    torch.set_num_threads(4)
    model = make_yolo(checkpoint)
    if tuple(model.names[i] for i in range(len(model.names))) != CLASSES:
        raise ValueError("Checkpoint class order does not match NEU-DET")
    output.mkdir(exist_ok=False, parents=True)
    metrics = model.val(
        data=str(dataset),
        split=split,
        device=backend(device),
        workers=config["workers"],
        imgsz=config["imgsz"],
        batch=config["batch"],
        conf=0.001,
        iou=0.7,
        plots=False,
        project=str(output.resolve()),
        name="validator",
        exist_ok=False,
    )
    box = metrics.box
    result = {
        "dataset": "NEU-DET",
        "split": split,
        "images": len(examples(data, split)),
        "manifest_sha256": audit["manifest_sha256"],
        "checkpoint_sha256": file_sha256(checkpoint),
        "device": str(device),
        "imgsz": config["imgsz"],
        "inference_confidence_floor": 0.001,
        "nms_iou": 0.7,
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class": {
            CLASSES[int(c)]: {
                "precision": float(box.p[i]),
                "recall": float(box.r[i]),
                "ap50": float(box.ap50[i]),
                "ap50_95": float(box.ap[i]),
            }
            for i, c in enumerate(box.ap_class_index)
        },
    }
    write_json(output / "metrics.json", result)
    if save_cases:
        write_json(
            output / "cases.json",
            detection_cases(model, data, split, output, device, config["imgsz"]),
        )
    return result
