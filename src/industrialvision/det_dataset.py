"""Validate the official NEU-DET archive and translate VOC boxes to YOLO labels."""

import math
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import yaml
from PIL import Image

from industrialvision.reporting import file_sha256, write_csv, write_json
from industrialvision.splits import (
    CLASS_INDEX,
    CLASSES,
    IMAGE_SIZE,
    IMAGES_PER_CLASS,
    SPLITS,
    load_manifest,
    pixel_sha256,
    read_neu_image,
)

DET_PREFIX = {
    "crazing": "Cr",
    "inclusion": "In",
    "patches": "Pa",
    "pitted_surface": "PS",
    "rolled-in_scale": "RS",
    "scratches": "Sc",
}


@dataclass(frozen=True)
class Box:
    class_id: int
    xyxy: tuple[float, float, float, float]
    difficult: bool = False
    truncated: bool = False

    def yolo(self, size: tuple[int, int]) -> str:
        x1, y1, x2, y2 = self.xyxy
        width, height = size
        values = (
            (x1 + x2) / (2 * width),
            (y1 + y2) / (2 * height),
            (x2 - x1) / width,
            (y2 - y1) / height,
        )
        return f"{self.class_id} " + " ".join(f"{value:.7f}" for value in values)


def read_voc(
    path: Path, image_name: str, size: tuple[int, int]
) -> tuple[list[Box], bool]:
    width, height = size
    try:
        xml = ET.parse(path).getroot()
        internal_name = xml.findtext("filename", "").strip()
        short = internal_name == Path(image_name).stem
        if internal_name != image_name and not short:
            raise ValueError(f"filename {internal_name!r} does not name {image_name}")
        if (
            int(xml.findtext("size/width", "0")),
            int(xml.findtext("size/height", "0")),
        ) != size:
            raise ValueError("XML image dimensions differ from decoded image")
        boxes = []
        for obj in xml.findall("object"):
            name = obj.findtext("name", "").strip().replace("-", "_")
            if name not in CLASS_INDEX:
                raise ValueError(f"unknown box class {name!r}")
            xmin, ymin, xmax, ymax = (
                int(obj.findtext(f"bndbox/{key}", "0"))
                for key in ("xmin", "ymin", "xmax", "ymax")
            )
            if not (1 <= xmin <= xmax <= width and 1 <= ymin <= ymax <= height):
                raise ValueError(
                    f"box outside 1-based inclusive image bounds: {(xmin, ymin, xmax, ymax)}"
                )
            difficult, truncated = (
                int(obj.findtext(key, "0")) for key in ("difficult", "truncated")
            )
            if difficult not in (0, 1) or truncated not in (0, 1):
                raise ValueError("VOC flags must be 0 or 1")
            boxes.append(
                Box(
                    CLASS_INDEX[name],
                    (xmin - 1, ymin - 1, xmax, ymax),
                    bool(difficult),
                    bool(truncated),
                )
            )
        if not boxes:
            raise ValueError("image has no annotated boxes")
    except (ValueError, ET.ParseError) as exc:
        raise ValueError(f"Invalid NEU-DET annotation {path}: {exc}") from exc
    return boxes, short


def read_yolo_boxes(path: Path, size: tuple[int, int]) -> list[Box]:
    boxes = []
    width, height = size
    for line in path.read_text(encoding="utf-8").splitlines():
        class_id, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx), float(cy), float(w), float(h)
        class_id = int(class_id)
        x1, y1, x2, y2 = (
            (cx - w / 2) * width,
            (cy - h / 2) * height,
            (cx + w / 2) * width,
            (cy + h / 2) * height,
        )
        if not (
            0 <= class_id < len(CLASSES)
            and -1e-4 <= x1 < x2 <= width + 1e-4
            and -1e-4 <= y1 < y2 <= height + 1e-4
        ):
            raise ValueError(f"Invalid normalized box in {path}: {line}")
        boxes.append(
            Box(class_id, (max(0, x1), max(0, y1), min(width, x2), min(height, y2)))
        )
    return boxes


def pair_names(stem: str) -> tuple[str, str]:
    category, _, number = stem.rpartition("_")
    if (
        category not in DET_PREFIX
        or not re.fullmatch(r"[1-9][0-9]*", number)
        or int(number) > IMAGES_PER_CLASS
    ):
        raise ValueError(f"Unexpected NEU-DET sample name: {stem}")
    return category.replace("-", "_"), f"{DET_PREFIX[category]}_{number}.bmp"


def prepare_detection(
    root: Path, cls_root: Path, cls_manifest: Path, output: Path
) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a new NEU-DET output directory: {output}")
    images = {path.stem: path for path in (root / "IMAGES").glob("*.jpg")}
    annotations = {path.stem: path for path in (root / "ANNOTATIONS").glob("*.xml")}
    if (
        len(images) != IMAGES_PER_CLASS * len(CLASSES)
        or images.keys() != annotations.keys()
    ):
        raise ValueError(
            f"Expected 1800 paired JPG/XML files under {root}. See docs/data.md."
        )
    manifest = load_manifest(cls_manifest)
    reference = {row.path.casefold(): row for row in manifest.rows}
    rows = []
    omitted = []
    kept_by_digest = {}
    box_counts = Counter()
    image_counts = Counter()
    source_stats = Counter()
    retained_stats = Counter()
    largest_rmse = 0.0
    for stem, image_path in sorted(images.items()):
        label, cls_name = pair_names(stem)
        with Image.open(image_path) as jpeg:
            if jpeg.format != "JPEG" or jpeg.size != IMAGE_SIZE:
                raise ValueError(f"Expected original 200x200 JPEG: {image_path}")
            gray = jpeg.convert("L")
        boxes, short = read_voc(annotations[stem], image_path.name, IMAGE_SIZE)
        original = read_neu_image(cls_root / cls_name)
        difference = np.asarray(gray, dtype=np.float64) - np.asarray(
            original, dtype=np.float64
        )
        rmse = math.sqrt(float(np.square(difference).mean()))
        largest_rmse = max(largest_rmse, rmse)
        if rmse > 3.0:
            raise ValueError(
                f"DET image differs from the matching CLS sample (RMSE {rmse:.3f}): {image_path}"
            )

        flags = {
            "short_xml_filenames": int(short),
            "boxes": len(boxes),
            "secondary_class_boxes": sum(
                CLASSES[box.class_id] != label for box in boxes
            ),
            "difficult_boxes": sum(box.difficult for box in boxes),
            "truncated_boxes": sum(box.truncated for box in boxes),
        }
        source_stats.update(flags)
        digest = pixel_sha256(gray)
        row = reference.get(cls_name.casefold())
        if row is None:
            omitted.append((image_path.name, digest, label))
            continue
        if row.label != label or row.pixel_sha256 != pixel_sha256(original):
            raise ValueError(
                f"CLS split row disagrees with pixels or label for {cls_name}"
            )
        if digest in kept_by_digest:
            raise ValueError(
                f"Duplicate NEU-DET pixels in retained rows: {kept_by_digest[digest][0]}, {image_path.name}"
            )
        kept_by_digest[digest] = (image_path.name, label)
        retained_stats.update(flags)
        image_counts[row.split, label] += 1
        box_counts.update((row.split, CLASSES[box.class_id]) for box in boxes)
        rows.append((row.split, image_path, cls_name, label, digest, boxes))

    if {row[2].casefold() for row in rows} != reference.keys():
        raise ValueError("Unable to pair all retained CLS samples to NEU-DET")
    duplicates = []
    for filename, digest, label in omitted:
        if digest not in kept_by_digest or kept_by_digest[digest][1] != label:
            raise ValueError(
                f"Unassigned DET sample is not a confirmed duplicate: {filename}"
            )
        duplicates.append(
            {"discarded": filename, "retained": kept_by_digest[digest][0]}
        )

    output.mkdir(exist_ok=False, parents=True)
    for split in SPLITS:
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True)
    records = []
    for split, image, cls_name, label, digest, boxes in rows:
        shutil.copyfile(image, output / "images" / split / image.name)
        label_path = output / "labels" / split / f"{image.stem}.txt"
        label_path.write_text(
            "\n".join(box.yolo(IMAGE_SIZE) for box in boxes) + "\n", encoding="ascii"
        )
        records.append(
            {
                "split": split,
                "image": image.name,
                "cls_image": cls_name,
                "image_class": label,
                "pixel_sha256": digest,
                "boxes": len(boxes),
            }
        )
    (output / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                # Avoid Ultralytics guessing LVIS from absolute path substrings.
                "train": ["images/train"],
                "val": ["images/val"],
                "test": ["images/test"],
                "names": list(CLASSES),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    write_csv(output / "manifest.csv", records)
    audit = {
        "dataset": "NEU-DET",
        "classification_manifest_sha256": manifest.sha256,
        "manifest_sha256": file_sha256(output / "manifest.csv"),
        "original_images": len(images),
        "retained_images": len(rows),
        "exact_duplicates": duplicates,
        "image_class_mapping": DET_PREFIX,
        "box_class_ids": CLASS_INDEX,
        "max_matching_cls_det_rmse": largest_rmse,
        "coordinate_conversion": "VOC 1-based inclusive to 0-based half-open pixels to normalized xywh",
        "source_annotations": dict(source_stats),
        "retained_annotations": dict(retained_stats),
        "image_counts_by_split_and_primary_class": {
            split: {c: image_counts[split, c] for c in CLASSES} for split in SPLITS
        },
        "box_counts_by_split_and_box_class": {
            split: {c: box_counts[split, c] for c in CLASSES} for split in SPLITS
        },
    }
    write_json(output / "audit.json", audit)
    return audit
