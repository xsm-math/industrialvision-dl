import csv
import hashlib
import io
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

PREFIX_TO_CLASS = {
    "cr": "crazing",
    "in": "inclusion",
    "pa": "patches",
    "ps": "pitted_surface",
    "rs": "rolled_in_scale",
    "sc": "scratches",
}
CLASSES = tuple(PREFIX_TO_CLASS.values())
CLASS_INDEX = {label: index for index, label in enumerate(CLASSES)}
SPLITS = ("train", "val", "test")
PERCENTAGES = (70, 15, 15)
IMAGES_PER_CLASS = 300
IMAGE_SIZE = (200, 200)
NEAR_DUPLICATE_RMSE = 3.0
FILENAME = re.compile(r"([a-z]{2})_([1-9][0-9]*)\.bmp", re.IGNORECASE)


@dataclass(frozen=True)
class Sample:
    path: str
    label: str
    pixel_sha256: str


@dataclass(frozen=True)
class SplitRow(Sample):
    split: str


@dataclass(frozen=True)
class Manifest:
    rows: list[SplitRow]
    sha256: str

    def for_split(self, split: str) -> list[SplitRow]:
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        return [row for row in self.rows if row.split == split]


def label_from_filename(name: str) -> str:
    match = FILENAME.fullmatch(name)
    if not match or not 1 <= int(match[2]) <= IMAGES_PER_CLASS:
        raise ValueError(f"Unexpected NEU-CLS image filename: {name}")
    prefix = match[1].lower()
    if prefix not in PREFIX_TO_CLASS:
        raise ValueError(f"Unknown NEU-CLS class prefix in {name}")
    return PREFIX_TO_CLASS[prefix]


def pixel_sha256(image: Image.Image) -> str:
    header = f"{image.mode}:{image.width}x{image.height}\0".encode("ascii")
    return hashlib.sha256(header + image.tobytes()).hexdigest()


def read_neu_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        if image.format != "BMP" or image.mode != "L" or image.size != IMAGE_SIZE:
            raise ValueError(f"Expected 200x200 grayscale BMP: {path}")
        return image.copy()


def allocate_counts(size: int) -> list[int]:
    """Allocate integer counts by largest remainder using train/val/test tie order."""
    quotas = [divmod(size * fraction, 100) for fraction in PERCENTAGES]
    counts = [whole for whole, _ in quotas]
    remainder_order = sorted(range(len(SPLITS)), key=lambda index: -quotas[index][1])
    for index in remainder_order[: size - sum(counts)]:
        counts[index] += 1
    return counts


def stratify(samples: list[Sample], seed: int) -> list[SplitRow]:
    rng = random.Random(seed)
    rows = []
    for label in CLASSES:
        members = sorted(
            (item for item in samples if item.label == label), key=lambda x: x.path
        )
        rng.shuffle(members)
        offset = 0
        for split, count in zip(SPLITS, allocate_counts(len(members)), strict=True):
            if not count:
                raise ValueError(f"Too few unique {label} samples to populate {split}")
            for item in members[offset : offset + count]:
                rows.append(SplitRow(item.path, item.label, item.pixel_sha256, split))
            offset += count
    return rows


def near_duplicate_summary(filenames: list[str], thumbnails: list[np.ndarray]) -> dict:
    flat = np.asarray(thumbnails, dtype=np.float64).reshape(len(thumbnails), -1)
    squared_norms = np.einsum("ij,ij->i", flat, flat)
    squared_errors = squared_norms[:, None] + squared_norms - 2 * (flat @ flat.T)
    np.fill_diagonal(squared_errors, np.inf)
    errors = np.sqrt(np.maximum(0, squared_errors) / flat.shape[1])
    first, second = np.where(np.triu(errors <= NEAR_DUPLICATE_RMSE, k=1))
    return {
        "thumbnail": "32x32 grayscale BOX resize, intensities 0-255",
        "threshold_rmse": NEAR_DUPLICATE_RMSE,
        "minimum_rmse": round(float(errors.min()), 4),
        "candidate_pairs": [
            [filenames[i], filenames[j], round(float(errors[i, j]), 4)]
            for i, j in zip(first, second, strict=True)
        ],
    }


def split_counts(rows: list[SplitRow]) -> dict[str, dict[str, int]]:
    counts = Counter((row.split, row.label) for row in rows)
    return {
        split: {label: counts[split, label] for label in CLASSES} for split in SPLITS
    }


def prepare_neu_cls(root: Path, output: Path, seed: int) -> dict:
    if not root.is_dir():
        raise FileNotFoundError(
            f"NEU-CLS directory {root} is missing. See docs/data.md."
        )
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    paths = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_file() and path.suffix.lower() == ".bmp"
        ),
        key=lambda path: path.name.casefold(),
    )
    labels = [label_from_filename(path.name) for path in paths]
    counts = Counter(labels)
    if any(counts[label] != IMAGES_PER_CLASS for label in CLASSES) or len(
        {path.name.casefold() for path in paths}
    ) != len(paths):
        raise ValueError(
            f"Expected {IMAGES_PER_CLASS} distinct BMP names per class in {root}, found {dict(counts)}"
        )

    unique: dict[str, Sample] = {}
    thumbnails = []
    duplicates = []
    for path, label in zip(paths, labels, strict=True):
        image = read_neu_image(path)
        digest = pixel_sha256(image)
        existing = unique.get(digest)
        if existing is not None:
            if existing.label != label:
                raise ValueError(
                    f"Conflicting labels for identical images: {existing.path}, {path.name}"
                )
            duplicates.append(
                {"kept": existing.path, "discarded": path.name, "label": label}
            )
            continue
        unique[digest] = Sample(path.name, label, digest)
        thumbnails.append(
            np.asarray(image.resize((32, 32), Image.Resampling.BOX)).ravel()
        )

    samples = list(unique.values())
    near_duplicates = near_duplicate_summary(
        [sample.path for sample in samples], thumbnails
    )
    if near_duplicates["candidate_pairs"]:
        raise ValueError(
            f"Review possible near duplicates before splitting: {near_duplicates['candidate_pairs'][:5]}"
        )
    rows = stratify(samples, seed)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, ["path", "label", "pixel_sha256", "split"], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(asdict(row) for row in rows)
    csv_bytes = stream.getvalue().encode("utf-8")

    audit = {
        "dataset": "NEU-CLS",
        "seed": seed,
        "classes": CLASS_INDEX,
        "target_percentages": dict(zip(SPLITS, PERCENTAGES, strict=True)),
        "original_files": len(paths),
        "original_image": {"format": "BMP", "mode": "L", "size": IMAGE_SIZE},
        "unique_images": len(samples),
        "exact_duplicates": duplicates,
        "near_duplicate_screen": near_duplicates,
        "counts": split_counts(rows),
        "manifest_sha256": hashlib.sha256(csv_bytes).hexdigest(),
    }
    audit_path = output.with_suffix(".audit.json")
    audit_bytes = (json.dumps(audit, indent=2) + "\n").encode("utf-8")
    files = {output: csv_bytes, audit_path: audit_bytes}
    for path, content in files.items():
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(
                f"Different split data already exists at {path}. Choose a new output path."
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    for path, content in files.items():
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(content)
    return audit


def load_manifest(path: Path) -> Manifest:
    content = path.read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8"), newline=""))
    if reader.fieldnames != ["path", "label", "pixel_sha256", "split"]:
        raise ValueError(f"Invalid NEU-CLS manifest header: {path}")
    rows = []
    seen_paths: set[str] = set()
    seen_hashes: set[str] = set()
    for record in reader:
        if None in record or not all(record.values()):
            raise ValueError(f"Invalid manifest row at line {reader.line_num}")
        row = SplitRow(**record)
        if row.label != label_from_filename(row.path) or row.split not in SPLITS:
            raise ValueError(f"Invalid class or split in manifest: {row.path}")
        if re.fullmatch(r"[0-9a-f]{64}", row.pixel_sha256) is None:
            raise ValueError(f"Invalid pixel hash in manifest: {row.path}")
        key = row.path.casefold()
        if key in seen_paths or row.pixel_sha256 in seen_hashes:
            raise ValueError(f"Duplicate path or pixels in manifest: {row.path}")
        seen_paths.add(key)
        seen_hashes.add(row.pixel_sha256)
        rows.append(row)
    if any(
        count == 0
        for counts in split_counts(rows).values()
        for count in counts.values()
    ):
        raise ValueError("Every split must contain every class")
    return Manifest(rows, hashlib.sha256(content).hexdigest())
