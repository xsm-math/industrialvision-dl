from pathlib import Path

import pytest
from PIL import Image

from industrialvision.splits import (
    CLASSES,
    allocate_counts,
    label_from_filename,
    load_manifest,
    prepare_neu_cls,
    split_counts,
)


def test_official_labels_and_apportionment() -> None:
    names = ["Cr_300.bmp", "In_1.bmp", "Pa_1.bmp", "PS_1.bmp", "RS_1.bmp", "Sc_1.bmp"]
    assert tuple(label_from_filename(name) for name in names) == CLASSES
    assert allocate_counts(300) == [210, 45, 45]
    assert allocate_counts(299) == [209, 45, 45]
    with pytest.raises(ValueError, match="filename"):
        label_from_filename("../Cr_1.bmp")


def test_prepare_is_reproducible_and_deduplicates(
    example_neu: Path, tmp_path: Path
) -> None:
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    audit = prepare_neu_cls(example_neu, first, seed=42)
    prepare_neu_cls(example_neu, second, seed=42)
    assert first.read_bytes() == second.read_bytes()
    assert prepare_neu_cls(example_neu, first, seed=42) == audit
    with pytest.raises(FileExistsError, match="Different split data"):
        prepare_neu_cls(example_neu, first, seed=99)
    assert audit["original_files"] == 60
    assert audit["unique_images"] == 59
    assert audit["exact_duplicates"] == [
        {"kept": "Pa_1.bmp", "discarded": "Pa_2.bmp", "label": "patches"}
    ]
    assert audit["near_duplicate_screen"]["candidate_pairs"] == []
    manifest = load_manifest(first)
    assert manifest.sha256 == audit["manifest_sha256"]
    assert len({row.pixel_sha256 for row in manifest.rows}) == 59
    assert split_counts(manifest.rows) == audit["counts"]
    for label in CLASSES:
        expected = allocate_counts(9 if label == "patches" else 10)
        assert [
            sum(row.label == label for row in manifest.for_split(name))
            for name in ("train", "val", "test")
        ] == expected


def test_conflicting_duplicate_rejected(example_neu: Path, tmp_path: Path) -> None:
    (example_neu / "Cr_1.bmp").write_bytes((example_neu / "In_1.bmp").read_bytes())
    with pytest.raises(ValueError, match="Conflicting labels"):
        prepare_neu_cls(example_neu, tmp_path / "bad.csv", seed=42)


def test_invalid_image_rejected(example_neu: Path, tmp_path: Path) -> None:
    Image.new("RGB", (200, 200)).save(example_neu / "Cr_1.bmp")
    with pytest.raises(ValueError, match="grayscale BMP"):
        prepare_neu_cls(example_neu, tmp_path / "bad.csv", seed=42)


def test_manifest_detects_cross_split_duplicate_hash(tmp_path: Path) -> None:
    manifest = tmp_path / "duplicated.csv"
    digest = "b" * 64
    manifest.write_text(
        f"path,label,pixel_sha256,split\nCr_1.bmp,crazing,{digest},train\nCr_2.bmp,crazing,{digest},test\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate path or pixels"):
        load_manifest(manifest)
