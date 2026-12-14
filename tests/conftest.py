from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from industrialvision import splits


@pytest.fixture
def example_neu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A small archive-shaped fixture with one exact same-class duplicate."""
    monkeypatch.setattr(splits, "IMAGES_PER_CLASS", 10)
    root = tmp_path / "NEU-CLS"
    root.mkdir()
    rng = np.random.default_rng(11)
    for prefix in ("Cr", "In", "Pa", "PS", "RS", "Sc"):
        for index in range(1, 11):
            pixels = rng.integers(0, 256, size=(200, 200), dtype=np.uint8)
            Image.fromarray(pixels).save(root / f"{prefix}_{index}.bmp")
    (root / "Pa_2.bmp").write_bytes((root / "Pa_1.bmp").read_bytes())
    return root
