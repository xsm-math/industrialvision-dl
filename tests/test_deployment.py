import asyncio
from pathlib import Path

import numpy as np
import pytest

from industrialvision import api
from industrialvision.deployment import probability_array
from industrialvision.splits import CLASSES


def test_stable_probability_array() -> None:
    probabilities = probability_array(
        np.array([[10_000.0, 10_000.0, 9_999.0]], dtype=np.float32)
    )
    assert np.isfinite(probabilities).all()
    assert probabilities.sum() == pytest.approx(1.0)
    assert probabilities[0, 0] == probabilities[0, 1] > probabilities[0, 2]


def test_upload_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("python_multipart")
    httpx = pytest.importorskip("httpx")

    class ExampleClassifier:
        def __init__(self, *_args):
            self.metadata = {"selected_variant": "example"}

        def predict(self, contents: bytes) -> dict:
            if contents != b"test image bytes":
                raise ValueError("invalid image")
            return {
                "label": CLASSES[0],
                "probabilities": {
                    label: float(i == 0) for i, label in enumerate(CLASSES)
                },
            }

    monkeypatch.setattr(api, "OrtClassifier", ExampleClassifier)
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 32)

    async def check() -> None:
        transport = httpx.ASGITransport(app=api.create_app(tmp_path))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            assert (await client.get("/health")).json()["status"] == "ready"
            result = await client.post(
                "/predict",
                files={"file": ("sample.bmp", b"test image bytes", "image/bmp")},
            )
            assert result.status_code == 200 and result.json()["label"] == "crazing"
            assert (
                await client.post("/predict", files={"file": ("bad.bmp", b"bad")})
            ).status_code == 422
            assert (
                await client.post("/predict", files={"file": ("large.bmp", b"x" * 33)})
            ).status_code == 413

    asyncio.run(check())
