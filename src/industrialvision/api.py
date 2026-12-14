from pathlib import Path
from typing import Annotated

from PIL import Image

from industrialvision.deployment import MAX_UPLOAD_BYTES, OrtClassifier


def create_app(bundle: Path, threads: int = 4):
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import RedirectResponse

    classifier = OrtClassifier(bundle, threads)
    app = FastAPI(
        title="IndustrialVision-DL",
        description="Six-class NEU-CLS surface defect prediction",
    )

    @app.get("/", include_in_schema=False)
    def index():
        return RedirectResponse("/docs")

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ready",
            "model": classifier.metadata["selected_variant"],
            "backend": "onnxruntime-cpu",
        }

    @app.post("/predict")
    def predict(file: Annotated[UploadFile, File()]) -> dict:
        contents = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Upload exceeds 8 MiB")
        try:
            return classifier.predict(contents)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(
                status_code=422, detail="Could not read a supported image"
            ) from exc

    return app


def serve(bundle: Path, threads: int, port: int) -> None:
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install the deployment extra with pip install -e '.[deploy]'"
        ) from exc
    uvicorn.run(create_app(bundle, threads), host="127.0.0.1", port=port)
