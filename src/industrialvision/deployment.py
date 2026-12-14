"""Export the validation-selected classifier and verify CPU ONNX inference."""

import io
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from industrialvision.benchmark import benchmark_ms
from industrialvision.checkpoint import load_checkpoint
from industrialvision.data import (
    NeuClsDataset,
    image_transform,
    make_loader,
    preprocessing,
)
from industrialvision.metrics import ClassificationMetrics
from industrialvision.reporting import file_sha256, read_json, write_json
from industrialvision.runtime import environment
from industrialvision.splits import CLASSES, load_manifest, read_neu_image
from industrialvision.suite import verified_suite_runs

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
ATOL = 1e-4
RTOL = 1e-4


def add_onnx_runtime(path: Path, threads: int):
    if threads < 1:
        raise ValueError("CPU inference threads must be >= 1")
    try:
        import onnxruntime as ort
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install the deployment extra with pip install -e '.[deploy]'"
        ) from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def probability_array(logits: np.ndarray) -> np.ndarray:
    exponents = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exponents / exponents.sum(axis=-1, keepdims=True)


class OrtClassifier:
    def __init__(self, bundle: Path, threads: int = 4) -> None:
        self.metadata = read_json(bundle / "metadata.json")
        model = bundle / "model.onnx"
        if (
            self.metadata["version"] != 1
            or self.metadata["dataset"] != "neu-cls"
            or self.metadata["classes"] != list(CLASSES)
        ):
            raise ValueError("Unsupported IndustrialVision-DL ONNX metadata")
        if self.metadata["model_sha256"] != file_sha256(model):
            raise ValueError("ONNX model file differs from bundle metadata")
        self.session = add_onnx_runtime(model, threads)
        torch.set_num_threads(threads)
        self.transform = image_transform(
            self.metadata["image_size"], architecture=self.metadata["architecture"]
        )

    def logits(self, images: np.ndarray) -> np.ndarray:
        return self.session.run(["logits"], {"images": images})[0]

    def predict(self, image_bytes: bytes) -> dict:
        if not image_bytes or len(image_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError("Provide a non-empty image of at most 8 MiB")
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image exceeds 16 million pixels")
            images = self.transform(ImageOps.exif_transpose(image)).unsqueeze(0).numpy()
        probabilities = probability_array(self.logits(images))[0]
        return {
            "label": CLASSES[int(probabilities.argmax())],
            "probabilities": dict(zip(CLASSES, probabilities.tolist(), strict=True)),
            "model": self.metadata["selected_variant"],
        }


@torch.inference_mode()
def verify_export(model, ort: OrtClassifier, loader) -> dict:
    absolute_error = 0.0
    probability_error = 0.0
    total = 0
    agrees = 0
    metric = ClassificationMetrics(CLASSES)
    for images, target in loader:
        expected = model(images).numpy()
        actual = ort.logits(images.numpy())
        if not np.allclose(actual, expected, atol=ATOL, rtol=RTOL):
            raise RuntimeError(
                f"ONNX logits exceed tolerances (max abs {np.max(np.abs(expected - actual)):.6g})"
            )
        absolute_error = max(absolute_error, float(np.max(np.abs(actual - expected))))
        probability_error = max(
            probability_error,
            float(
                np.max(np.abs(probability_array(actual) - probability_array(expected)))
            ),
        )
        total += len(target)
        agrees += int(np.equal(actual.argmax(axis=1), expected.argmax(axis=1)).sum())
        torch_logits = torch.from_numpy(actual)
        loss = torch.nn.functional.cross_entropy(torch_logits, target).item()
        metric.update(torch_logits, target, loss)
    if agrees != total:
        raise RuntimeError(
            f"PyTorch and ONNX top-1 disagree on {total - agrees} test samples"
        )
    return {
        "images": total,
        "top1_identical": agrees,
        "max_abs_logit_difference": absolute_error,
        "max_abs_probability_difference": probability_error,
        "atol": ATOL,
        "rtol": RTOL,
        "test_metrics": metric.compute(),
    }


def export_selected(suite_root: Path, output: Path, threads: int) -> dict:
    if not (suite_root / "comparison.csv").is_file():
        raise FileNotFoundError(
            "Complete the held-out classification evaluation before ONNX export"
        )
    if threads < 1:
        raise ValueError("CPU inference threads must be >= 1")
    try:
        import onnx
        import onnxscript  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install the deployment extra with pip install -e '.[deploy]'"
        ) from exc
    torch.set_num_threads(threads)
    selection, runs = verified_suite_runs(suite_root)
    record, config, run = next(
        (row, cfg, path)
        for row, cfg, path in runs
        if row["variant"] == selection["selected_variant"]
        and row["seed"] == selection["reference_seed"]
    )
    device = torch.device("cpu")
    checkpoint = run / "best.pt"
    model, info = load_checkpoint(checkpoint, device)
    manifest = load_manifest(Path(config.manifest))
    root = Path(config.data_root)
    channels, means, stds = preprocessing(info["architecture"])
    size = info["image_size"]
    transform = image_transform(size, architecture=info["architecture"])
    image_row = manifest.for_split("val")[0]
    image_path = root / image_row.path
    sample = transform(read_neu_image(image_path)).unsqueeze(0)
    dummy = sample.repeat(2, 1, 1, 1)

    output.mkdir(exist_ok=False, parents=True)
    onnx_path = output / "model.onnx"
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["images"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=64)},),
        external_data=False,
        verbose=False,
    )
    onnx.checker.check_model(str(onnx_path))
    graph = onnx.load(str(onnx_path), load_external_data=False)
    metadata = {
        "version": 1,
        "dataset": "neu-cls",
        "selected_variant": record["variant"],
        "architecture": info["architecture"],
        "seed": record["seed"],
        "epoch": info["epoch"],
        "classes": list(CLASSES),
        "image_size": size,
        "channels": channels,
        "mean": means,
        "std": stds,
        "checkpoint_sha256": file_sha256(checkpoint),
        "model_sha256": file_sha256(onnx_path),
        "manifest_sha256": manifest.sha256,
        "onnx_bytes": onnx_path.stat().st_size,
        "pytorch_checkpoint_bytes": checkpoint.stat().st_size,
        "opsets": {op.domain or "ai.onnx": op.version for op in graph.opset_import},
    }
    write_json(output / "metadata.json", metadata)

    ort = OrtClassifier(output, threads)
    dataset = NeuClsDataset(root, manifest.for_split("test"), transform)
    loader = make_loader(
        dataset,
        batch_size=32,
        workers=0,
        seed=config.seed,
        shuffle=False,
        device=device,
    )
    parity = verify_export(model, ort, loader)
    image_bytes = image_path.read_bytes()
    cpu_inputs = sample.numpy()
    with torch.inference_mode():
        latency = {
            "cpu_threads": threads,
            "batch_size": 1,
            "input_file": image_path.name,
            "pytorch_forward": benchmark_ms(lambda: model(sample)),
            "ort_forward": benchmark_ms(lambda: ort.logits(cpu_inputs)),
            "ort_decode_preprocess_forward_and_softmax": benchmark_ms(
                lambda: ort.predict(image_bytes)
            ),
        }
    result = {
        "model": metadata,
        "parity": parity,
        "cpu_latency": latency,
        "ort_providers": ort.session.get_providers(),
        "environment": environment(device),
        "packages": {
            name: version(name)
            for name in ("onnx", "onnxscript", "onnxruntime", "fastapi", "uvicorn")
        },
        "demo": {
            "file": image_path.name,
            "true_label": image_row.label,
            **ort.predict(image_bytes),
        },
    }
    write_json(output / "verification.json", result)
    return result
