import argparse
import json
import logging
from pathlib import Path

from industrialvision.config import DEVICES, load_config
from industrialvision.deployment import OrtClassifier, export_selected
from industrialvision.det_dataset import prepare_detection
from industrialvision.detection import evaluate_detector, smoke_detector, train_detector
from industrialvision.inference import evaluate_neu_checkpoint, predict_image
from industrialvision.robustness import evaluate_robustness
from industrialvision.runtime import environment, resolve_device
from industrialvision.splits import prepare_neu_cls
from industrialvision.suite import select_models, test_selected_suite
from industrialvision.train import train


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="industrialvision", description="IndustrialVision-DL experiment tools"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    decide_device = commands.add_parser("devices", help="check CUDA, MPS and CPU")
    decide_device.add_argument("--device", choices=DEVICES, default="auto")

    prepare = commands.add_parser(
        "prepare", help="audit official NEU-CLS and save a stratified split"
    )
    prepare.add_argument(
        "--root",
        type=Path,
        required=True,
        help="folder containing Cr_1.bmp, Pa_1.bmp, etc.",
    )
    prepare.add_argument(
        "--output", type=Path, required=True, help="output CSV manifest"
    )
    prepare.add_argument("--seed", type=int, default=42)

    for name, config_path, help_text in (
        (
            "smoke",
            "configs/smoke.yaml",
            "verify the CPU training loop on synthetic patterns",
        ),
        (
            "train",
            "configs/neu_cls_cpu.yaml",
            "train a classifier on NEU-CLS",
        ),
    ):
        training = commands.add_parser(name, help=help_text)
        training.add_argument("--config", type=Path, default=Path(config_path))
        training.add_argument(
            "--output", type=Path, required=True, help="new directory for run artifacts"
        )

    evaluation = commands.add_parser("evaluate", help="evaluate an NEU-CLS checkpoint")
    evaluation.add_argument(
        "--config", type=Path, default=Path("configs/neu_cls_cpu.yaml")
    )
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--split", choices=("val", "test"), default="val")
    evaluation.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new directory for evaluation artifacts",
    )

    prediction = commands.add_parser(
        "predict", help="predict one image and print class probabilities"
    )
    prediction.add_argument("--checkpoint", type=Path, required=True)
    prediction.add_argument("--image", type=Path, required=True)
    prediction.add_argument("--device", choices=DEVICES, default="cpu")
    prediction.add_argument("--cpu-threads", type=int, default=4)

    suite = commands.add_parser(
        "classification", help="run the frozen classification comparison protocol"
    )
    suite.add_argument("--stage", choices=("select", "test"), required=True)
    suite.add_argument(
        "--plan", type=Path, default=Path("configs/classification_suite.yaml")
    )
    suite.add_argument("--output", type=Path, required=True)
    suite.add_argument(
        "--device", choices=DEVICES, help="override the plan device during training"
    )

    det_prepare = commands.add_parser(
        "prepare-detection", help="audit and convert NEU-DET VOC XML to YOLO labels"
    )
    det_prepare.add_argument("--root", type=Path, default=Path("data/raw/NEU-DET"))
    det_prepare.add_argument("--cls-root", type=Path, default=Path("data/raw/NEU-CLS"))
    det_prepare.add_argument(
        "--cls-manifest",
        type=Path,
        default=Path("experiments/splits/neu_cls_seed42.csv"),
    )
    det_prepare.add_argument("--output", type=Path, default=Path("data/neu-det-yolo"))

    detect = commands.add_parser(
        "detect", help="run YOLO11n smoke, training or split evaluation"
    )
    detect.add_argument(
        "--stage", choices=("smoke", "train", "evaluate"), required=True
    )
    detect.add_argument("--data", type=Path, default=Path("data/neu-det-yolo"))
    detect.add_argument("--config", type=Path, default=Path("configs/yolo11n.yaml"))
    detect.add_argument("--output", type=Path, required=True)
    detect.add_argument("--device", choices=DEVICES, default="auto")
    detect.add_argument("--checkpoint", type=Path)
    detect.add_argument("--split", choices=("val", "test"), default="val")
    detect.add_argument("--save-cases", action="store_true")

    robust = commands.add_parser(
        "robustness",
        help="evaluate fixed image corruptions over selected classification runs",
    )
    robust.add_argument("--suite", type=Path, required=True)
    robust.add_argument("--output", type=Path, required=True)
    robust.add_argument("--device", choices=DEVICES, default="cpu")
    robust.add_argument(
        "--seed", type=int, default=1729, help="Gaussian noise RNG seed"
    )

    export = commands.add_parser(
        "export-onnx", help="export and verify the selected classifier on CPU"
    )
    export.add_argument("--suite", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--cpu-threads", type=int, default=4)

    onnx = commands.add_parser(
        "predict-onnx", help="predict a single image using ONNX Runtime"
    )
    onnx.add_argument("--bundle", type=Path, required=True)
    onnx.add_argument("--image", type=Path, required=True)
    onnx.add_argument("--cpu-threads", type=int, default=4)

    api = commands.add_parser("serve", help="run the local FastAPI prediction demo")
    api.add_argument("--bundle", type=Path, required=True)
    api.add_argument("--cpu-threads", type=int, default=4)
    api.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        match args.command:
            case "devices":
                result = environment(resolve_device(args.device))
            case "prepare":
                if args.output.suffix.lower() != ".csv":
                    raise ValueError("The split output path must end in .csv")
                result = prepare_neu_cls(args.root, args.output, args.seed)
            case "smoke" | "train":
                train(
                    load_config(args.config),
                    args.output,
                    synthetic=args.command == "smoke",
                )
                return 0
            case "evaluate":
                result = evaluate_neu_checkpoint(
                    load_config(args.config), args.checkpoint, args.split, args.output
                )
            case "predict":
                result = predict_image(
                    args.checkpoint,
                    args.image,
                    device_name=args.device,
                    cpu_threads=args.cpu_threads,
                )
            case "classification":
                if args.stage == "select":
                    result = select_models(args.plan, args.output, args.device)
                else:
                    result = test_selected_suite(args.output)
            case "prepare-detection":
                result = prepare_detection(
                    args.root, args.cls_root, args.cls_manifest, args.output
                )
            case "detect":
                if args.stage == "smoke":
                    result = smoke_detector(args.data, args.config, args.output)
                elif args.stage == "train":
                    result = train_detector(
                        args.data, args.config, args.output, args.device
                    )
                else:
                    if args.checkpoint is None:
                        raise ValueError("Detection evaluation requires --checkpoint")
                    result = evaluate_detector(
                        args.data,
                        args.config,
                        args.checkpoint,
                        args.output,
                        args.split,
                        args.device,
                        save_cases=args.save_cases,
                    )
            case "robustness":
                result = evaluate_robustness(
                    args.suite, args.output, args.device, args.seed
                )
            case "export-onnx":
                result = export_selected(args.suite, args.output, args.cpu_threads)
            case "predict-onnx":
                result = OrtClassifier(args.bundle, args.cpu_threads).predict(
                    args.image.read_bytes()
                )
            case "serve":
                from industrialvision.api import serve

                serve(args.bundle, args.cpu_threads, args.port)
                return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
