"""Run validation-based model selection before held-out classification evaluation."""

import logging
import re
from dataclasses import replace
from pathlib import Path
from statistics import fmean, stdev

import torch
import yaml

from industrialvision.benchmark import benchmark_ms
from industrialvision.checkpoint import load_checkpoint
from industrialvision.config import Config, load_config
from industrialvision.data import image_transform
from industrialvision.inference import evaluate_neu_checkpoint
from industrialvision.reporting import file_sha256, read_json, write_csv, write_json
from industrialvision.splits import load_manifest, read_neu_image
from industrialvision.train import train

LOGGER = logging.getLogger(__name__)


def read_plan(path: Path, device: str | None) -> tuple[int, list[tuple[str, Config]]]:
    try:
        plan = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        seeds = plan["seeds"]
        reference_seed = plan["reference_seed"]
        variants = plan["variants"]
        base = plan["base"]
        if (
            not seeds
            or len(set(seeds)) != len(seeds)
            or reference_seed not in seeds
            or not variants
        ):
            raise ValueError(
                "Provide distinct seeds including reference_seed and at least one variant"
            )
        specs = []
        for variant, override in variants.items():
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", variant):
                raise ValueError(f"Invalid variant name: {variant}")
            settings = {**base, **override}
            if device is not None:
                settings["device"] = device
            for seed in seeds:
                specs.append((variant, Config(**settings, seed=seed)))
        manifests = {config.manifest for _, config in specs}
        if len(manifests) != 1 or None in manifests:
            raise ValueError("All variants must use the same NEU-CLS manifest")
    except (KeyError, AttributeError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid classification plan {path}: {exc}") from exc
    return reference_seed, specs


def run_directory(root: Path, variant: str, seed: int) -> Path:
    return root / variant / f"seed-{seed}"


def select_models(plan_file: Path, root: Path, device: str | None) -> dict:
    reference_seed, specs = read_plan(plan_file, device)
    manifest_sha = file_sha256(Path(specs[0][1].manifest))
    runs = []
    for variant, config in specs:
        run = run_directory(root, variant, config.seed)
        if (run / "summary.json").is_file():
            if load_config(run / "config.yaml") != config:
                raise ValueError(f"Saved config does not match plan for {run}")
            summary = read_json(run / "summary.json")
        else:
            summary = train(config, run)
        if (
            summary["dataset"] != "neu-cls"
            or summary["manifest_sha256"] != manifest_sha
        ):
            raise ValueError(f"Run data does not match classification plan for {run}")
        val = summary["validation"]
        runs.append(
            {
                "variant": variant,
                "seed": config.seed,
                "device": summary["device"],
                "architecture": config.architecture,
                "augment": config.augment,
                "backbone_lr": config.backbone_lr,
                "best_epoch": summary["best_epoch"],
                "epochs": summary["epochs"],
                "stopped_early": summary["stopped_early"],
                "parameters": summary["total_parameters"],
                "trainable_parameters": summary["trainable_parameters"],
                "train_seconds": summary["training_seconds"],
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
                "checkpoint_sha256": file_sha256(run / "best.pt"),
            }
        )
    variants = dict.fromkeys(row["variant"] for row in runs)
    means = [
        {
            "variant": variant,
            "mean_val_macro_f1": fmean(
                row["val_macro_f1"] for row in runs if row["variant"] == variant
            ),
            "mean_val_loss": fmean(
                row["val_loss"] for row in runs if row["variant"] == variant
            ),
        }
        for variant in variants
    ]
    winner = min(
        means,
        key=lambda row: (
            -row["mean_val_macro_f1"],
            row["mean_val_loss"],
            row["variant"],
        ),
    )
    result = {
        "selection_rule": "maximum mean best validation macro-F1, then minimum mean validation loss, then name",
        "selected_variant": winner["variant"],
        "reference_seed": reference_seed,
        "dataset": "neu-cls",
        "manifest_sha256": manifest_sha,
        "plan_sha256": file_sha256(plan_file),
        "ranking": sorted(
            means,
            key=lambda row: (
                -row["mean_val_macro_f1"],
                row["mean_val_loss"],
                row["variant"],
            ),
        ),
        "runs": runs,
    }
    path = root / "selection.json"
    if path.exists() and read_json(path) != result:
        raise ValueError(
            f"Existing validation selection differs from current runs: {path}"
        )
    write_json(path, result)
    return {key: value for key, value in result.items() if key != "runs"}


def verified_suite_runs(root: Path) -> tuple[dict, list[tuple[dict, Config, Path]]]:
    selection = read_json(root / "selection.json")
    runs = []
    for record in selection["runs"]:
        run = run_directory(root, record["variant"], record["seed"])
        config = load_config(run / "config.yaml")
        if (
            config.manifest is None
            or file_sha256(Path(config.manifest)) != selection["manifest_sha256"]
        ):
            raise ValueError(f"Manifest changed after selection: {run}")
        if file_sha256(run / "best.pt") != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after selection: {run}")
        runs.append((record, config, run))
    return selection, runs


@torch.inference_mode()
def time_checkpoint(checkpoint: Path, config: Config) -> dict:
    torch.set_num_threads(config.cpu_threads)
    model, info = load_checkpoint(checkpoint, torch.device("cpu"))
    first = load_manifest(Path(config.manifest)).for_split("val")[0]
    image = read_neu_image(Path(config.data_root) / first.path)
    sample = image_transform(info["image_size"], architecture=info["architecture"])(
        image
    ).unsqueeze(0)
    return benchmark_ms(lambda: model(sample))


def test_selected_suite(root: Path) -> dict:
    selection, runs = verified_suite_runs(root)
    comparison = []
    per_class = []
    for record, config, run in runs:
        output = run / "test"
        config = replace(config, device="cpu")
        if (output / "metrics.json").is_file():
            test = read_json(output / "metrics.json")
            if (
                test["checkpoint_sha256"] != record["checkpoint_sha256"]
                or test["split"] != "test"
            ):
                raise ValueError(
                    f"Saved test evaluation does not match the selected checkpoint: {output}"
                )
        else:
            test = evaluate_neu_checkpoint(config, run / "best.pt", "test", output)
        if (output / "latency.json").is_file():
            latency = read_json(output / "latency.json")
        else:
            latency = {
                "cpu_threads": config.cpu_threads,
                **time_checkpoint(run / "best.pt", config),
            }
            write_json(output / "latency.json", latency)
        row = {
            **record,
            "test_loss": test["loss"],
            "test_accuracy": test["accuracy"],
            "test_macro_f1": test["macro_f1"],
            "cpu_median_ms": latency["median_ms"],
            "cpu_p95_ms": latency["p95_ms"],
        }
        comparison.append(row)
        for split, metrics in (
            ("val", read_json(run / "summary.json")["validation"]),
            ("test", test),
        ):
            for label, scores in metrics["per_class"].items():
                per_class.append(
                    {
                        "variant": record["variant"],
                        "seed": config.seed,
                        "split": split,
                        "class": label,
                        **scores,
                    }
                )
        LOGGER.info(
            "test %s seed=%d acc=%.4f f1=%.4f cpu=%.3f ms",
            record["variant"],
            config.seed,
            test["accuracy"],
            test["macro_f1"],
            latency["median_ms"],
        )

    aggregate = []
    for variant in dict.fromkeys(row["variant"] for row in comparison):
        group = [row for row in comparison if row["variant"] == variant]
        stats = {"variant": variant, "seeds": len(group)}
        for field in (
            "val_accuracy",
            "val_macro_f1",
            "test_accuracy",
            "test_macro_f1",
            "train_seconds",
            "cpu_median_ms",
        ):
            values = [row[field] for row in group]
            stats[f"mean_{field}"] = fmean(values)
            stats[f"sd_{field}"] = stdev(values) if len(values) > 1 else 0.0
        aggregate.append(stats)
    write_csv(root / "comparison.csv", comparison)
    write_csv(root / "aggregate.csv", aggregate)
    write_csv(root / "per_class.csv", per_class)
    return {
        "selected_variant": selection["selected_variant"],
        "reference_seed": selection["reference_seed"],
        "aggregate": aggregate,
    }
