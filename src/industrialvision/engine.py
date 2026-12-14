from math import isfinite

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from industrialvision.metrics import ClassificationMetrics


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    classes: tuple[str, ...],
    *,
    check_first_step: bool = False,
) -> tuple[dict, dict | None]:
    model.train()
    metrics = ClassificationMetrics(classes)
    first_step = None
    for batch_index, (images, targets) in enumerate(loader):
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss_value = loss.item()
        if not isfinite(loss_value):
            raise RuntimeError(f"Non-finite training loss on batch {batch_index}")
        loss.backward()

        capture = check_first_step and batch_index == 0
        if capture:
            name, weight = next(
                (name, p) for name, p in model.named_parameters() if p.requires_grad
            )
            before = weight.detach().clone()
            gradient_l2 = (
                weight.grad.detach().norm().item() if weight.grad is not None else 0.0
            )

        optimizer.step()

        if capture:
            update_l2 = (weight.detach() - before).norm().item()
            if not all(
                isfinite(value) and value > 0 for value in (gradient_l2, update_l2)
            ):
                raise RuntimeError(
                    f"First optimizer step did not update {name} with a finite gradient"
                )
            first_step = {
                "parameter": name,
                "gradient_l2": gradient_l2,
                "update_l2": update_l2,
            }
        metrics.update(logits, targets, loss_value)
    return metrics.compute(), first_step


@torch.inference_mode()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    classes: tuple[str, ...],
) -> dict:
    model.eval()
    metrics = ClassificationMetrics(classes)
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        metrics.update(logits, targets, criterion(logits, targets).item())
    return metrics.compute()
