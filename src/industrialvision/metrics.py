from math import isfinite

import numpy as np
import torch


def safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator != 0,
    )


class ClassificationMetrics:
    """Aggregate loss by sample and class metrics over an entire split."""

    def __init__(self, classes: tuple[str, ...]) -> None:
        self.classes = classes
        self.confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
        self.loss_sum = 0.0

    def update(
        self, logits: torch.Tensor, targets: torch.Tensor, batch_mean_loss: float
    ) -> None:
        if not isfinite(batch_mean_loss):
            raise RuntimeError("Non-finite cross-entropy loss")
        n = len(self.classes)
        predictions = logits.detach().argmax(dim=1).cpu().numpy()
        encoded = targets.cpu().numpy() * n + predictions
        self.confusion += np.bincount(encoded, minlength=n * n).reshape(n, n)
        self.loss_sum += batch_mean_loss * len(targets)

    def compute(self) -> dict:
        support = self.confusion.sum(axis=1)
        predicted = self.confusion.sum(axis=0)
        correct = np.diag(self.confusion)
        total = int(support.sum())
        if total == 0:
            raise ValueError("Cannot compute metrics for an empty split")
        precision = safe_ratio(correct, predicted)
        recall = safe_ratio(correct, support)
        f1 = safe_ratio(2 * correct, support + predicted)
        return {
            "samples": total,
            "loss": self.loss_sum / total,
            "accuracy": float(correct.sum() / total),
            "macro_f1": float(f1.mean()),
            "per_class": {
                label: {
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(support[i]),
                }
                for i, label in enumerate(self.classes)
            },
            "class_names": list(self.classes),
            "confusion_matrix": self.confusion.tolist(),
        }
