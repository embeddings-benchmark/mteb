from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def hamming_score(
    y_true: NDArray[np.integer], y_pred: NDArray[np.integer | np.floating]
) -> float:
    """Compute the Hamming score (a.k.a. label-based accuracy) for multilabel classification.

    The Hamming score is the fraction of labels that are correctly predicted for each sample,
    averaged over all samples. For samples where both y_true and y_pred have no labels,
    the score is 1.0 (perfect agreement).

    Args:
        y_true: Binary matrix of true labels with shape (n_samples, n_labels)
        y_pred: Binary matrix of predicted labels with shape (n_samples, n_labels)

    Returns:
        float: Hamming score between 0.0 and 1.0

    Raises:
        ValueError: If inputs are invalid or have incompatible shapes
        TypeError: If inputs cannot be converted to numpy arrays
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Check shapes
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} != y_pred {y_pred.shape}"
        )

    # Check if arrays are empty
    if y_true.size == 0:
        raise ValueError("Input arrays cannot be empty")

    # Ensure 2D arrays
    if y_true.ndim != 2:
        raise ValueError(f"Arrays must be 2D, got {y_true.ndim}D")

    for labels in (y_true, y_pred):
        if labels.dtype != np.bool_ and not np.all((labels == 0) | (labels == 1)):
            raise ValueError("Arrays must contain only binary values (0 and 1)")

    # Logical operations accept binary values directly, including float predictions.
    intersection = np.count_nonzero(np.logical_and(y_true, y_pred), axis=1)
    union = np.count_nonzero(np.logical_or(y_true, y_pred), axis=1)

    # Handle division by zero: when union is 0, both are all zeros, so score is 1.0
    scores = np.divide(
        intersection, union, out=np.ones_like(union, dtype=float), where=union != 0
    )

    return float(scores.mean())
