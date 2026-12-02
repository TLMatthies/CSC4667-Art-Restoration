"""Pixel-level segmentation metrics shared by the classical pipeline and the U-Net."""

import numpy as np


def pixel_counts(prediction, ground_truth):
    """Return [true positives, false positives, false negatives] for two boolean masks."""
    true_positives = np.count_nonzero(prediction & ground_truth)
    false_positives = np.count_nonzero(prediction & ~ground_truth)
    false_negatives = np.count_nonzero(~prediction & ground_truth)
    return np.array([true_positives, false_positives, false_negatives])


def scores(tp, fp, fn):
    """IoU, precision and recall from pixel counts pooled over a set of images."""
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"IoU": iou, "Precision": precision, "Recall": recall}
