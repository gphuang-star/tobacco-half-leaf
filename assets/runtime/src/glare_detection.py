"""Conservative image-quality flags, never a healthy/diseased tissue classifier.

White lesions, veins and specular reflection can share RGB values in a single
photograph. These heuristic masks therefore only direct a human's attention;
they MUST NOT automatically subtract from the lesion segmentation.
"""
from __future__ import annotations

import cv2
import numpy as np

GLARE_ALGORITHM_VERSION = "review-highlights-1.0"


def _masked_gaussian(values: np.ndarray, leaf: np.ndarray, sigma: float) -> np.ndarray:
    weights = leaf.astype(np.float32)
    smoothed_weights = cv2.GaussianBlur(weights, (0, 0), sigma)
    smoothed_values = cv2.GaussianBlur(values * weights, (0, 0), sigma)
    return smoothed_values / np.maximum(smoothed_weights, 1e-5)


def detect_glare_candidates(
    rgb: np.ndarray, leaf: np.ndarray, sensitivity: float = 50,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return suspected-highlight and near-white-clipping masks at input scale.

    The relative-lightness branch catches dull green reflections below a fixed
    absolute RGB threshold. Local desaturation is a second clue, not proof. A
    bright true lesion can satisfy the same conditions and remains measurable.
    """
    sensitivity = float(sensitivity)
    if not np.isfinite(sensitivity) or not 0 <= sensitivity <= 100:
        raise ValueError("疑似反光提示灵敏度须在 0 至 100 之间。")
    if rgb.shape[:2] != leaf.shape:
        raise ValueError("疑似反光检测的叶片掩膜尺寸与图像不一致。")
    if not leaf.any():
        empty = np.zeros(leaf.shape, bool)
        return empty, empty.copy(), {"algorithm_version": GLARE_ALGORITHM_VERSION}
    image = rgb.astype(np.float32)
    maximum = image.max(axis=2)
    minimum = image.min(axis=2)
    saturation = (maximum - minimum) / np.maximum(maximum, 1)
    brightness = image @ np.array([.2126, .7152, .0722], dtype=np.float32)
    ys, xs = np.nonzero(leaf)
    span = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    median_brightness = float(np.median(brightness[leaf]))
    reference_saturation = float(np.percentile(saturation[leaf], 60))
    s = sensitivity / 100
    # Scales follow the leaf rather than surrounding black background or labels.
    detail_sigma = max(.65, span * .005)
    surround_sigma = max(2.0, span * .07)
    smooth_brightness = _masked_gaussian(brightness, leaf, detail_sigma)
    surround_brightness = _masked_gaussian(brightness, leaf, surround_sigma)
    smooth_saturation = _masked_gaussian(saturation, leaf, detail_sigma)
    surround_saturation = _masked_gaussian(saturation, leaf, surround_sigma)
    relative_excess = (smooth_brightness - surround_brightness) / np.maximum(surround_brightness, 20)
    saturation_drop = surround_saturation - smooth_saturation
    relative_threshold = .16 - .10 * s
    saturation_drop_threshold = .075 - .05 * s
    global_saturation_drop = .16 - .08 * s
    relative = ((relative_excess > relative_threshold)
                & ((saturation_drop > saturation_drop_threshold)
                   | (smooth_saturation < reference_saturation - global_saturation_drop))
                & (smooth_brightness > median_brightness * (.99 - .08 * s)))
    absolute = ((brightness > (235 - 30 * s))
                & (saturation < (.18 + .18 * s)))
    # RGB near-white clipping is a quality clue only, not a proof of exposure
    # history; the image may already have been tone-mapped or JPEG compressed.
    clipped = leaf & (minimum >= 248)
    raw = (relative | absolute) & leaf
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    if count > 1:
        minimum_area = max(6, round(int(leaf.sum()) * (.00065 - .00045 * s)))
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimum_area
    candidates = keep[labels] | clipped
    metadata = {
        "algorithm_version": GLARE_ALGORITHM_VERSION,
        "sensitivity": sensitivity,
        "relative_brightness_threshold": relative_threshold,
        "local_saturation_drop_threshold": saturation_drop_threshold,
        "absolute_brightness_threshold": 235 - 30 * s,
        "near_white_channel_threshold": 248,
        "policy": "review_only_no_automatic_exclusion",
    }
    return candidates, clipped, metadata
