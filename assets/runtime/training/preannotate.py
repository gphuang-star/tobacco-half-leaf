"""Untrained, review-required proposals for grey-green/yellowing tobacco leaves.

This module produces positive *candidates*, never training labels. In particular
the complement of a lesion proposal is not labelled healthy. Suspected glare is
an independent mask and is never subtracted from the disease candidate.
"""
from __future__ import annotations

import time
import cv2
import numpy as np

ALGORITHM_VERSION = "grayleaf-local-lab-0.2"
MAX_ANALYSIS_SIDE = 1050


def _largest_filled(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros(mask.shape, bool)
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (labels == index).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(region, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    return region.astype(bool)


def _leaf_mask(rgb, lab):
    lightness = lab[..., 0]
    if float(lightness.std()) < 1.0:
        return np.zeros(lightness.shape, bool)
    threshold, _ = cv2.threshold(lightness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # The dominant leaf is brighter than the black/charcoal background in this
    # photo batch. Fill internal white and brown spots rather than thresholding
    # them out of the leaf silhouette.
    seed = lightness > max(25, float(threshold))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    seed = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    leaf = _largest_filled(seed)
    if leaf.sum() < rgb.shape[0] * rgb.shape[1] * .015:
        return leaf
    # Include darker edge tissue adjacent to the main silhouette, but avoid
    # expanding into the surrounding grey textured background without limit.
    expanded = cv2.dilate(leaf.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    chroma = lab[..., 2] > 134
    low = (lightness > max(22, float(threshold) * .76)) & expanded & chroma
    leaf = _largest_filled(leaf | low)
    return leaf


def _mean(values, leaf, sigma):
    weights = leaf.astype(np.float32)
    numerator = cv2.GaussianBlur(values * weights, (0, 0), max(float(sigma), .7))
    denominator = cv2.GaussianBlur(weights, (0, 0), max(float(sigma), .7))
    return numerator / np.maximum(denominator, 1e-4)


def _keep_seeded(support, seeds, minimum_area):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    if count > 1:
        touching = np.bincount(labels[seeds].ravel(), minlength=count) > 0
        keep[1:] = touching[1:] & (stats[1:, cv2.CC_STAT_AREA] >= minimum_area)
    return keep[labels]


def _glare_candidates(lab, leaf, lightness_background, sensitivity):
    lightness, a, b = (lab[..., i].astype(np.float32) for i in range(3))
    chroma = np.sqrt((a - 128) ** 2 + (b - 128) ** 2)
    cutoff = float(np.percentile(chroma[leaf], 45))
    s = (sensitivity - 50) / 50
    relative = ((lightness - lightness_background) > 22 - 5 * s) & (chroma < cutoff - 3 + 2 * s)
    absolute = (lightness > 231 - 6 * s) & (chroma < 14 + 3 * s)
    raw = (relative | absolute) & leaf
    raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
    return _keep_seeded(raw, raw, max(28, round(leaf.sum() * .00016)))


def _normal_patches(lab, leaf, lesions, glare, span):
    """Sparse suggestions only; unmarked leaf pixels remain unlabelled."""
    a = lab[..., 1].astype(np.float32)
    lightness = lab[..., 0].astype(np.float32)
    radius = max(3, round(span * .010))
    margin = max(5, round(span * .020))
    blocked = lesions | glare | ~leaf
    distance = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, 5)
    mean_a = cv2.GaussianBlur(a, (0, 0), 2)
    variance_a = np.maximum(cv2.GaussianBlur(a * a, (0, 0), 2) - mean_a * mean_a, 0)
    valid = (leaf & (distance > radius + margin)
             & (a <= np.percentile(a[leaf], 40)) & (variance_a < 5)
             & (lightness >= np.percentile(lightness[leaf], 12))
             & (lightness <= np.percentile(lightness[leaf], 85)))
    output = np.zeros(leaf.shape, np.uint8)
    centres = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
    limit = int(leaf.sum() * .018)
    for _ in range(10):
        _, maximum, _, location = cv2.minMaxLoc(centres)
        if maximum < radius or int(output.sum()) + math_pi_area(radius) > limit:
            break
        cv2.circle(output, location, radius, 1, -1)
        cv2.circle(centres, location, radius * 5, 0, -1)
    return output.astype(bool) & valid


def math_pi_area(radius):
    return int(np.pi * radius * radius)


def propose(rgb: np.ndarray, sensitivity=50) -> dict:
    """Return same-sized boolean lesion/glare/leaf/normal suggestion masks.

    sensitivity ranges from 0 to 100. No source arrays or files are modified.
    An empty normal_mask is valid when no conservative sample patch is found.
    """
    started = time.perf_counter()
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("预标注输入必须是uint8 RGB图像。")
    if min(rgb.shape[:2]) < 10:
        raise ValueError("预标注图片尺寸过小。")
    sensitivity = float(sensitivity)
    if not np.isfinite(sensitivity) or not 0 <= sensitivity <= 100:
        raise ValueError("候选灵敏度须在0至100之间。")
    h, w = rgb.shape[:2]
    scale = min(1.0, MAX_ANALYSIS_SIDE / max(h, w))
    shape = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    blurred = cv2.GaussianBlur(small, (3, 3), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB)
    leaf = _leaf_mask(blurred, lab)
    metadata = {
        'trained': False, 'requires_human_review': True,
        'candidate_policy': 'positive_proposals_only_not_training_labels',
        'normal_policy': 'sparse_suggested_patches_not_ground_truth',
        'glare_policy': 'independent_hint_never_subtracted_from_lesions',
        'sensitivity': sensitivity, 'analysis_scale': scale,
    }
    lesions = np.zeros(leaf.shape, bool)
    glare, normal = lesions.copy(), lesions.copy()
    if leaf.any():
        ys, xs = np.nonzero(leaf)
        span = max(int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1)
        lightness, a, b = (lab[..., i].astype(np.float32) for i in range(3))
        local_a = _mean(a, leaf, span * .030)
        broad_a = _mean(a, leaf, span * .085)
        broad_l = _mean(lightness, leaf, span * .065)
        healthy_a = float(np.percentile(a[leaf], 35))
        a_global = a - healthy_a
        a_contrast = np.maximum(a - local_a, a - broad_a)
        l_contrast = lightness - broad_l
        # Hairs and background colour mixing create an artificial, connected
        # red fringe. Leave its innermost three analysis pixels unproposed,
        # rather than letting that fringe join otherwise separate edge lesions.
        interior = leaf & (cv2.distanceTransform(leaf.astype(np.uint8), cv2.DIST_L2, 5) > 3)
        s = (sensitivity - 50) / 50
        seeds = interior & (
            ((a_global > 5 - 1.5 * s) & (a_contrast > 2.1 - .7 * s) & (l_contrast > 6 - 2 * s))
            | ((a_global > 10 - 2 * s) & (a_contrast > 2.6 - .5 * s)))
        support = interior & (
            ((a_global > 3.1 - 1.1 * s) & (a_contrast > .65 - .3 * s) & (l_contrast > 1.5 - 1.2 * s))
            | ((a_global > 6.7 - 1.6 * s) & (a_contrast > .7 - .2 * s)
               & ((l_contrast > 2 - 1 * s) | (a_contrast > 2.8 - .6 * s))))
        support = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(bool)
        support &= interior
        lesions = _keep_seeded(support, seeds, max(9, round(leaf.sum() * .000035))) & interior
        # Narrow isolated vein-like fragments are suppressed without making
        # compactness/circularity a requirement for genuine fused lesions.
        opened = cv2.morphologyEx(lesions.astype(np.uint8), cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(bool)
        lesions = _keep_seeded(lesions, opened, max(9, round(leaf.sum() * .000035)))
        glare = _glare_candidates(lab, leaf, broad_l, sensitivity) & interior
        normal = _normal_patches(lab, leaf, lesions | support, glare, span)
        metadata.update({'healthy_a_reference': healthy_a, 'leaf_span_internal_px': span,
                         'lesion_fraction_suggestion': float(lesions.sum() / leaf.sum()),
                         'glare_fraction_suggestion': float(glare.sum() / leaf.sum()),
                         'normal_patch_fraction_suggestion': float(normal.sum() / leaf.sum()),
                         'edge_unknown_band_analysis_px': 3,
                         'ambiguous_high_coverage': bool(lesions.sum() > leaf.sum() * .80)})
    def restore(mask):
        return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) if scale < 1 else mask.astype(bool)
    result = {'lesion_mask': restore(lesions), 'glare_mask': restore(glare),
              'leaf_mask': restore(leaf), 'normal_mask': restore(normal),
              'algorithm_version': ALGORITHM_VERSION, 'metadata': metadata}
    metadata['elapsed_seconds'] = time.perf_counter() - started
    metadata['warnings'] = ['未训练候选，需核对；浅色叶脉、反光、损伤和泛黄可混入，未知区域不是健康真值。']
    return result
