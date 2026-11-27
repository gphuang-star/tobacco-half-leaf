"""Auditable, classical colour segmentation for a paired half-leaf assay.

The masks are candidates requiring human review. No learned model or accuracy
claim is implied. Coordinates and exported areas always use original pixels.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import math

import cv2
import numpy as np
from PIL import Image, ImageOps
from glare_detection import detect_glare_candidates
from midrib_editor import sample_curve

ALGORITHM_VERSION = "half-leaf-colour-1.1"
LESION_ALGORITHM_VERSION = "half-leaf-colour-1.0"


@dataclass
class AnalysisSettings:
    sensitivity: float = 0.0
    min_spot_area: int = 12
    vein_exclusion_px: int = 4
    edge_exclusion_px: int = 3
    max_image_size: int = 1800
    glare_sensitivity: float = 50.0


@dataclass
class AnalysisResult:
    rgb: np.ndarray
    leaf_mask: np.ndarray
    lesion_mask: np.ndarray
    ck_mask: np.ndarray
    treatment_mask: np.ndarray
    midrib: list[list[float]]
    metrics: dict
    warnings: list[str]
    # Defaults retain compatibility with older explicitly constructed results.
    # analyze() always returns boolean arrays, including all-false empty masks.
    glare_mask: np.ndarray | None = None
    excluded_mask: np.ndarray | None = None
    raw_lesion_mask: np.ndarray | None = None
    midrib_control_points: list[list[float]] | None = None
    midrib_mode: str = "polyline"
    false_positive_mask: np.ndarray | None = None


def load_rgb(path: str | Path) -> np.ndarray:
    """Decode Unicode paths and apply the camera's EXIF orientation first."""
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        raise ValueError("未找到叶片。请使用纯色暗背景照片，或手工涂出叶片区域。")
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == keep


def _leaf_candidate(rgb: np.ndarray) -> np.ndarray:
    # Black-background suppression; the green seed is deliberately permissive.
    smoothed = cv2.GaussianBlur(rgb, (5, 5), 0)
    r, g, b = [smoothed[..., i].astype(np.float32) for i in range(3)]
    green = (g > 24) & (g > r * 0.93) & (g > b * 1.13) & (g - b > 8)
    largest = _largest_component(green)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(largest.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("叶片候选为空，请手工绘制叶片区域。")
    output = np.zeros(green.shape, np.uint8)
    cv2.drawContours(output, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    return output.astype(bool)


def _estimate_midrib(leaf: np.ndarray) -> list[list[float]]:
    """Use the basal notch when present; otherwise suggest a PCA divider."""
    contours, _ = cv2.findContours(leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    points = contour[:, 0, :].astype(np.float64)
    centre = points.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points.T))
    axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    normal = np.array([-axis[1], axis[0]])
    u = (points - centre) @ axis
    v = (points - centre) @ normal
    lo, hi = float(u.min()), float(u.max())
    length = hi - lo
    width = max(float(np.ptp(v)), 1.0)
    candidates = []
    hull = cv2.convexHull(contour, returnPoints=False)
    defects = cv2.convexityDefects(contour, hull) if hull is not None and len(hull) > 3 else None
    if defects is not None:
        for row in defects[:, 0]:
            far = points[int(row[2])]
            depth = float(row[3]) / 256.0
            fu = float((far - centre) @ axis)
            fv = float((far - centre) @ normal)
            relative_end = abs(fu - (lo + hi) / 2.0) / max(length, 1)
            if relative_end > 0.24 and abs(fv) < width * 0.28 and depth > length * 0.018:
                score = depth * (1.0 - min(abs(fv) / width, 0.9))
                candidates.append((score, far, fu))
    if candidates:
        _, base, base_u = max(candidates, key=lambda item: item[0])
        tip_at_high = base_u < (lo + hi) / 2
    else:
        # The broader cap is more likely to be the basal lobes. Always reviewed.
        low_v = v[u < lo + length * 0.18]
        high_v = v[u > hi - length * 0.18]
        low_width = float(np.ptp(low_v)) if len(low_v) else 0
        high_width = float(np.ptp(high_v)) if len(high_v) else 0
        tip_at_high = low_width >= high_width
        base_end = lo if tip_at_high else hi
        base_points = points[np.abs(u - base_end) < max(length * .025, 1)]
        base = np.median(base_points, axis=0)
    tip_u = hi if tip_at_high else lo
    tip_points = points[np.abs(u - tip_u) < max(length * .008, 1)]
    tip = np.mean(tip_points, axis=0)
    if candidates:
        # A hull defect usually lands on ONE side of the basal notch, not the
        # centre of the midrib. Seek the narrow petiole protrusion beside it.
        base_axis = (base - tip) / max(float(np.linalg.norm(base - tip)), 1)
        radius = max(3, round(length * .018))
        incoming = points - np.roll(points, radius, axis=0)
        outgoing = np.roll(points, -radius, axis=0) - points
        norms = np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1)
        turning = 1 - (incoming * outgoing).sum(axis=1) / np.maximum(norms, 1)
        crosses = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
        clockwise = cv2.contourArea(contour, oriented=True) < 0
        convex = crosses < 0 if clockwise else crosses > 0
        nearby = ((np.linalg.norm(points - base, axis=1) < width * .20)
                  & (((points - base) @ base_axis) > length * .03) & convex)
        indexes = np.flatnonzero(nearby)
        if len(indexes):
            best = indexes[int(np.argmax(turning[indexes]))]
            if turning[best] > .35:
                base = points[best]
    return [base.astype(float).tolist(), tip.astype(float).tolist()]


def _lesion_candidate(rgb: np.ndarray, leaf: np.ndarray, sensitivity: float, min_area: int) -> tuple[np.ndarray, float]:
    """Separate desaturated pale/tan tissue using relative channel chromaticity."""
    smooth = cv2.GaussianBlur(rgb, (3, 3), 0)
    r, g, b = [smooth[..., i].astype(np.float32) for i in range(3)]
    denominator = np.maximum(g, 12.0)
    rg, bg = r / denominator, b / denominator
    score = 0.6 * rg + 0.4 * bg
    # A robust leaf-specific green baseline makes illumination changes gentler.
    baseline = float(np.percentile(score[leaf], 40)) if leaf.any() else .52
    threshold = float(np.clip(baseline + .14, .625, .705) - float(sensitivity) * .003)
    raw = leaf & (score > threshold) & (rg > .79) & (bg > .25) & (g > 17)
    # Opening removes isolated sensor noise and many narrow, pale vein fragments.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    if n > 1:
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(int(min_area), 1)
    return keep[labels], threshold


def _validate_mask(mask: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.shape != shape:
        raise ValueError(f"{name}尺寸 {arr.shape} 与原图尺寸 {shape} 不一致。")
    return arr.astype(bool)


def _split_halves(shape: tuple[int, int], points: list[list[float]], origin=(0, 0)) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-segment signed distance, with end segments extrapolated to infinity."""
    h, w = shape
    right = np.empty((h, w), dtype=bool)
    distance = np.empty((h, w), dtype=np.float32)
    arr = np.asarray(points, dtype=float)
    # Bound temporary allocations even for full-resolution camera photographs.
    rows = max(1, min(h, 750_000 // w))
    x = np.arange(w, dtype=np.float32)[None, :] + origin[0]
    for start in range(0, h, rows):
        stop = min(h, start + rows)
        y = np.arange(start, stop, dtype=np.float32)[:, None] + origin[1]
        closest_distance = np.full((stop - start, w), np.inf, dtype=np.float32)
        signed = np.zeros((stop - start, w), dtype=np.float32)
        for i in range(len(arr) - 1):
            ax, ay = arr[i]
            vx, vy = arr[i + 1] - arr[i]
            length2 = float(vx * vx + vy * vy)
            if length2 < .01:
                continue
            dx, dy = x - ax, y - ay
            t = (dx * vx + dy * vy) / length2
            if i != 0:
                t = np.maximum(t, 0)
            if i != len(arr) - 2:
                t = np.minimum(t, 1)
            distance2 = (dx - t * vx) ** 2 + (dy - t * vy) ** 2
            update = distance2 < closest_distance
            closest_distance[update] = distance2[update]
            cross = (vx * dy - vy * dx) / math.sqrt(length2)
            signed[update] = cross[update]
        right[start:stop] = signed < 0
        distance[start:stop] = np.abs(signed)
    return right, distance


def _component_count(mask: np.ndarray) -> int:
    return int(cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1)


def analyze(
    rgb: np.ndarray,
    settings: AnalysisSettings,
    midrib: list[list[float]] | None = None,
    ck_side: str = "right",
    leaf_override: np.ndarray | None = None,
    lesion_override: np.ndarray | None = None,
    exclusion_override: np.ndarray | None = None,
    midrib_mode: str = "polyline",
    false_positive_override: np.ndarray | None = None,
) -> AnalysisResult:
    """Return reviewable candidates and pixel-area assay calculations.

    leaf_mask is the whole leaf. ck_mask and treatment_mask are the effective
    measurement regions after edge/midrib and explicit manual exclusions.
    Suspected glare flags alone NEVER change these regions or lesion counts.
    false_positive_override records user-confirmed healthy tissue. It removes
    disease candidates only, retaining the corresponding effective leaf area.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("输入必须是 uint8 RGB 三通道图像。")
    h, w = rgb.shape[:2]
    if h < 10 or w < 10:
        raise ValueError("图像尺寸太小。")
    if ck_side not in {"right", "left"}:
        raise ValueError("ck_side 只能是 right 或 left。")
    if not -30 <= settings.sensitivity <= 30:
        raise ValueError("病斑灵敏度须在 -30 至 30 之间。")
    if not np.isfinite(settings.glare_sensitivity) or not 0 <= settings.glare_sensitivity <= 100:
        raise ValueError("疑似反光提示灵敏度须在 0 至 100 之间。")
    if min(settings.min_spot_area, settings.vein_exclusion_px, settings.edge_exclusion_px) < 0:
        raise ValueError("面积与排除带宽度不能为负数。")
    scale = min(1.0, max(int(settings.max_image_size), 200) / max(h, w))
    small_shape = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(rgb, small_shape, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    if leaf_override is None:
        small_leaf = _leaf_candidate(small)
        leaf = cv2.resize(small_leaf.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) if scale < 1 else small_leaf
    else:
        leaf = _validate_mask(leaf_override, (h, w), "叶片掩膜")
        small_leaf = cv2.resize(leaf.astype(np.uint8), small_shape, interpolation=cv2.INTER_NEAREST).astype(bool) if scale < 1 else leaf
    if not leaf.any():
        raise ValueError("叶片区域为空，请先绘制叶片区域或重新识别。")
    warnings = ["自动病斑为颜色分割候选，浅色叶脉、反光、损伤和药害可能混入；须逐张核对后确认。"]
    auto_midrib = midrib is None
    if auto_midrib:
        suggested = _estimate_midrib(small_leaf)
        midrib = [[p[0] / scale, p[1] / scale] for p in suggested]
        warnings.insert(0, "叶基、叶尖和主叶脉为自动建议；请按叶基→叶尖核对方向及 CK/处理归属。")
    else:
        arr = np.asarray(midrib, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 2 or not np.isfinite(arr).all():
            raise ValueError("主叶脉须至少含两个有限坐标点，顺序为叶基→叶尖。")
        if np.any(np.linalg.norm(np.diff(arr, axis=0), axis=1) < .1):
            raise ValueError("相邻主叶脉点不能重合。")
        midrib = arr.tolist()
    control_points = [list(p) for p in midrib]
    midrib = sample_curve(control_points, mode=midrib_mode)
    threshold = None
    if lesion_override is None:
        candidate, threshold = _lesion_candidate(small, small_leaf, settings.sensitivity, round(settings.min_spot_area * scale * scale))
        lesions = cv2.resize(candidate.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) if scale < 1 else candidate
    else:
        lesions = _validate_mask(lesion_override, (h, w), "病斑掩膜")
    # Only leaf pixels affect measurement. Keep original-coordinate arithmetic
    # while avoiding work over large black margins for a curved divider.
    ly, lx = np.nonzero(leaf)
    x0, x1, y0, y1 = int(lx.min()), int(lx.max()) + 1, int(ly.min()), int(ly.max()) + 1
    small_right, small_distance = _split_halves((y1 - y0, x1 - x0), midrib, origin=(x0, y0))
    right = np.zeros((h, w), dtype=bool)
    distance = np.zeros((h, w), dtype=np.float32)
    right[y0:y1, x0:x1], distance[y0:y1, x0:x1] = small_right, small_distance
    effective = leaf.copy()
    if settings.edge_exclusion_px:
        interior_distance = cv2.distanceTransform(leaf.astype(np.uint8), cv2.DIST_L2, 5)
        effective &= interior_distance > settings.edge_exclusion_px
    if settings.vein_exclusion_px:
        # The parameter is the width on EACH side of the divider.
        effective &= distance > settings.vein_exclusion_px
    else:
        # Zero-width divider pixels are excluded to prevent ambiguous ownership.
        effective &= distance > 0
    # Reference regions are saved BEFORE manual exclusions. The highlight
    # coverage therefore stays visible when a user excludes the same region.
    baseline_ck = effective & (right if ck_side == "right" else ~right)
    baseline_treatment = effective & (~right if ck_side == "right" else right)
    baseline_ck_area = int(baseline_ck.sum())
    baseline_tx_area = int(baseline_treatment.sum())
    small_glare, small_clipped, glare_metadata = detect_glare_candidates(small, small_leaf, settings.glare_sensitivity)
    if scale < 1:
        glare = cv2.resize(small_glare.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        clipped = cv2.resize(small_clipped.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    else:
        glare, clipped = small_glare, small_clipped
    glare &= effective
    clipped &= effective
    ck_glare_px = int((glare & baseline_ck).sum())
    treatment_glare_px = int((glare & baseline_treatment).sum())
    if exclusion_override is None:
        excluded = np.zeros((h, w), dtype=bool)
    else:
        excluded = effective & _validate_mask(exclusion_override, (h, w), "人工排除掩膜")
    ck_excluded_px = int((excluded & baseline_ck).sum())
    treatment_excluded_px = int((excluded & baseline_treatment).sum())
    if false_positive_override is None:
        false_positive = np.zeros((h, w), dtype=bool)
    else:
        false_positive = effective & _validate_mask(false_positive_override, (h, w), "人工确认健康掩膜")
    # Keep the pre-exclusion candidate independently so undoing an unreadable
    # region restores its original disease candidate rather than painting it
    # healthy. This array already obeys the edge and midrib exclusions.
    raw_lesions = lesions & effective
    # A user may confirm healthy tissue beyond a current candidate, and may
    # temporarily mark that same area unreadable. Keep that intent in the mask,
    # but count only candidates actually removed outside unreadable exclusions.
    corrected_lesions = raw_lesions & false_positive & ~excluded
    ck_corrected_px = int((corrected_lesions & baseline_ck).sum())
    treatment_corrected_px = int((corrected_lesions & baseline_treatment).sum())
    effective &= ~excluded
    ck = baseline_ck & ~excluded
    treatment = baseline_treatment & ~excluded
    lesions = raw_lesions & ~false_positive & ~excluded
    ck_area, tx_area = int(ck.sum()), int(treatment.sum())
    ck_spots, tx_spots = int((lesions & ck).sum()), int((lesions & treatment).sum())
    ck_fraction = ck_spots / ck_area if ck_area else None
    tx_fraction = tx_spots / tx_area if tx_area else None
    efficacy = 100.0 * (ck_spots - tx_spots) / ck_spots if ck_spots else None
    normalized = 100.0 * (ck_fraction - tx_fraction) / ck_fraction if ck_fraction and tx_fraction is not None else None
    if not ck_area or not tx_area:
        warnings.append("一侧有效叶片面积为零，请修正主叶脉分界和叶片区域。")
    elif max(ck_area, tx_area) / min(ck_area, tx_area) > 1.5:
        warnings.append("两侧有效叶面积相差较大；主结果仍按病斑绝对面积公式计算，请检查分界并参考病斑面积占比。")
    if not ck_spots:
        warnings.append("CK 病斑面积为零，无法计算枯斑抑制率；请核对识别、CK 归属及试验有效性。")
    if efficacy is not None and efficacy < 0:
        warnings.append("枯斑抑制率为负值，表示处理侧病斑面积大于 CK；结果按原公式保留，未截断为零。")
    if leaf.mean() < .01 or leaf.mean() > .95:
        warnings.append("叶片区域占整幅图比例异常，请核对叶片轮廓。")
    glare_px = ck_glare_px + treatment_glare_px
    excluded_px = ck_excluded_px + treatment_excluded_px
    corrected_px = ck_corrected_px + treatment_corrected_px
    clipped_px = int(clipped.sum())
    quality_warnings = []
    if glare_px:
        quality_warnings.append("存在疑似反光区域，仅作复核提示，未自动扣除病斑；真实白色病斑、浅色叶脉也可能被标记。")
    if clipped_px:
        quality_warnings.append("检测到接近纯白截断的高亮像素；若原图已过曝，单张照片无法恢复丢失的病斑细节，需重拍，软件不修补或推算遮挡面积。")
    if excluded_px:
        quality_warnings.append("结果为剔除人工标记不可判读区后的候选估计；排除区的病斑面积未知，未按健康区计入，也未补估，应核对两侧排除比例，严重反光请重拍。")
    if corrected_px:
        quality_warnings.append("已按手工反光修正移除部分候选病斑，保留有效半叶面积；请核对真实枯斑未被误删。")
    warnings.extend(quality_warnings)
    metrics = {
        "ck_leaf_px": ck_area,
        "treatment_leaf_px": tx_area,
        "ck_lesion_px": ck_spots,
        "treatment_lesion_px": tx_spots,
        "ck_lesion_percent": None if ck_fraction is None else ck_fraction * 100,
        "treatment_lesion_percent": None if tx_fraction is None else tx_fraction * 100,
        "efficacy_percent": efficacy,
        "normalized_efficacy_percent": normalized,
        "ck_components": _component_count(lesions & ck),
        "treatment_components": _component_count(lesions & treatment),
        "whole_leaf_px": int(leaf.sum()),
        "excluded_leaf_px": int((leaf & ~effective).sum()),
        "baseline_ck_leaf_px": baseline_ck_area,
        "baseline_treatment_leaf_px": baseline_tx_area,
        "glare_candidate_px": glare_px,
        "glare_candidate_percent": 100.0 * glare_px / (baseline_ck_area + baseline_tx_area) if baseline_ck_area + baseline_tx_area else None,
        "ck_glare_px": ck_glare_px,
        "treatment_glare_px": treatment_glare_px,
        "clipped_highlight_px": clipped_px,
        "ck_excluded_px": ck_excluded_px,
        "treatment_excluded_px": treatment_excluded_px,
        "excluded_total_px": excluded_px,
        "ck_excluded_percent": 100.0 * ck_excluded_px / baseline_ck_area if baseline_ck_area else None,
        "treatment_excluded_percent": 100.0 * treatment_excluded_px / baseline_tx_area if baseline_tx_area else None,
        "ck_reflection_corrected_px": ck_corrected_px,
        "treatment_reflection_corrected_px": treatment_corrected_px,
        "reflection_corrected_total_px": corrected_px,
        "manual_reflection_correction": bool(corrected_px),
        "quality_review_required": bool(glare_px or excluded_px or corrected_px),
        "quality_warnings": quality_warnings,
        "measurement_scope": "remaining_readable_area_after_manual_exclusion" if excluded_px else "whole_effective_leaf_area",
        "glare_detection": glare_metadata,
        "lesion_algorithm_version": LESION_ALGORITHM_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "candidate_threshold": threshold,
        "analysis_scale": scale,
        "automatic_midrib": auto_midrib,
        "ck_side_tip_down": ck_side,
        "settings": asdict(settings),
        "area_unit": "original_image_pixels",
        "formula": "100 * (ck_lesion_px - treatment_lesion_px) / ck_lesion_px",
        "midrib_mode": midrib_mode,
    }
    return AnalysisResult(rgb, leaf, lesions, ck, treatment, midrib, metrics, warnings, glare, excluded, raw_lesions,
                          control_points, midrib_mode, false_positive)


def make_overlay(result: AnalysisResult, alpha: float = .45, show_glare: bool = False, show_excluded: bool = True) -> np.ndarray:
    """RGB review image, with optional magenta quality flags and grey exclusions.

    The default does not paint the suspected-glare layer over lesion evidence.
    Explicitly excluded unreadable tissue is shown grey with a white outline.
    """
    output = np.array(result.rgb, copy=True)
    alpha = float(np.clip(alpha, 0, 1))
    for mask, color in ((result.lesion_mask & result.ck_mask, (255, 100, 50)),
                        (result.lesion_mask & result.treatment_mask, (30, 222, 230))):
        output[mask] = (output[mask] * (1 - alpha) + np.asarray(color) * alpha).astype(np.uint8)
    if show_glare and result.glare_mask is not None:
        mask = result.glare_mask
        output[mask] = (output[mask] * .55 + np.asarray((245, 65, 225)) * .45).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, (255, 75, 235), max(1, round(max(output.shape[:2]) / 900)))
    if show_excluded and result.excluded_mask is not None:
        mask = result.excluded_mask
        output[mask] = (output[mask] * .25 + np.asarray((155, 155, 155)) * .75).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, (240, 240, 240), max(1, round(max(output.shape[:2]) / 900)))
    contours, _ = cv2.findContours(result.leaf_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (150, 225, 80), max(1, round(max(output.shape[:2]) / 1000)))
    points = np.rint(result.midrib).astype(np.int32)
    cv2.polylines(output, [points], False, (250, 225, 90), max(1, round(max(output.shape[:2]) / 600)))
    for i, point in enumerate((points[0], points[-1])):
        cv2.circle(output, tuple(point), max(5, round(max(output.shape[:2]) / 180)), (255, 230, 80) if i == 0 else (255, 120, 210), -1)
    return output
