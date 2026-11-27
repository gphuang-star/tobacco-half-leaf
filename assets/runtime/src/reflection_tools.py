"""Per-photo reflection selections and reversible direct or confirmed edits."""
from __future__ import annotations

import cv2
import numpy as np


def select_component(glare_mask, point, fallback_mask=None):
    """Select exactly one connected candidate; never select all highlights."""
    primary = np.asarray(glare_mask, dtype=bool)
    if primary.ndim != 2:
        raise ValueError("候选区域需要二维掩膜。")
    empty = np.zeros_like(primary)
    x, y = map(lambda v: int(round(float(v))), point)
    h, w = primary.shape
    if not (0 <= x < w and 0 <= y < h):
        return empty
    source = primary
    if not source[y, x]:
        if fallback_mask is None:
            return empty
        source = np.asarray(fallback_mask, dtype=bool)
        if source.shape != primary.shape:
            raise ValueError("候选掩膜尺寸不一致。")
        if not source[y, x]:
            return empty
    work = source.astype(np.uint8)
    cv2.floodFill(work, None, (x, y), 2, flags=8)
    return work == 2


def display_polygon_to_source(points, scale=1., offset=(0., 0.), inverse=None):
    """Invert the same tip-down display transform used for all other tools.

    Do not clamp vertices: a rectangle partly outside a rotated photo must be
    clipped as a polygon, rather than distorted by clamping individual corners.
    """
    coords = np.asarray(points, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all():
        raise ValueError("选区坐标无效。")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("显示缩放比例无效。")
    coords = (coords - np.asarray(offset, dtype=float)) / float(scale)
    if inverse is not None:
        matrix = np.asarray(inverse, dtype=float)
        if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            raise ValueError("图片方向变换无效。")
        coords = np.column_stack((coords, np.ones(len(coords)))) @ matrix.T
    return coords.tolist()


def polygon_mask(shape, source_points, leaf_mask=None):
    h, w = int(shape[0]), int(shape[1])
    if h <= 0 or w <= 0:
        raise ValueError("图片尺寸无效。")
    output = np.zeros((h, w), dtype=np.uint8)
    points = np.asarray(source_points, dtype=float)
    if points.size == 0:
        return output.astype(bool)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or np.max(np.abs(points)) > 1e7:
        raise ValueError("选区坐标无效。")
    if len(points) >= 3:
        cv2.fillPoly(output, [np.rint(points).astype(np.int32)], 1)
    mask = output.astype(bool)
    if leaf_mask is not None:
        leaf = np.asarray(leaf_mask, dtype=bool)
        if leaf.shape != mask.shape:
            raise ValueError("叶片范围与选区尺寸不一致。")
        mask &= leaf
    return mask


def combine_selection(current, incoming, operation="replace"):
    incoming = np.asarray(incoming, dtype=bool)
    if incoming.ndim != 2:
        raise ValueError("选区需要二维掩膜。")
    previous = np.zeros_like(incoming) if current is None else np.asarray(current, dtype=bool)
    if previous.shape != incoming.shape:
        raise ValueError("选区尺寸不一致。")
    if operation == "replace":
        return incoming.copy()
    if operation == "add":
        return previous | incoming
    if operation == "subtract":
        return previous & ~incoming
    raise ValueError("选区组合操作无效。")


def apply_selection(record, selection, action="false_positive", history_limit=20):
    """Confirm one operation on one record, without running image analysis."""
    if action not in {"false_positive", "unreadable", "restore"}:
        raise ValueError("请选择确认误检、不可判读或恢复修正。")
    result = record.get("result")
    if result is None:
        raise ValueError("请先完成当前照片的叶片识别。")
    leaf = np.asarray(result.leaf_mask, dtype=bool)
    selected = np.asarray(selection, dtype=bool)
    if selected.shape != leaf.shape:
        raise ValueError("选区与原图尺寸不一致。")
    selected = selected & leaf
    if not selected.any():
        return False
    keys = ("false_positive_override", "exclusion_override")
    snapshot, masks = {}, {}
    for key in keys:
        old = record.get(key)
        snapshot[key] = None if old is None else np.asarray(old, dtype=bool).copy()
        masks[key] = np.zeros_like(leaf) if old is None else np.asarray(old, dtype=bool).copy()
        if masks[key].shape != leaf.shape:
            raise ValueError("已保存的修正掩膜尺寸无效。")
    healthy, unknown = masks[keys[0]], masks[keys[1]]
    if action == "false_positive":
        healthy |= selected
        unknown &= ~selected
    elif action == "unreadable":
        unknown |= selected
        healthy &= ~selected
    else:
        healthy &= ~selected
        unknown &= ~selected
    changed = any(not np.array_equal(masks[k], np.zeros_like(leaf) if snapshot[k] is None else snapshot[k]) for k in keys)
    if not changed:
        return False
    history = record.setdefault("undo", [])
    history.append(("reflection_pair", snapshot))
    del history[:-max(1, int(history_limit))]
    for key in keys:
        record[key] = masks[key] if masks[key].any() else None
    record["reviewed"] = False
    return True


def undo_last_correction(record):
    history = record.get("undo", [])
    if not history or history[-1][0] != "reflection_pair":
        return False
    _, snapshot = history.pop()
    for key in ("false_positive_override", "exclusion_override"):
        value = snapshot[key]
        record[key] = None if value is None else np.asarray(value, dtype=bool).copy()
    record["reviewed"] = False
    return True


def erasable_glare_mask(record):
    """Return only the currently visible purple candidates for this photo.

    Saved corrections and unreadable regions are never reclassified by the
    quick eraser, including while their updated analysis is still pending.
    """
    result = record.get("result")
    if result is None:
        raise ValueError("请先完成当前照片的叶片识别。")
    leaf = np.asarray(result.leaf_mask, dtype=bool)
    if leaf.ndim != 2:
        raise ValueError("叶片范围需要二维掩膜。")

    def checked(value):
        if value is None:
            return np.zeros_like(leaf)
        mask = np.asarray(value, dtype=bool)
        if mask.shape != leaf.shape:
            raise ValueError("反光修正与原图尺寸不一致。")
        return mask

    candidates = checked(getattr(result, "glare_mask", None)) & leaf
    for name in ("false_positive_mask", "excluded_mask"):
        candidates &= ~checked(getattr(result, name, None))
    for name in ("false_positive_override", "exclusion_override"):
        candidates &= ~checked(record.get(name))
    return candidates


def erase_glare(record, region=None, history_limit=20):
    """Immediately remove purple candidates from lesions, keeping leaf area.

    One call is one undoable operation. None means all remaining purple in the
    current photo; a stroke mask affects only the purple it actually crosses.
    """
    selected = erasable_glare_mask(record)
    if region is not None:
        region = np.asarray(region, dtype=bool)
        if region.shape != selected.shape:
            raise ValueError("橡皮擦范围与原图尺寸不一致。")
        selected &= region
    return apply_selection(record, selected, action="false_positive", history_limit=history_limit)


def brush_stroke_mask(shape, start, end, radius):
    """A continuous round stroke in original-image coordinates, safely clipped."""
    h, w = int(shape[0]), int(shape[1])
    if h <= 0 or w <= 0:
        raise ValueError("图片尺寸无效。")
    points = np.asarray((start, end), dtype=float)
    if points.shape != (2, 2) or not np.isfinite(points).all() or np.max(np.abs(points)) > 1e7:
        raise ValueError("橡皮擦坐标无效。")
    if not np.isfinite(radius) or radius <= 0 or radius > 1e7:
        raise ValueError("橡皮擦半径无效。")
    r = max(1, int(round(radius)))
    a, b = (tuple(int(v) for v in p) for p in np.rint(points))
    output = np.zeros((h, w), dtype=np.uint8)
    cv2.line(output, a, b, 1, 2 * r, lineType=cv2.LINE_8)
    cv2.circle(output, a, r, 1, -1)
    cv2.circle(output, b, r, 1, -1)
    return output.astype(bool)
