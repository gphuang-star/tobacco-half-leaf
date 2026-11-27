"""Display/export rotation; scientific measurements stay in original pixels."""
from __future__ import annotations

import math
import cv2
import numpy as np


def tip_down_transform(shape, midrib):
    h, w = int(shape[0]), int(shape[1])
    if h < 1 or w < 1:
        raise ValueError("图像尺寸不能为空。")
    points = np.asarray(midrib, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("需要有效的叶基、叶尖坐标确定朝向。")
    vx, vy = points[-1] - points[0]
    if math.hypot(vx, vy) < .1:
        raise ValueError("叶基和叶尖不能重合。")
    # In screen coordinates a clockwise angle sends the base-to-tip vector down.
    angle = math.pi / 2 - math.atan2(vy, vx)
    cosine, sine = math.cos(angle), math.sin(angle)
    if abs(cosine) < 1e-12:
        cosine = 0.
    if abs(sine) < 1e-12:
        sine = 0.
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=float)
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float) @ rotation.T
    low, high = corners.min(axis=0), corners.max(axis=0)
    matrix = np.column_stack((rotation, -low))
    width, height = np.ceil(high - low - 1e-10).astype(int) + 1
    return dict(matrix=matrix, inverse=cv2.invertAffineTransform(matrix), width=int(width), height=int(height),
                angle_degrees=math.degrees(angle))


def warp_rgb(rgb, transform):
    """Rotate a display/copy only, expanding the canvas so no corners are cut."""
    return cv2.warpAffine(np.asarray(rgb), np.asarray(transform["matrix"], dtype=float),
                          (int(transform["width"]), int(transform["height"])),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
