"""Small geometry helpers shared by the draggable main-vein editor and tests."""
from __future__ import annotations

import math

import numpy as np


def sample_curve(points, mode="smooth"):
    """Interpolate editable controls with a chord-parameterized cubic curve.

    The same samples are used by the canvas and by the measurement engine.
    Chord-based parameterization preserves geometry when the image is rotated.
    Two points stay an exact straight line. Legacy polylines are unchanged.
    """
    controls = np.asarray(points, dtype=float)
    if controls.ndim != 2 or controls.shape[1] != 2 or len(controls) < 2 or not np.isfinite(controls).all():
        raise ValueError("主脉至少需要两个有限坐标点，顺序为叶基到叶尖。")
    lengths = np.linalg.norm(np.diff(controls, axis=0), axis=1)
    if np.any(lengths < .1):
        raise ValueError("相邻主脉控制点不能重合。")
    if np.linalg.norm(controls[-1] - controls[0]) < .5:
        raise ValueError("叶基与叶尖不能重合，请按叶基到叶尖绘制开放主脉。")
    if mode not in {"polyline", "smooth"}:
        raise ValueError("主脉模式必须为 polyline 或 smooth。")
    if mode == "polyline" or len(controls) == 2:
        return controls.tolist()
    intervals = np.sqrt(lengths)
    velocities = np.diff(controls, axis=0) / intervals[:, None]
    tangents = np.empty_like(controls)
    tangents[0], tangents[-1] = velocities[0], velocities[-1]
    for i in range(1, len(controls) - 1):
        before, after = intervals[i - 1], intervals[i]
        tangents[i] = (velocities[i - 1] * after + velocities[i] * before) / (before + after)
    step = max(3., float(lengths.sum()) / 48.)
    samples = []
    for i, length in enumerate(lengths):
        count = max(6, min(24, int(math.ceil(float(length) / step))))
        u = np.arange(count, dtype=float) / count
        u2, u3 = u * u, u * u * u
        segment = ((2 * u3 - 3 * u2 + 1)[:, None] * controls[i]
                   + (u3 - 2 * u2 + u)[:, None] * tangents[i] * intervals[i]
                   + (-2 * u3 + 3 * u2)[:, None] * controls[i + 1]
                   + (u3 - u2)[:, None] * tangents[i + 1] * intervals[i])
        # Retain control points exactly instead of accumulating interpolation error.
        segment[0] = controls[i]
        samples.extend(segment.tolist())
    samples.append(controls[-1].tolist())
    return samples


def hit_test(points, point, tolerance=10):
    """Return a nearby handle first, then the closest line segment."""
    x, y = point
    nearest = None
    for index, (px, py) in enumerate(points):
        distance = math.hypot(x - px, y - py)
        if distance <= tolerance and (nearest is None or distance < nearest[0]):
            nearest = (distance, index)
    if nearest is not None:
        return "point", nearest[1]
    nearest = None
    for index, ((ax, ay), (bx, by)) in enumerate(zip(points, points[1:])):
        vx, vy = bx - ax, by - ay
        length2 = vx * vx + vy * vy
        t = max(0., min(1., ((x - ax) * vx + (y - ay) * vy) / length2)) if length2 else 0
        distance = math.hypot(x - ax - t * vx, y - ay - t * vy)
        if distance <= tolerance * .8 and (nearest is None or distance < nearest[0]):
            nearest = (distance, index)
    return ("line", nearest[1]) if nearest is not None else None


def drag_points(points, start, current, kind, index, width, height):
    """Move from an immutable drag origin; translating a line keeps its shape."""
    output = [[float(x), float(y)] for x, y in points]
    if not output:
        return output
    max_x, max_y = max(0., width - 1.), max(0., height - 1.)
    dx, dy = current[0] - start[0], current[1] - start[1]
    if kind == "point":
        x, y = output[index]
        output[index] = [min(max_x, max(0., x + dx)), min(max_y, max(0., y + dy))]
    else:
        dx = min(max_x - max(p[0] for p in output), max(-min(p[0] for p in output), dx))
        dy = min(max_y - max(p[1] for p in output), max(-min(p[1] for p in output), dy))
        output = [[x + dx, y + dy] for x, y in output]
    return output


def valid_points(points):
    return (len(points) >= 2 and all(math.isfinite(float(v)) for p in points for v in p)
            and math.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1]) >= .5
            and all(math.hypot(b[0] - a[0], b[1] - a[1]) >= .5 for a, b in zip(points, points[1:])))
