"""Reviewed named leaf-only photo copies, with traceable crop/orientation data."""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import uuid

import numpy as np
from PIL import Image

from orientation import tip_down_transform, warp_rgb


def validate_photo_name(value):
    name = str(value or "").strip()
    if not name or name in {".", ".."} or len(name) > 160:
        raise ValueError("请填写不超过160字的有效样本名。")
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith((".", " ")):
        raise ValueError(f"样本名含文件名禁用字符：{name}")
    first = name.split(".", 1)[0].rstrip(". ").upper()
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if first in reserved:
        raise ValueError(f"样本名为 Windows 保留名称：{name}")
    return name


def _rgb_and_mask(record):
    result = record.get("result")
    if result is None:
        raise ValueError("照片尚未取得叶片范围，请先完成识别或修正叶片边界。")
    rgb = record.get("rgb")
    if rgb is None:
        rgb = result.rgb
    rgb = np.asarray(rgb)
    leaf = np.asarray(result.leaf_mask, dtype=bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or leaf.shape != rgb.shape[:2] or not leaf.any():
        raise ValueError("叶片照片或叶片轮廓为空/尺寸不一致，无法导出。")
    return rgb, leaf


def _crop_details(record, margin_px):
    if not isinstance(margin_px, (int, np.integer)) or not 0 <= margin_px <= 1000:
        raise ValueError("裁剪留边须为0至1000之间的整数像素。")
    rgb, leaf = _rgb_and_mask(record)
    y, x = np.nonzero(leaf)
    h, w = leaf.shape
    box = [max(0, int(x.min()) - margin_px), max(0, int(y.min()) - margin_px),
           min(w, int(x.max()) + 1 + margin_px), min(h, int(y.max()) + 1 + margin_px)]
    x0, y0, x1, y1 = box
    pixels = rgb[y0:y1, x0:x1].copy()
    pixels[~leaf[y0:y1, x0:x1]] = 0
    result = record["result"]
    controls = getattr(result, "midrib_control_points", None) or getattr(result, "midrib", None)
    if controls is None or len(controls) < 2:
        raise ValueError("请先确认叶基、叶尖，才能导出叶尖朝下的照片。")
    local_points = [[float(px) - x0, float(py) - y0] for px, py in controls]
    transform = tip_down_transform(pixels.shape[:2], local_points)
    return warp_rgb(pixels, transform), box, transform


def make_leaf_photo(record, margin_px=12):
    """Preview/export a whole-leaf RGB cutout; lesions/exclusion masks are unused.

    Rotation affects this photo copy only. Original pixels and measurement masks
    are never changed. Arbitrary-angle output rotation uses bilinear sampling.
    """
    pixels, box, _ = _crop_details(record, margin_px)
    return Image.fromarray(pixels), box


def export_leaf_photos(records, output_dir, *, margin_px=12):
    records = list(records)
    eligible, skipped, names = [], [], set()
    # Complete name validation before creating any output photographs.
    for rec in records:
        source = str(rec.get("source_path") or rec.get("path") or "")
        if not rec.get("photo_name_confirmed"):
            skipped.append(dict(source_path=source, reason="名称尚未确认"))
            continue
        if rec.get("result") is None or rec.get("pending"):
            skipped.append(dict(source_path=source, reason="叶片范围尚未识别完成"))
            continue
        name = validate_photo_name(rec.get("sample_id"))
        key = unicodedata.normalize("NFKC", name).casefold()
        if key in names:
            raise ValueError(f"确认的样本名重复，请修改后再导出：{name}")
        names.add(key)
        _rgb_and_mask(rec)
        eligible.append((rec, name, source))
    if not eligible:
        raise ValueError("没有可导出的叶片，请先确认名称并完成叶片范围识别。")
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    target = root / ("叶片照片_" + stamp + "_" + uuid.uuid4().hex[:6])
    photos = target / "photos"
    photos.mkdir(parents=True)
    rows, items = [], []
    for rec, name, source in eligible:
        pixels, box, transform = _crop_details(rec, margin_px)
        filename = name + ".png"
        output = photos / filename
        Image.fromarray(pixels).save(output)
        sha = hashlib.sha256(output.read_bytes()).hexdigest()
        rows.append({"原图路径": source, "处理名": rec.get("treatment", ""), "确认样本名": name,
                     "输出照片": "photos/" + filename, "裁剪框_x0_y0_x1_y1": json.dumps(box),
                     "叶尖朝下旋转角度": transform["angle_degrees"], "照片名称已确认": True,
                     "测量图已复核": bool(rec.get("reviewed", False))})
        items.append(dict(source_path=source, sample_id=name, treatment=rec.get("treatment", ""),
                          photo_name_confirmed=True, filename="photos/" + filename, crop_box=box,
                          orientation_matrix=transform["matrix"].tolist(), rotation_degrees=transform["angle_degrees"],
                          sha256=sha, image_size=[int(pixels.shape[1]), int(pixels.shape[0])]))
    with (target / "map.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v) for k, v in row.items()})
    manifest = dict(schema="reviewed-leaf-photos-v1", created_at=datetime.now().astimezone().isoformat(),
                    orientation="tip_down", background="black_outside_whole_leaf", images=items, skipped=skipped,
                    notes=["按完整叶片轮廓去除标签和背景；原图及测量掩膜不改动。",
                           "方向由已确认的叶基到叶尖决定；任意角旋转仅用于照片副本，原始坐标面积不重算。",
                           "输出保留反光/不可判读区的原始组织图像，不使用病斑或反光排除掩膜抠图。",
                           "叶片轮廓不完整时请回主界面修正后再导出。"])
    (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
