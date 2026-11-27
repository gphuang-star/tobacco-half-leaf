"""Portable, local-only exports for the tobacco half-leaf analysis application."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import uuid
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from leaf_analysis import AnalysisSettings, analyze, make_overlay
from orientation import tip_down_transform, warp_rgb

APP_VERSION = "1.5.0"
METRIC_NAME = "枯斑抑制率"
REQUIRED_MASK_NAMES = ("leaf_mask", "lesion_mask", "ck_mask", "treatment_mask")
MASK_NAMES = REQUIRED_MASK_NAMES + ("glare_mask", "excluded_mask", "false_positive_mask")
QUALITY_FIELDS = ("glare_candidate_px", "ck_glare_px", "treatment_glare_px", "ck_excluded_px",
                  "treatment_excluded_px", "excluded_total_px", "quality_review_required", "quality_warnings",
                  "baseline_ck_leaf_px", "baseline_treatment_leaf_px", "ck_excluded_percent", "treatment_excluded_percent",
                  "glare_candidate_percent", "clipped_highlight_px", "measurement_scope", "glare_detection",
                  "ck_reflection_corrected_px", "treatment_reflection_corrected_px", "reflection_corrected_total_px",
                  "manual_reflection_correction")
LABEL_FIELDS = ("label_text", "label_key", "replicate_index", "label_reviewed", "name_source",
                "label_ocr", "label_region", "label_candidate_text", "metadata_manual", "treatment_manual", "sample_id_manual",
                "photo_name_confirmed")


def _plain(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    return value


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _font(size):
    for font_path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def annotated_image(result, reviewed=False):
    """Add unambiguous labels to an overlay while keeping source pixels intact."""
    transform = tip_down_transform(result.rgb.shape[:2], result.midrib)
    rgb = warp_rgb(make_overlay(result), transform)
    image = Image.fromarray(rgb)
    w, h = image.size
    size = max(16, round(max(w, h) / 65))
    draw = ImageDraw.Draw(image)
    font = _font(size)
    def oriented(point):
        return tuple(np.asarray(transform["matrix"]) @ np.array([float(point[0]), float(point[1]), 1.]))
    points = [oriented(p) for p in result.midrib]
    if len(points) >= 2:
        draw.line(points, fill="#ffdd61", width=max(2, size // 6))
        for point, label in ((points[0], "叶基"), (points[-1], "叶尖")):
            x, y = point
            x = min(max(4, x), max(4, w - size * 3))
            y = min(max(4, y), max(4, h - size * 2))
            draw.text((x, y), label, font=font, fill="#ffdd61", stroke_width=2, stroke_fill="black")
    for mask, label, color in ((result.ck_mask, "CK", "#ff8364"),
                                (result.treatment_mask, "处理", "#50e5d6")):
        yy, xx = np.nonzero(mask)
        if xx.size:
            x, y = oriented((np.mean(xx), np.mean(yy)))
            draw.text((x, y), label, font=font, fill=color, stroke_width=2, stroke_fill="black")
    # A footer keeps provenance and formula readable, outside the measured image.
    metrics = result.metrics
    efficacy = metrics.get("efficacy_percent")
    efficacy_text = "无法计算（CK病斑面积为0）" if efficacy is None else f"{efficacy:.2f}%"
    lines = [
        f"枯斑抑制率 = (CK病斑面积 - 处理病斑面积) / CK病斑面积 × 100% = {efficacy_text}",
        f"CK: {metrics.get('ck_lesion_px', 0):,} px²    处理: {metrics.get('treatment_lesion_px', 0):,} px²",
        ("人工复核：已确认" if reviewed else "人工复核：未确认；自动识别候选，不作为最终实验结论"),
        "橙红：CK病斑   青色：处理病斑   黄线：主脉   灰色：不可判读排除区",
    ]
    if metrics.get("quality_review_required"):
        lines.append(f"疑似反光 CK/处理：{metrics.get('ck_glare_px', 0):,}/{metrics.get('treatment_glare_px', 0):,} px²；"
                     f"实际排除 CK/处理：{metrics.get('ck_excluded_px', 0):,}/{metrics.get('treatment_excluded_px', 0):,} px²")
        lines.append("含不可判读排除区：仅为剩余可判读区域候选估计，明显反光建议重拍。" if metrics.get("excluded_total_px", 0)
                     else "疑似反光仅为提示，可能包含浅白真病斑；未自动从病斑中删除。")
    if metrics.get("reflection_corrected_total_px", 0):
        lines.append(f"手工反光修正：CK/处理分别去除 {metrics.get('ck_reflection_corrected_px', 0):,}/"
                     f"{metrics.get('treatment_reflection_corrected_px', 0):,} px² 病斑，保留该处半叶面积。")
    footer_h = len(lines) * (size + 3) + 20
    output = Image.new("RGB", (w, h + footer_h), "#12221f")
    output.paste(image)
    draw = ImageDraw.Draw(output)
    for idx, line in enumerate(lines):
        # Fit long text to narrow exported images without clipping.
        line_font = font
        for trial in range(size, 8, -1):
            line_font = _font(trial)
            if draw.textbbox((0, 0), line, font=line_font)[2] <= w - 16:
                break
        draw.text((8, h + 8 + idx * (size + 3)), line, font=line_font, fill="#e6f4ee")
    return output


def export_batch(records, output_dir):
    """Create a unique export folder; never overwrite originals or earlier runs.

    records may contain unanalyzed images: these are listed as skipped in the
    manifest. A successful export always contains at least one analyzed record.
    """
    records = list(records)
    valid = [r for r in records if r.get("result") is not None]
    if not valid:
        raise ValueError("没有可导出的分析结果，请先完成识别。")
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Frozen Windows runtimes may not have a locale codec for non-ASCII format
    # literals. Keep Unicode outside strftime, which only formats numeric fields.
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    target = root / (f"烟草枯斑抑制率_{stamp}_" + uuid.uuid4().hex[:6])
    target.mkdir()
    manifest = {
        "schema": "tobacco-half-leaf-session-v1", "app_version": APP_VERSION,
        "metric_name": METRIC_NAME,
        "glare_policy": "疑似反光只提示；仅人工指定的不可判读区域从两侧有效区和病斑中扣除，无法恢复其中真实病斑。",
        "healthy_reflection_policy": "手工选区、橡皮擦和本图一键去除仅修改病斑计数，半叶面积保留；修正逐张保存，不复制到其他照片。紫色为候选，操作后仍需核对真实枯斑未被误删。",
        "created_at": datetime.now().astimezone().isoformat(),
        "formula": "(ck_lesion_px-treatment_lesion_px)/ck_lesion_px*100",
        "area_unit": "px^2", "coordinate_system": "EXIF-oriented original image; x right, y down",
        "side_rule": "from leaf base to tip; CK is the right side when tip points down",
        "numbering_rule": "同标签批量识别时按导入顺序、逐张采用时按采用顺序分配R编号；编号不等同于已确认的独立生物学重复。",
        "label_number_ledger": {},
        "notes": ["叶片有效面积扣除了设置的叶缘和主脉排除带。",
                  "枯斑抑制率可为负值。CK病斑面积为0时，枯斑抑制率为空。",
                  "按病斑占比计算的枯斑抑制率仅为辅助指标，不替代面积公式。",
                  "病斑连通域数量不是可靠的独立病斑个数。", "未经人工复核的结果仅为候选。",
                  "存在不可判读排除区时，仅为剩余可判读区域的候选估计；质量提示不随人工复核消失。"],
        "skipped": [str(r.get("path", "")) for r in records if r.get("result") is None],
        "images": [],
    }
    rows = []
    for index, record in enumerate(valid, 1):
        result = record["result"]
        rgb = np.asarray(record.get("rgb", result.rgb), dtype=np.uint8)
        source = Path(record.get("source_path", record.get("path", f"image_{index}")))
        export_name = str(record.get("sample_id") or source.stem)
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", export_name).strip(". ")[:100] or "leaf"
        folder = target / f"{index:03d}_{stem}"
        folder.mkdir()
        Image.fromarray(rgb).save(folder / "original.png")
        reviewed = bool(record.get("reviewed", False))
        annotated_image(result, reviewed).save(folder / "annotated.png")
        masks = {name: (np.zeros(rgb.shape[:2], dtype=bool) if getattr(result, name, None) is None else
                        np.asarray(getattr(result, name), dtype=bool)) for name in MASK_NAMES}
        for name, mask in masks.items():
            if mask.shape != rgb.shape[:2]:
                raise ValueError(f"{source.name} 的 {name} 尺寸不一致。")
            Image.fromarray(mask.astype(np.uint8) * 255).save(folder / f"{name}.png")
        for name in ("leaf_override", "lesion_override", "exclusion_override", "false_positive_override"):
            value = record.get(name)
            if value is not None:
                masks[name] = np.asarray(value, dtype=bool)
        np.savez_compressed(folder / "masks.npz", **masks)
        settings = record.get("settings") or AnalysisSettings()
        settings_dict = asdict(settings) if hasattr(settings, "__dataclass_fields__") else dict(settings)
        item = {
            "id": index, "source_path": str(source), "source_name": source.name,
            "folder": folder.name, "original_sha256": _sha(folder / "original.png"),
            "masks_sha256": _sha(folder / "masks.npz"),
            "settings": settings_dict, "ck_side": record.get("ck_side", "right"),
            "midrib": _plain(result.midrib), "reviewed": reviewed,
            "midrib_control_points": _plain(getattr(result, "midrib_control_points", None) or result.midrib),
            "midrib_mode": getattr(result, "midrib_mode", "polyline"),
            "sample_id": record.get("sample_id", source.stem),
            "treatment": record.get("treatment", ""),
            "metrics": _plain(result.metrics), "warnings": list(result.warnings),
            "has_leaf_override": record.get("leaf_override") is not None,
            "has_lesion_override": record.get("lesion_override") is not None,
            "has_exclusion_override": record.get("exclusion_override") is not None,
            "has_false_positive_override": record.get("false_positive_override") is not None,
        }
        for key in LABEL_FIELDS:
            if key in record:
                item[key] = _plain(record[key])
        ledger = manifest["label_number_ledger"]
        for key, value in (record.get("label_number_ledger") or {}).items():
            ledger[key] = max(int(ledger.get(key, 0)), int(value))
        if record.get("label_key") and isinstance(record.get("replicate_index"), int):
            key = record["label_key"]
            ledger[key] = max(int(ledger.get(key, 0)), record["replicate_index"])
        manifest["images"].append(item)
        m = result.metrics
        rows.append({
            "序号": index, "文件名": source.name,
            "样本编号": item["sample_id"], "处理或浓度": item["treatment"],
            "标签内容": record.get("label_text", ""),
            "标签核对状态": ("已核对" if record.get("label_reviewed") else "待核对") if record.get("label_text") else "未采用标签",
            "标签R编号": record.get("replicate_index"),
            "命名来源": record.get("name_source", "manual"),
            "OCR候选": (record.get("label_ocr") or {}).get("text", ""),
            "复核状态": "已人工复核" if reviewed else "未复核候选",
            "CK病斑面积_px2": m.get("ck_lesion_px"), "处理病斑面积_px2": m.get("treatment_lesion_px"),
            "枯斑抑制率_百分比": m.get("efficacy_percent"),
            "主脉分界类型": "平滑曲线" if item["midrib_mode"] == "smooth" else "折线",
            "照片名称已确认": bool(record.get("photo_name_confirmed", False)),
            "CK有效半叶面积_px2": m.get("ck_leaf_px"), "处理有效半叶面积_px2": m.get("treatment_leaf_px"),
            "CK病斑占比_百分比": m.get("ck_lesion_percent"), "处理病斑占比_百分比": m.get("treatment_lesion_percent"),
            "辅助_按病斑占比枯斑抑制率_百分比": m.get("normalized_efficacy_percent"),
            "CK疑似反光面积_px2": m.get("ck_glare_px", 0), "处理疑似反光面积_px2": m.get("treatment_glare_px", 0),
            "CK不可判读排除面积_px2": m.get("ck_excluded_px", 0), "处理不可判读排除面积_px2": m.get("treatment_excluded_px", 0),
            "CK不可判读排除比例_百分比": m.get("ck_excluded_percent", 0),
            "处理不可判读排除比例_百分比": m.get("treatment_excluded_percent", 0),
            "CK人工修正反光误检病斑面积_px2": m.get("ck_reflection_corrected_px", 0),
            "处理人工修正反光误检病斑面积_px2": m.get("treatment_reflection_corrected_px", 0),
            "仍需检查反光质量": bool(m.get("quality_review_required", False)),
            "结果范围": "剔除不可判读区后的候选估计" if m.get("excluded_total_px", 0) else "未剔除不可判读区域",
            "CK病斑连通域数": m.get("ck_components"), "处理病斑连通域数": m.get("treatment_components"),
            "CK侧_叶尖向下": "右" if item["ck_side"] == "right" else "左（已交换）",
            "手工病斑修正": item["has_lesion_override"], "灵敏度": settings_dict.get("sensitivity"),
            "最小斑面积_px2": settings_dict.get("min_spot_area"),
            "中脉排除_px": settings_dict.get("vein_exclusion_px"),
            "叶缘排除_px": settings_dict.get("edge_exclusion_px"),
            "提示": "；".join(result.warnings), "原图路径": str(source), "标注图": f"{folder.name}/annotated.png",
        })
    with (target / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            # Prevent filenames/paths from being interpreted as Excel formulas.
            writer.writerow({k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
                             for k, v in row.items()})
    (target / "session.json").write_text(json.dumps(_plain(manifest), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (target / "说明.txt").write_text(
        "results.csv：逐图结果，可用Excel打开；未复核候选不能视为最终实验结论。\n"
        "session.json：在软件中使用“打开复核工程”恢复；请保留整个批次文件夹。\n"
        "每张图片文件夹：original.png为EXIF方向纠正后的无损图；annotated.png为候选病斑标注；\n"
        "*_mask.png为原始分辨率二值掩膜，白色为选中区域；masks.npz为复核工程数据。\n"
        "面积单位为像素平方，未提供实物标尺，因此不输出mm²。\n"
        "同一照片内的面积比不需要长度标定；请保持两侧光照一致、叶片平展。\n"
        "软件识别颜色异常，不能自动判断病斑是否由病毒、药害、反光或伤口造成。\n"
        "glare_mask.png：疑似反光提示，不自动当作反光，也不自动从病斑中剔除；可能包括真实浅白枯斑。\n"
        "excluded_mask.png：实际人工排除的不可判读区域。该区不算健康，也不填补真实病斑；结果只对剩余可判读区域估计。\n"
        "false_positive_mask.png：人工已确认健康的反光误检修正区域；仅去除相交病斑，保留半叶面积。CSV另记录实际减少的病斑像素。\n"
        "反光质量提示与人工复核独立，明显过曝、两侧遮挡不对称建议重拍。\n"
        "标签OCR为候选；标签核对状态与病斑复核状态分别保存。R编号表示同标签照片的顺序，不能仅据此认定独立生物学重复。\n", encoding="utf-8")
    return target


def load_session(session_path):
    """Load exported pixels and masks, verifying checksums, without trusting paths."""
    session_path = Path(session_path).expanduser().resolve()
    data = json.loads(session_path.read_text(encoding="utf-8"))
    if data.get("schema") != "tobacco-half-leaf-session-v1":
        raise ValueError("不是支持的烟草半叶病斑复核工程。")
    records = []
    valid_fields = {f.name for f in fields(AnalysisSettings)}
    for item in data["images"]:
        folder = (session_path.parent / item["folder"]).resolve()
        if not folder.is_relative_to(session_path.parent):
            raise ValueError("复核工程包含无效的相对路径。")
        original = folder / "original.png"
        mask_path = folder / "masks.npz"
        if _sha(original) != item["original_sha256"] or _sha(mask_path) != item["masks_sha256"]:
            raise ValueError(f"{item['source_name']} 的工程文件校验失败，文件可能已更改。")
        with Image.open(original) as image:
            rgb = np.array(image.convert("RGB"))
        with np.load(mask_path, allow_pickle=False) as archive:
            arrays = {name: np.array(archive[name], dtype=bool) for name in archive.files}
        for name in REQUIRED_MASK_NAMES:
            if name not in arrays or arrays[name].shape != rgb.shape[:2]:
                raise ValueError("复核工程的掩膜尺寸不正确。")
        for name in MASK_NAMES + ("leaf_override", "lesion_override", "exclusion_override", "false_positive_override"):
            if name in arrays and arrays[name].shape != rgb.shape[:2]:
                raise ValueError("复核工程的掩膜尺寸不正确。")
        settings = AnalysisSettings(**{k: v for k, v in item["settings"].items() if k in valid_fields})
        exclusion_source = arrays.get("exclusion_override")
        if exclusion_source is None and "excluded_mask" in arrays and arrays["excluded_mask"].any():
            exclusion_source = arrays["excluded_mask"]
        false_positive_source = arrays.get("false_positive_override")
        if false_positive_source is None and "false_positive_mask" in arrays and arrays["false_positive_mask"].any():
            false_positive_source = arrays["false_positive_mask"]
        control_points = item.get("midrib_control_points", item["midrib"])
        midrib_mode = item.get("midrib_mode", "polyline")
        result = analyze(rgb, settings, midrib=control_points, midrib_mode=midrib_mode, ck_side=item["ck_side"],
                         leaf_override=arrays["leaf_mask"], lesion_override=arrays.get("lesion_override"),
                         exclusion_override=exclusion_source, false_positive_override=false_positive_source)
        computed_quality = {name: result.metrics[name] for name in QUALITY_FIELDS if name in result.metrics}
        # Preserve the exact exported result, including warnings and effective masks.
        for name in MASK_NAMES:
            if name in arrays:
                setattr(result, name, arrays[name])
        result.metrics = dict(item["metrics"])
        result.midrib = item["midrib"]
        result.midrib_control_points = control_points
        result.midrib_mode = midrib_mode
        # Legacy projects gain quality hints without changing their saved areas.
        for name, value in computed_quality.items():
            result.metrics.setdefault(name, value)
        # Refresh old project terminology while retaining the original numeric
        # fields, masks and formula for backward compatibility.
        result.warnings = [str(w).replace("防效", METRIC_NAME).replace("药效", METRIC_NAME)
                           for w in item["warnings"]]
        for warning in result.metrics.get("quality_warnings", []):
            if warning not in result.warnings:
                result.warnings.append(warning)
        records.append({"path": str(original), "source_path": item["source_path"], "rgb": rgb,
                        "result": result, "settings": settings, "reviewed": item["reviewed"],
                        "ck_side": item["ck_side"], "midrib": control_points, "midrib_mode": midrib_mode,
                        "sample_id": item.get("sample_id", item["source_name"]),
                        "treatment": item.get("treatment", ""),
                        "leaf_override": arrays.get("leaf_override"),
                        "lesion_override": arrays.get("lesion_override"),
                        "exclusion_override": exclusion_source,
                        "false_positive_override": false_positive_source,
                        "photo_name_confirmed": bool(item.get("photo_name_confirmed", False))})
        for key in LABEL_FIELDS:
            if key in item:
                records[-1][key] = item[key]
        records[-1]["label_number_ledger"] = dict(data.get("label_number_ledger", {}))
    return records
