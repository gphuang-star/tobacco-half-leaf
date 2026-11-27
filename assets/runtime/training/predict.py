"""Offline candidate inference from the trained tobacco lesion/glare models.

Examples (run from the repository, using its training support scripts):
  python training/cli.py predict --model-dir MODEL --image leaf.jpg --out predictions
  python training/cli.py predict --model-dir MODEL --folder PHOTOS --out predictions --export-efficacy

Outputs are independent binary candidate masks (0/255) in EXIF-oriented working
coordinates, longest side <=2048. Glare is NEVER subtracted from the lesion mask.
No original photo is overwritten. Predictions are not human training labels.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import uuid

import cv2
import numpy as np
from PIL import Image, ImageOps


SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
WORKING_MAX_SIDE = 2048
HALO = 36  # > GaussianBlur's float32 auto-kernel radius for sigma=6.


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_support(model_dir):
    # Model directories contain data, never imported Python code. The checked
    # feature implementation always comes from this repository.
    import trainer
    import preannotate
    return trainer, preannotate


def load_models(model_dir, trainer, heads):
    model_dir = Path(model_dir).resolve()
    config_path = model_dir / "feature_config.json"
    if not config_path.is_file():
        raise ValueError("模型目录中没有feature_config.json，请选择具体模型版本文件夹。")
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if config.get("version") != trainer.FEATURE_VERSION or config.get("feature_names") != trainer.FEATURE_NAMES:
        raise ValueError("模型特征配置与依赖脚本不一致，不能继续预测。")
    models, model_hashes = {}, {}
    for head in heads:
        path = model_dir / f"{head}_rtrees.xml"
        if not path.is_file():
            raise ValueError(f"缺少{head}模型；只有病斑模型时可选择 --head lesion。")
        model = trainer._load_model(path)
        if model.getVarCount() != len(trainer.FEATURE_NAMES):
            raise ValueError(f"{head}模型特征数不一致。")
        models[head] = model
        model_hashes[head] = sha256_file(path)
    return models, config, model_hashes


def load_working_rgb(path):
    path = Path(path)
    with Image.open(path) as original:
        source_size = original.size
        orientation = int(original.getexif().get(274, 1))
        image = ImageOps.exif_transpose(original).convert("RGB")
    oriented_size = image.size
    image.thumbnail((WORKING_MAX_SIDE, WORKING_MAX_SIDE), Image.Resampling.LANCZOS)
    rgb = np.asarray(image, dtype=np.uint8).copy()
    info = dict(original_width=source_size[0], original_height=source_size[1],
                exif_orientation=orientation, oriented_width=oriented_size[0], oriented_height=oriented_size[1],
                width=image.width, height=image.height,
                scale_x=image.width / oriented_size[0], scale_y=image.height / oriented_size[1],
                coordinate_system="EXIF-transposed working RGB, x right, y down",
                max_side=WORKING_MAX_SIDE)
    return rgb, info


def tile_feature_rows(rgb, roi, trainer, tile_rows=128, halo=HALO):
    """Yield bounded ROI matrices, preserving full-image local features.

    Each core stripe includes a source-image halo. GaussianBlur/Sobel therefore
    see the same neighborhood as training; only the true image outer border
    uses OpenCV's reflected border. No full-image H*W*20 cube is allocated.
    """
    rgb, roi = np.asarray(rgb), np.asarray(roi, dtype=bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or roi.shape != rgb.shape[:2]:
        raise ValueError("预测需要uint8 RGB与同尺寸叶片范围。")
    if not isinstance(tile_rows, int) or not 16 <= tile_rows <= 512 or halo < HALO:
        raise ValueError("分块行数须为16至512，边界上下文至少36像素。")
    h, w = roi.shape
    feature_count = len(trainer.FEATURE_NAMES)
    for top in range(0, h, tile_rows):
        bottom = min(h, top + tile_rows)
        local_y, local_x = np.nonzero(roi[top:bottom])
        if not local_y.size:
            continue
        source_top, source_bottom = max(0, top - halo), min(h, bottom + halo)
        source = np.ascontiguousarray(rgb[source_top:source_bottom])
        global_y = local_y + top
        source_indices = (global_y - source_top) * w + local_x
        output_indices = global_y * w + local_x
        x = np.empty((len(source_indices), feature_count), dtype=np.float32)
        count = 0
        for column, plane in enumerate(trainer._feature_planes(source)):
            if column >= feature_count:
                raise ValueError("模型依赖产生了过多特征。")
            x[:, column] = plane.reshape(-1)[source_indices]
            count += 1
        if count != feature_count or not np.isfinite(x).all():
            raise ValueError("模型特征提取无效。")
        yield output_indices, x, bottom / h


def predict_roi(rgb, roi, models, trainer, *, tile_rows=128, batch_size=65536, progress=None):
    if not isinstance(batch_size, int) or not 1024 <= batch_size <= 1000000:
        raise ValueError("每批像素数须在1024至1000000之间。")
    if not models:
        raise ValueError("未加载模型。")
    shape = rgb.shape[:2]
    outputs = {name: np.zeros(shape, dtype=bool) for name in models}
    flat = {name: mask.reshape(-1) for name, mask in outputs.items()}
    for indices, features, done in tile_feature_rows(rgb, roi, trainer, tile_rows=tile_rows):
        for start in range(0, len(indices), batch_size):
            stop = min(len(indices), start + batch_size)
            chunk = np.ascontiguousarray(features[start:stop], dtype=np.float32)
            selected = indices[start:stop]
            for name, model in models.items():
                _, prediction = model.predict(chunk)
                prediction = np.asarray(prediction).reshape(-1)
                if len(prediction) != len(selected) or not np.isin(prediction, (0, 1)).all():
                    raise ValueError(f"{name}模型返回非二元预测。")
                flat[name][selected] = prediction == 1
        if progress is not None:
            progress(float(done))
    # Outputs are independent. Neither head is subtracted from the other.
    return outputs


def remove_small_components(mask, minimum_area=0):
    mask = np.asarray(mask, dtype=bool)
    if not isinstance(minimum_area, int) or minimum_area < 0:
        raise ValueError("最小连通块面积须为非负整数。")
    if minimum_area <= 1 or not mask.any():
        return mask.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimum_area
    return keep[labels]


def overlay(rgb, mask, color, alpha=.48):
    result = rgb.copy()
    result[mask] = np.rint(result[mask] * (1 - alpha) + np.asarray(color, float) * alpha).astype(np.uint8)
    return result


def predict_one(path, destination, models, trainer, preannotate, *, tile_rows=128, batch_size=65536, min_area=0):
    started = time.perf_counter()
    path, destination = Path(path).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError("单图输出目录已存在，请使用新的输出目录以保留结果。")
    rgb, dimensions = load_working_rgb(path)
    proposed = preannotate.propose(rgb, sensitivity=50)
    roi = np.asarray(proposed["leaf_mask"], dtype=bool)
    if roi.shape != rgb.shape[:2]:
        raise ValueError("叶片范围尺寸错误。")
    raw = predict_roi(rgb, roi, models, trainer, tile_rows=tile_rows, batch_size=batch_size)
    masks = {head: remove_small_components(mask, min_area) for head, mask in raw.items()}
    destination.mkdir(parents=True)
    Image.fromarray(roi.astype(np.uint8) * 255, "L").save(destination / "leaf_mask.png")
    heads = {}
    for head, mask in masks.items():
        Image.fromarray(mask.astype(np.uint8) * 255, "L").save(destination / f"{head}_mask.png")
        color = (245, 66, 45) if head == "lesion" else (188, 65, 235)
        Image.fromarray(overlay(rgb, mask, color), "RGB").save(destination / f"{head}_overlay.jpg", quality=94, subsampling=0)
        heads[head] = dict(raw_positive_pixels=int(raw[head].sum()), positive_pixels=int(mask.sum()),
                           removed_small_component_pixels=int(raw[head].sum() - mask.sum()),
                           positive_fraction_of_leaf=float(mask.sum() / roi.sum()) if roi.any() else None,
                           mask=f"{head}_mask.png", overlay=f"{head}_overlay.jpg")
    warnings = []
    if not roi.any():
        warnings.append("未找到叶片范围，输出为空；不能解读为没有病斑。")
    report = dict(schema="tobacco-trained-candidate-prediction-v1", source_path=str(path),
                  source_sha256=sha256_file(path), working_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                  dimensions=dimensions, candidate_only=True, human_reviewed=False,
                  leaf_pixels=int(roi.sum()), roi_algorithm=proposed.get("algorithm_version"),
                  roi_policy="Only preannotate.propose leaf_mask is used; its lesion/glare proposals are ignored.",
                  heads=heads, lesion_glare_overlap_pixels=int((masks["lesion"] & masks["glare"]).sum()) if "lesion" in masks and "glare" in masks else None,
                  mask_values={"0": "negative", "255": "positive"}, glare_subtracted_from_lesion=False,
                  postprocess=dict(minimum_component_area=min_area, opening=False, closing=False, hole_filling=False),
                  inference=dict(tile_rows=tile_rows, halo=HALO, pixel_batch_size=batch_size),
                  elapsed_seconds=round(time.perf_counter() - started, 3), warnings=warnings,
                  limitations=["模型候选不是人工真值；须检查绒毛、叶脉、病斑中心及反光。",
                               "面积单位为工作图像素；未标定实际面积，不能由此宣称枯斑抑制率准确率。",
                               "mask与叠加图采用EXIF转正后最长边2048的工作坐标，不是原始大图坐标。"])
    (destination / "prediction.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def collect_images(image=None, folder=None, recursive=False, output_root=None):
    if image is not None:
        path = Path(image).expanduser().resolve()
        if not path.is_file():
            raise ValueError("找不到输入照片。")
        return [path]
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError("找不到输入照片文件夹。")
    output_root = Path(output_root).resolve()
    if output_root == folder:
        raise ValueError("输出目录请与原始照片文件夹分开。")
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    paths = sorted((p.resolve() for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED), key=str)
    if output_root.is_relative_to(folder):
        paths = [p for p in paths if not p.is_relative_to(output_root)]
    if not paths:
        raise ValueError("没有找到支持的照片。")
    return paths


def export_efficacy(path, destination, *, swap_ck=False, model_provenance=None):
    """Build one portable GUI review session in original-image coordinates.

    The learned lesion mask is an explicit override. The independently learned
    glare mask stays in the prediction folder; this unchanged GUI continues to
    calculate its own advisory glare mask, and never subtracts either mask.
    """
    src = Path(__file__).resolve().parent.parent / "src"
    if not (src / "leaf_analysis.py").is_file() or not (src / "export_results.py").is_file():
        raise ValueError("--export-efficacy 需要同级 ../src 软件源码目录。")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from leaf_analysis import AnalysisSettings, analyze, load_rgb
    from export_results import export_batch
    rgb = load_rgb(path)
    h, w = rgb.shape[:2]
    masks = {}
    for head in ("leaf", "lesion"):
        with Image.open(Path(destination) / f"{head}_mask.png") as image:
            masks[head] = np.asarray(image.resize((w, h), Image.Resampling.NEAREST)) > 0
    side = "left" if swap_ck else "right"
    settings = AnalysisSettings()
    result = analyze(rgb, settings, ck_side=side, leaf_override=masks["leaf"],
                     lesion_override=masks["lesion"], midrib_mode="smooth")
    result.warnings[0:0] = ["病斑来自用户显式选择的训练模型候选，须人工复核；反光提示仍使用桌面版内置算法。",
                            "模型在最长边2048工作图推理，病斑和叶片掩膜以最近邻映射到原图坐标；不增加原始识别细节。"]
    record = dict(path=str(path), rgb=rgb, result=result, settings=settings, reviewed=False,
                  ck_side=side, leaf_override=masks["leaf"], lesion_override=masks["lesion"])
    export = export_batch([record], Path(destination) / "review")
    session = Path(export) / "session.json"
    data = json.loads(session.read_text(encoding="utf-8"))
    data["trained_model_provenance"] = model_provenance or {}
    data["trained_model_glare_policy"] = "Learned glare is saved separately with prediction.json; GUI review uses its built-in glare advisory algorithm. No automatic subtraction."
    session.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return str(session)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--folder")
    parser.add_argument("--out", required=True, help="写入新时间子目录，不覆盖旧结果或原图")
    parser.add_argument("--head", choices=("lesion", "both"), default="both")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--tile-rows", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--min-area", type=int, default=0, help="仅移除小连通块；默认0不做形态去噪")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--export-efficacy", action="store_true", help="每图输出一个可由现有桌面软件打开的复核工程和结果表；需病斑模型")
    parser.add_argument("--swap-ck", action="store_true", help="复核工程交换CK侧；默认叶尖向下时右CK、左处理")
    args = parser.parse_args(argv)
    model_dir, output_root = Path(args.model_dir).expanduser().resolve(), Path(args.out).expanduser().resolve()
    images = collect_images(args.image, args.folder, args.recursive, output_root)
    trainer, preannotate = load_support(model_dir)
    heads = ["lesion"] if args.head == "lesion" else ["lesion", "glare"]
    models, config, hashes = load_models(model_dir, trainer, heads)
    output = output_root / ("预测_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    results, failures = [], []
    started = time.perf_counter()
    for number, image in enumerate(images, 1):
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", image.stem).strip(". ")[:80] or "image"
        destination = output / f"{number:03d}_{name}"
        try:
            if not args.quiet:
                print(f"Predicting {number}/{len(images)}: {image.name}", flush=True)
            report = predict_one(image, destination, models, trainer, preannotate,
                                 tile_rows=args.tile_rows, batch_size=args.batch_size, min_area=args.min_area)
            item = dict(source=str(image), output=str(destination), elapsed_seconds=report["elapsed_seconds"], heads=report["heads"])
            if args.export_efficacy:
                if not report["leaf_pixels"]:
                    raise ValueError("未找到叶片范围，不能生成药效复核工程。")
                item["review_session"] = export_efficacy(image, destination, swap_ck=args.swap_ck,
                                                        model_provenance=dict(model_dir=str(model_dir), model_sha256=hashes,
                                                                              feature_version=config["version"], source_sha256=report["source_sha256"]))
            results.append(item)
        except Exception as exc:
            failures.append(dict(source=str(image), error=str(exc)))
            print(f"Prediction failed: {image.name}: {exc}", file=sys.stderr, flush=True)
    report = dict(schema="tobacco-trained-prediction-batch-v1", created_at=datetime.now(timezone.utc).isoformat(),
                  model_dir=str(model_dir), model_sha256=hashes, feature_version=config["version"],
                  models_loaded_once=True, requested_images=len(images), completed=len(results), failures=failures,
                  output=str(output), elapsed_seconds=round(time.perf_counter() - started, 3), results=results,
                  candidate_only=True, glare_subtracted_from_lesion=False)
    (output / "batch_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
