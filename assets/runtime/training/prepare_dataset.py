"""Prepare EXIF-oriented working images without changing experimental originals."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps


SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(source, output, max_side=2048, recursive=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir():
        raise ValueError("找不到原始照片文件夹。")
    if output == source or source.is_relative_to(output):
        raise ValueError("数据集输出请与原始照片目录分开，不能使用原图目录或其父目录。")
    if max_side < 128 or max_side > 8192:
        raise ValueError("工作图最长边须在128至8192之间。")
    previous = output / "dataset.json"
    if previous.exists():
        existing = json.loads(previous.read_text(encoding="utf-8"))
        if existing.get("source_directory") != str(source) or existing.get("max_side") != max_side:
            raise ValueError("此目录已有其他数据集，请另选输出目录，以保留标注。")
        return existing
    for name in ("images", "thumbnails", "annotations", "masks"):
        (output / name).mkdir(parents=True, exist_ok=True)
    images, errors = [], []
    iterator = source.rglob("*") if recursive else source.iterdir()
    candidates = sorted((p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED
                         and not p.resolve().is_relative_to(output)), key=lambda p: str(p.relative_to(source)).casefold())
    if not candidates:
        raise ValueError("文件夹中没有支持的照片。")
    for index, path in enumerate(candidates, 1):
        try:
            digest = sha256_file(path)
            image_id = f"img_{index:04d}_{digest[:12]}"
            with Image.open(path) as original:
                original_size = original.size
                orientation = int(original.getexif().get(274, 1))
                oriented = ImageOps.exif_transpose(original).convert("RGB")
            oriented_size = oriented.size
            oriented.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            target = output / "images" / f"{image_id}.jpg"
            oriented.save(target, "JPEG", quality=96, subsampling=0)
            thumb = oriented.copy()
            thumb.thumbnail((240, 240), Image.Resampling.LANCZOS)
            thumb.save(output / "thumbnails" / f"{image_id}.jpg", "JPEG", quality=80)
            images.append(dict(id=image_id, image_id=image_id, filename=path.name,
                               relative_source_path=path.relative_to(source).as_posix(),
                               source_path=str(path), sha256=digest, source_sha256=digest,
                               working_sha256=sha256_file(target), width=oriented.width, height=oriented.height,
                               original_width=original_size[0], original_height=original_size[1],
                               oriented_width=oriented_size[0], oriented_height=oriented_size[1],
                               exif_orientation=orientation, image_path=f"images/{image_id}.jpg",
                               thumbnail_path=f"thumbnails/{image_id}.jpg",
                               leaf_group_suggestion=f"leaf_{digest[:12]}",
                               batch_id=path.parent.name))
            print(f"Prepared {index}/{len(candidates)}", flush=True)
        except Exception as exc:
            errors.append(dict(filename=path.name, error=str(exc)))
    if not images:
        raise ValueError("照片读取失败，没有生成工作图。")
    dataset_id = hashlib.sha256("\n".join(i["sha256"] for i in images).encode()).hexdigest()[:24]
    manifest = dict(schema="tobacco-training-dataset-v1", dataset_id=dataset_id,
                    dataset_name=source.name, source_directory=str(source), max_side=max_side,
                    created_at=datetime.now(timezone.utc).isoformat(),
                    coordinate_system="EXIF-transposed working image, x right, y down",
                    label_schema={"layers": ["lesion", "glare"], "values": {"0": "unknown", "1": "absent", "2": "present"},
                                  "unpainted_is_unknown": True, "overlap_allowed": True},
                    grouping_note="默认组仅识别原文件完全相同的照片；同一叶片连拍需在页面改为同一叶片组。",
                    images=images, errors=errors)
    previous.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--max-side", type=int, default=2048)
    parser.add_argument("--recursive", action="store_true", help="包括子文件夹；默认只选根目录照片")
    args = parser.parse_args()
    data = prepare(args.source, args.output, args.max_side, args.recursive)
    print(json.dumps(dict(images=len(data["images"]), errors=len(data["errors"]), dataset_id=data["dataset_id"])))
