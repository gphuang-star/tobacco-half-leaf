"""Restore a local annotation ZIP/JSON into a NEW dataset directory."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np
from PIL import Image

ID = re.compile(r"[A-Za-z0-9_-]{1,100}\Z")
SHA = re.compile(r"[0-9a-fA-F]{64}\Z")
MAX_TOTAL = 4 * 1024 ** 3


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _inside(root, relative, directory):
    value = PurePosixPath(str(relative).replace("\\", "/"))
    if value.is_absolute() or ".." in value.parts or ":" in str(value):
        raise ValueError("工程含越界路径。")
    path = (root / Path(*value.parts)).resolve()
    if not path.is_relative_to((root / directory).resolve()):
        raise ValueError("工程路径不属于 " + directory)
    return path


def _validate(root):
    data = _json(root / "dataset.json")
    if data.get("schema") != "tobacco-training-dataset-v1" or not isinstance(data.get("images"), list):
        raise ValueError("ZIP 中没有兼容的数据集清单。")
    seen = set()
    data.setdefault("source_directory", "imported-project")
    for row in data["images"]:
        image_id = str(row.get("id", ""))
        if not ID.fullmatch(image_id) or image_id in seen or not SHA.fullmatch(str(row.get("sha256", ""))):
            raise ValueError("照片 ID 或 SHA256 无效/重复。")
        seen.add(image_id)
        source = _inside(root, row.get("image_path", f"images/{image_id}.jpg"), "images")
        with Image.open(source) as image:
            if image.size != (row.get("width"), row.get("height")) or max(image.size) > 8192:
                raise ValueError("工作图尺寸与清单不符。")
            thumb = image.convert("RGB")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if row.get("working_sha256") and row["working_sha256"] != digest:
            raise ValueError("工作图校验不符。")
        row["working_sha256"] = digest
        row["image_path"] = source.relative_to(root).as_posix()
        row.setdefault("leaf_group_suggestion", "leaf_" + row["sha256"][:12])
        row["thumbnail_path"] = f"thumbnails/{image_id}.jpg"
        (root / "thumbnails").mkdir(exist_ok=True)
        thumb.thumbnail((240, 240))
        thumb.save(root / row["thumbnail_path"], quality=80)
        ann = root / "annotations" / f"{image_id}.json"
        if ann.exists():
            metadata = _json(ann)
            if (metadata.get("image_id") != image_id or metadata.get("source_sha256") != row["sha256"]
                    or (metadata.get("width"), metadata.get("height")) != (row["width"], row["height"])):
                raise ValueError("工程标注身份或尺寸与照片不符。")
            if metadata.get("working_sha256") and metadata["working_sha256"] != digest:
                raise ValueError("标注所指工作图校验不符。")
            metadata["working_sha256"] = digest
            metadata.setdefault("mask_files", {})
            metadata["counts"] = {}
            for head in ("lesion", "glare"):
                relative = metadata["mask_files"].get(head, f"masks/{image_id}_{head}.png")
                path = _inside(root, relative, "masks")
                with Image.open(path) as mask:
                    arr = np.asarray(mask)
                    if mask.mode not in {"L", "P", "I", "I;16"} or arr.shape != (row["height"], row["width"]) or not np.isin(arr, (0, 1, 2)).all():
                        raise ValueError("工程标注须为匹配尺寸的0/1/2类别PNG。")
                metadata["mask_files"][head] = path.relative_to(root).as_posix()
                metadata["counts"][head] = {name: int((arr == value).sum()) for name, value in (("unknown", 0), ("absent", 1), ("present", 2))}
            ann.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "dataset.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _restore_zip(project, output):
    with zipfile.ZipFile(project) as archive:
        names = {x.filename for x in archive.infolist()}
        prefix = "dataset/" if "dataset/dataset.json" in names else ""
        if prefix + "dataset.json" not in names:
            raise ValueError("ZIP 中找不到 dataset/dataset.json 或 dataset.json。")
        total = 0
        for item in archive.infolist():
            if item.is_dir():
                continue
            # Reject traversal rather than silently extracting it elsewhere.
            raw = PurePosixPath(item.filename.replace("\\", "/"))
            if raw.is_absolute() or ".." in raw.parts or ":" in str(raw) or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("ZIP 包含越界路径或符号链接。")
            if not item.filename.startswith(prefix):
                continue
            relative = item.filename[len(prefix):]
            parts = PurePosixPath(relative).parts
            if relative != "dataset.json" and (len(parts) < 2 or parts[0] not in {"images", "thumbnails", "annotations", "masks", "preannotations"}):
                continue
            if Path(relative).suffix.lower() not in {".json", ".jpg", ".jpeg", ".png", ".webp"}:
                continue
            total += item.file_size
            if total > MAX_TOTAL or item.file_size > 512 * 1024 ** 2:
                raise ValueError("工程超过本入口支持的大小，请手工核对后使用数据集目录。")
            destination = (output / Path(*parts)).resolve()
            if not destination.is_relative_to(output):
                raise ValueError("ZIP 目标路径越界。")
            blob = archive.read(item)
            if destination.exists():
                if destination.read_bytes() != blob:
                    raise ValueError("ZIP 中存在同名但内容冲突的文件。")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(blob)
    return _validate(output)


def _decode(value):
    if not isinstance(value, str) or "," not in value or not value.startswith("data:image/"):
        raise ValueError("离线工程缺少图片数据。")
    return base64.b64decode(value.split(",", 1)[1], validate=True)


def _restore_json(project, output):
    data = _json(project)
    if data.get("schema") != "leaf-annotation-project-v1" or not isinstance(data.get("images"), list):
        raise ValueError("仅支持本标注工具导出的离线 JSON 工程。")
    rows, seen = [], set()
    for folder in ("images", "masks", "annotations"):
        (output / folder).mkdir(exist_ok=True)
    for item in data["images"]:
        image_id = str(item.get("image_id", ""))
        if not ID.fullmatch(image_id) or image_id in seen or not SHA.fullmatch(str(item.get("source_sha256", ""))):
            raise ValueError("离线工程照片 ID 或身份无效。")
        seen.add(image_id)
        image_blob = _decode(item.get("image_data_url"))
        with Image.open(io.BytesIO(image_blob)) as image:
            width, height = image.size
            if image.size != (item.get("width"), item.get("height")) or max(image.size) > 8192:
                raise ValueError("离线工程图片尺寸不符。")
            extension = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format)
            if extension is None:
                raise ValueError("离线工作图须为JPEG、PNG或WebP。")
            destination = output / "images" / (image_id + extension)
            destination.write_bytes(image_blob)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        metadata = dict(item.get("metadata") or {})
        metadata.update(image_id=image_id, source_sha256=item["source_sha256"], width=width, height=height,
                        working_sha256=digest, revision=int(item.get("revision", 1)), mask_files={})
        metadata.setdefault("reviewed", False)
        metadata.setdefault("label_source", "human_brush")
        counts = {}
        for head in ("lesion", "glare"):
            with Image.open(io.BytesIO(_decode(item.get(head + "_png")))) as image:
                arr = np.asarray(image)
                if arr.ndim == 3:
                    if not np.array_equal(arr[..., 0], arr[..., 1]) or not np.array_equal(arr[..., 0], arr[..., 2]):
                        raise ValueError("离线标注不是灰度类别掩膜。")
                    if arr.shape[2] == 4 and np.any(arr[..., 3] != 255):
                        raise ValueError("类别掩膜不能含透明像素。")
                    arr = arr[..., 0]
                if arr.shape != (height, width) or not np.isin(arr, (0, 1, 2)).all():
                    raise ValueError("离线掩膜尺寸或0/1/2类别值无效。")
                relative = f"masks/{image_id}_{head}.png"
                Image.fromarray(arr.astype(np.uint8)).save(output / relative)
            metadata["mask_files"][head] = relative
            counts[head] = {name: int((arr == value).sum()) for name, value in (("unknown", 0), ("absent", 1), ("present", 2))}
        metadata["counts"] = counts
        (output / "annotations" / f"{image_id}.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        rows.append(dict(id=image_id, image_id=image_id, filename=item.get("name", image_id + ".jpg"),
                         sha256=item["source_sha256"], source_sha256=item["source_sha256"], working_sha256=digest,
                         width=width, height=height, image_path=destination.relative_to(output).as_posix(), thumbnail_path=f"thumbnails/{image_id}.jpg"))
    manifest = dict(schema="tobacco-training-dataset-v1", dataset_id=data.get("dataset_id"),
                    dataset_name=data.get("dataset_name", "imported-project"), source_directory="imported-offline-project",
                    images=rows, label_schema={"layers": ["lesion", "glare"], "values": {"0": "unknown", "1": "absent", "2": "present"}, "overlap_allowed": True})
    (output / "dataset.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return _validate(output)


def restore(project, output):
    project, output = Path(project).expanduser().resolve(), Path(output).expanduser().resolve()
    if output.exists():
        raise ValueError("导入目标已存在，请指定新的数据集目录，以免覆盖原标注。")
    if not project.is_file():
        raise ValueError("找不到工程文件。")
    if project.suffix.lower() not in {".zip", ".json"}:
        raise ValueError("工程须为 ZIP 或 JSON。")
    output.mkdir(parents=True)
    data = _restore_zip(project, output) if project.suffix.lower() == ".zip" else _restore_json(project, output)
    return dict(dataset=str(output), image_count=len(data["images"]), original_project_unchanged=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("output")
    args = parser.parse_args(argv)
    print(json.dumps(restore(args.project, args.output), ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
