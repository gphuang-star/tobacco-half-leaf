"""Local CPU trial models from reviewed, independent human pixel labels.

Masks use 0=unknown, 1=absent, 2=present. The two heads are independent;
glare may overlap lesions and never supplies a lesion target by inference.
No auto segmentation, purple removal or unpainted background is ground truth.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import threading
import time
from datetime import datetime, timedelta, timezone
import uuid

import cv2
import numpy as np
from PIL import Image


HEADS = ("lesion", "glare")
FEATURE_VERSION = "rgb-lab-hsv-local-v1"
FEATURE_NAMES = ["r", "g", "b", "lab_l", "lab_a", "lab_b", "hue", "saturation", "value",
                 "gray", "excess_green", "gray_blur_2", "gray_blur_6", "a_blur_2", "a_blur_6",
                 "b_blur_2", "b_blur_6", "gray_std_2", "gray_std_6", "gray_gradient"]
_TRAIN_LOCK = threading.Lock()
_ID = re.compile(r"[A-Za-z0-9_-]{1,160}\Z")
_HASH = re.compile(r"[0-9a-fA-F]{64}\Z")


class InsufficientLabelsError(ValueError):
    """At least one independent head needs both human positive/negative labels."""


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _inside(root, relative, directory):
    path = (root / str(relative)).resolve()
    if not path.is_relative_to((root / directory).resolve()):
        raise ValueError(f"{directory} 文件路径越界。")
    return path


def _mask_paths(root, image_id, annotation):
    mapping = annotation.get("mask_files", {})
    if not isinstance(mapping, dict):
        raise ValueError("mask_files 必须为对象。")
    paths = {}
    for head in HEADS:
        relative = mapping.get(head, f"masks/{image_id}_{head}.png")
        path = _inside(root, relative, "masks")
        if path.suffix.lower() != ".png":
            raise ValueError("训练掩膜必须是 PNG。")
        paths[head] = path
    return paths


def _load_mask(path, shape):
    if not path.exists():
        return np.zeros(shape, np.uint8)
    with Image.open(path) as image:
        # A palette PNG stores class indices correctly. Do not convert its
        # palette colours to luminance; arbitrary RGB masks are not class IDs.
        if image.mode not in {"L", "P", "I", "I;16"}:
            raise ValueError("训练掩膜须为单通道 0/1/2 类别 PNG。")
        array = np.array(image)
    if array.shape != shape:
        raise ValueError("训练掩膜尺寸与工作图不一致。")
    if not np.isin(array, (0, 1, 2)).all():
        raise ValueError("训练掩膜只允许 0未知、1否、2是。")
    return array.astype(np.uint8, copy=False)


def _reviewed_label_origin(annotation):
    """Retain machine-assistance provenance without accepting raw proposals."""
    manual = {"human_brush", "human_manual", "manual", "human"}
    sources = []
    for key in ("label_source", "annotation_source"):
        if key in annotation:
            source = str(annotation[key]).lower()
            if source not in manual | {"human_assisted"}:
                raise ValueError("自动预标或一键去紫不能作为人工训练真值。")
            sources.append(source)
    if annotation.get("auto_generated") is True or annotation.get("automatic_labels") is True:
        raise ValueError("自动生成的标签不能作为人工训练真值。")
    if "human_assisted" not in sources:
        return (sources[0] if sources else "legacy_unspecified"), None
    provenance = annotation.get("preannotation")
    if not isinstance(provenance, dict):
        raise ValueError("辅助预标注缺少人工采用来源记录。")
    version = provenance.get("algorithm_version")
    if not isinstance(version, str) or not version.strip() or len(version) > 160:
        raise ValueError("辅助预标注缺少有效算法版本。")
    sensitivity = provenance.get("sensitivity")
    if (not isinstance(sensitivity, (int, float)) or isinstance(sensitivity, bool)
            or not math.isfinite(sensitivity) or not 0 <= sensitivity <= 100):
        raise ValueError("辅助预标注灵敏度来源无效。")
    accepted_at = provenance.get("accepted_at")
    try:
        if not isinstance(accepted_at, str):
            raise ValueError()
        accepted = datetime.fromisoformat(accepted_at.replace("Z", "+00:00"))
        if accepted.tzinfo is None or accepted.utcoffset() is None:
            raise ValueError()
    except (ValueError, TypeError):
        raise ValueError("辅助预标注缺少带时区的人工采用时间。") from None
    return "human_assisted", copy.deepcopy(provenance)


def _record_snapshot(root, row):
    image_id = str(row.get("id", row.get("image_id", "")))
    if not _ID.fullmatch(image_id):
        raise ValueError("照片 ID 无效。")
    annotation_path = root / "annotations" / f"{image_id}.json"
    if not annotation_path.exists():
        return None, "unannotated"
    annotation = _json(annotation_path)
    if annotation.get("reviewed") is not True:
        return None, "not_reviewed"
    source_hash = str(row.get("sha256", row.get("source_sha256", "")))
    if not _HASH.fullmatch(source_hash) or str(annotation.get("source_sha256", "")).lower() != source_hash.lower():
        raise ValueError("标注的原图 SHA256 身份不匹配。")
    if annotation.get("image_id") != image_id:
        raise ValueError("标注 image_id 与照片不一致。")
    width, height = row.get("width"), row.get("height")
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in (width, height)):
        raise ValueError("工作图尺寸无效。")
    if annotation.get("width") != width or annotation.get("height") != height:
        raise ValueError("标注尺寸与数据集工作尺寸不一致。")
    group = str(annotation.get("leaf_group_id", "")).strip()
    if not group or len(group) > 160:
        raise ValueError("已核对标注缺少有效的物理叶片组编号。")
    label_source, preannotation = _reviewed_label_origin(annotation)
    image_path = root / "images" / f"{image_id}.jpg"
    if not image_path.exists():
        image_path = _inside(root, row.get("image_path", f"images/{row.get('filename', '')}"), "images")
    if not image_path.is_file():
        raise ValueError("找不到已核对照片的工作图。")
    with Image.open(image_path) as image:
        if image.size != (width, height):
            raise ValueError("实际工作图尺寸与标注不一致。")
    working_hash = _sha(image_path)
    if row.get("working_sha256") and str(row["working_sha256"]).lower() != working_hash:
        raise ValueError("工作 JPEG 校验失败，像素可能在标注后变化。")
    if annotation.get("working_sha256") and str(annotation["working_sha256"]).lower() != working_hash:
        raise ValueError("标注所指工作 JPEG 的 SHA256 不匹配。")
    paths = _mask_paths(root, image_id, annotation)
    counts, hashes = {}, {}
    for head, path in paths.items():
        array = _load_mask(path, (height, width))
        counts[head] = {"unknown": int((array == 0).sum()), "absent": int((array == 1).sum()),
                        "present": int((array == 2).sum())}
        hashes[head] = _sha(path) if path.exists() else None
    if not any(counts[head]["absent"] + counts[head]["present"] for head in HEADS):
        return None, "all_unknown"
    return dict(id=image_id, filename=row.get("filename", image_path.name), source_sha256=source_hash,
                working_sha256=working_hash, width=width, height=height, group=group, declared_group=group,
                image_path=image_path, annotation_path=annotation_path,
                annotation_sha256=_sha(annotation_path), revision=annotation.get("revision"),
                mask_paths=paths, mask_sha256=hashes, counts=counts,
                label_source=label_source, preannotation=preannotation), None


def _scan(root):
    root = Path(root).expanduser().resolve()
    manifest_path = root / "dataset.json"
    if not manifest_path.is_file():
        raise ValueError("找不到 dataset.json，请先准备标注数据集。")
    manifest = _json(manifest_path)
    if not isinstance(manifest.get("images"), list):
        raise ValueError("dataset.json 缺少 images 列表。")
    accepted, skipped, seen = [], [], set()
    for row in manifest["images"]:
        image_id = str(row.get("id", row.get("image_id", ""))) if isinstance(row, dict) else ""
        if image_id in seen:
            raise ValueError("dataset.json 出现重复照片 ID。")
        seen.add(image_id)
        try:
            if not isinstance(row, dict):
                raise ValueError("照片条目无效。")
            record, reason = _record_snapshot(root, row)
            if record is not None:
                accepted.append(record)
            else:
                skipped.append(dict(image_id=image_id, reason=reason))
        except (ValueError, OSError, TypeError, json.JSONDecodeError) as exc:
            skipped.append(dict(image_id=image_id, reason="invalid_annotation", message=str(exc)))
    # An exact original-file duplicate cannot become independent simply by
    # giving its copy a new group name. Merge connected declared groups sharing
    # a source hash before any split; preserve the declaration in provenance.
    parents = {record["group"]: record["group"] for record in accepted}
    def find(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group
    hashes = {}
    for record in accepted:
        digest = record["source_sha256"].lower()
        if digest in hashes:
            first, second = find(hashes[digest]), find(record["group"])
            canonical = min(first, second)
            parents[first] = canonical
            parents[second] = canonical
        else:
            hashes[digest] = record["group"]
    for record in accepted:
        record["group"] = find(record["group"])
    return root, manifest, accepted, skipped


def _summary(manifest, records, skipped):
    heads = {}
    for head in HEADS:
        absent = sum(record["counts"][head]["absent"] for record in records)
        present = sum(record["counts"][head]["present"] for record in records)
        heads[head] = dict(absent=absent, present=present, known=absent + present,
                           ready=bool(absent and present),
                           reason=None if absent and present else "需要同时标出‘是’和‘否’，未涂区域不算否。")
    groups = sorted({record["group"] for record in records})
    return dict(total_images=len(manifest["images"]), reviewed_valid_images=len(records), groups=groups,
                group_count=len(groups), independent_validation_possible=len(groups) >= 2,
                duplicate_source_group_merges=[dict(image_id=r["id"], declared_group=r["declared_group"], effective_group=r["group"])
                                               for r in records if r["declared_group"] != r["group"]],
                ready=any(heads[head]["ready"] for head in HEADS), heads=heads, skipped=skipped,
                label_values={"0": "unknown", "1": "absent", "2": "present"}, overlap_allowed=True,
                note="两个分类头分别使用人工已知像素。物理叶片连拍必须同组；像素验证不代表整叶面积或枯斑抑制率精度。")


def inspect_dataset(dataset_root):
    """Read-only readiness and rejection reasons; does not create fake labels."""
    _, manifest, records, skipped = _scan(dataset_root)
    return _summary(manifest, records, skipped)


readiness = inspect_dataset


def _feature_planes(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("特征提取需要 uint8 RGB 工作图。")
    rgb_float = rgb.astype(np.float32) / 255
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] /= 255
    lab[..., 1:] = (lab[..., 1:] - 128) / 127
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] /= 179
    hsv[..., 1:] /= 255
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    for array in (rgb_float, lab, hsv):
        for channel in range(3):
            yield array[..., channel]
    yield gray
    yield 2 * rgb_float[..., 1] - rgb_float[..., 0] - rgb_float[..., 2]
    for plane in (gray, lab[..., 1], lab[..., 2]):
        for sigma in (2, 6):
            yield cv2.GaussianBlur(plane, (0, 0), sigma)
    square = gray * gray
    for sigma in (2, 6):
        mean = cv2.GaussianBlur(gray, (0, 0), sigma)
        yield np.sqrt(np.maximum(cv2.GaussianBlur(square, (0, 0), sigma) - mean * mean, 0))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    yield cv2.magnitude(gx, gy) / 4


def extract_features(rgb, pixel_indices=None):
    """Return selected flat-pixel features without allocating a full H×W×20 cube."""
    height, width = np.asarray(rgb).shape[:2]
    indices = np.arange(height * width, dtype=np.int64) if pixel_indices is None else np.asarray(pixel_indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or (indices.size and (indices.min() < 0 or indices.max() >= height * width)):
        raise ValueError("像素索引超出工作图。")
    result = np.empty((len(indices), len(FEATURE_NAMES)), np.float32)
    for column, plane in enumerate(_feature_planes(rgb)):
        result[:, column] = plane.reshape(-1)[indices]
    return result


def _group_split(records, seed, validation_fraction):
    groups = sorted({record["group"] for record in records})
    if len(groups) < 2:
        return groups, [], "只有一个物理叶片组，仅作试训，没有独立验证。"
    rng = np.random.default_rng(seed)
    count = max(1, min(len(groups) - 1, round(len(groups) * validation_fraction)))
    if math.comb(len(groups), count) <= 512:
        candidates = list(itertools.combinations(groups, count))
        rng.shuffle(candidates)
    else:
        candidates = [tuple(sorted(rng.choice(groups, count, replace=False).tolist())) for _ in range(512)]
    def score(heldout):
        heldout = set(heldout)
        trainable, evaluable = 0, 0
        for head in HEADS:
            totals = [[0, 0], [0, 0]]
            for record in records:
                bucket = totals[int(record["group"] in heldout)]
                bucket[0] += record["counts"][head]["absent"]
                bucket[1] += record["counts"][head]["present"]
            trainable += bool(totals[0][0] and totals[0][1])
            evaluable += bool(totals[0][0] and totals[0][1] and totals[1][0] and totals[1][1])
        return trainable, evaluable
    best = max(candidates, key=score)
    if score(best)[0] == 0:
        return groups, [], "无法在保留独立叶片组的同时获得正负训练样本，仅作全组试训，没有独立验证。"
    return [group for group in groups if group not in best], sorted(best), None


def _assert_snapshot(record):
    if _sha(record["annotation_path"]) != record["annotation_sha256"] or _sha(record["image_path"]) != record["working_sha256"]:
        raise ValueError("工作图或标注在训练期间变化，请保存完成后重新训练。")
    for head, path in record["mask_paths"].items():
        actual = _sha(path) if path.exists() else None
        if actual != record["mask_sha256"][head]:
            raise ValueError("标注掩膜在训练期间变化，请保存完成后重新训练。")


def _sample_xy(records, head, seed, per_image, limit, balanced, progress=None):
    rng = np.random.default_rng(seed)
    features, targets, image_counts = [], [], {}
    for index, record in enumerate(records):
        _assert_snapshot(record)
        mask = _load_mask(record["mask_paths"][head], (record["height"], record["width"])).reshape(-1)
        if balanced:
            selections = []
            for value in (1, 2):
                candidates = np.flatnonzero(mask == value)
                count = min(len(candidates), max(1, per_image // 2))
                if count:
                    selections.append(rng.choice(candidates, count, replace=False))
            selected = np.concatenate(selections) if selections else np.empty(0, np.int64)
        else:
            candidates = np.flatnonzero(mask > 0)
            selected = rng.choice(candidates, min(len(candidates), per_image), replace=False)
        if selected.size:
            with Image.open(record["image_path"]) as image:
                rgb = np.array(image.convert("RGB"))
            features.append(extract_features(rgb, selected))
            targets.append(mask[selected].astype(np.int32) - 1)
            image_counts[record["id"]] = int(len(selected))
        if progress is not None:
            progress(index + 1, len(records))
    if not features:
        return np.empty((0, len(FEATURE_NAMES)), np.float32), np.empty(0, np.int32), image_counts
    x, y = np.concatenate(features), np.concatenate(targets)
    if balanced:
        absent, present = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        count = min(len(absent), len(present), limit // 2)
        if not count:
            return np.empty((0, len(FEATURE_NAMES)), np.float32), np.empty(0, np.int32), image_counts
        keep = np.concatenate([rng.choice(absent, count, replace=False), rng.choice(present, count, replace=False)])
    else:
        keep = rng.choice(len(y), min(len(y), limit), replace=False)
    rng.shuffle(keep)
    return np.ascontiguousarray(x[keep], np.float32), np.ascontiguousarray(y[keep], np.int32), image_counts


def classification_metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tp = int(((actual == 1) & (predicted == 1)).sum())
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    return dict(confusion={"tn": tn, "fp": fp, "fn": fn, "tp": tp}, confusion_matrix=[[tn, fp], [fn, tp]],
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn), iou=ratio(tp, tp + fp + fn),
                accuracy=ratio(tp + tn, len(actual)), sample_count=int(len(actual)),
                evaluated_target="sampled_known_human_pixels_only")


def _save_model(model, path):
    # OpenCV's filename I/O has inconsistent Windows Unicode support. Serialize
    # through memory and use Python for the actual Chinese-path file access.
    storage = cv2.FileStorage("model.xml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY | cv2.FILE_STORAGE_FORMAT_XML)
    model.write(storage, "opencv_ml_rtrees")
    Path(path).write_text(storage.releaseAndGetString(), encoding="utf-8")


def _load_model(path):
    storage = cv2.FileStorage(Path(path).read_text(encoding="utf-8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    model = cv2.ml.RTrees_create()
    model.read(storage.getNode("opencv_ml_rtrees"))
    storage.release()
    if not model.isTrained():
        raise ValueError("随机森林模型未训练或文件无效。")
    return model


def train_dataset(dataset_root, output_root, progress=None, *, seed=20261119,
                  max_samples_per_image=8000, max_samples_per_head=200000,
                  validation_fraction=.2, trees=80, max_depth=14):
    """Train separate CPU RTrees heads and return an auditable trial report.

    progress receives a dict containing progress in [0,1], stage and message.
    No feature or target is generated from automatic segmentation. Unknown
    pixels are excluded independently for each head, including reflected areas
    whose lesion status the operator deliberately left unknown.
    """
    if not 2 <= int(max_samples_per_image) <= 500000 or not 4 <= int(max_samples_per_head) <= 2000000:
        raise ValueError("每图采样上限至少2、每头总采样上限至少4，且须为合理整数。")
    if not 0 < validation_fraction < 1 or not 1 <= int(trees) <= 500 or not 1 <= int(max_depth) <= 40:
        raise ValueError("训练参数无效。")
    def emit(value, stage, message, **details):
        if progress is not None:
            progress(dict(progress=float(value), stage=stage, message=message, **details))
    started = time.perf_counter()
    emit(0, "inspect", "正在核对人工标注身份、尺寸和提交版本…")
    root, manifest, records, skipped = _scan(dataset_root)
    summary = _summary(manifest, records, skipped)
    if not summary["ready"]:
        raise InsufficientLabelsError("人工标注不足：病斑或反光至少有一个头需要同时标出‘是’和‘否’，并勾选已核对。未知区域不算负样本。")
    train_groups, validation_groups, split_warning = _group_split(records, seed, validation_fraction)
    training = [record for record in records if record["group"] in train_groups]
    validation = [record for record in records if record["group"] in validation_groups]
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone(timedelta(hours=8)))
    version = "rtrees_" + now.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    output = output_root / version
    output.mkdir()
    feature_config = dict(version=FEATURE_VERSION, feature_names=FEATURE_NAMES, feature_count=len(FEATURE_NAMES),
                          image_input="EXIF-oriented working uint8 RGB", gaussian_sigmas=[2, 6],
                          color_spaces=["RGB/255", "OpenCV Lab L/255 a,b centered 128/127", "OpenCV HSV H/179 S,V/255"],
                          training_target="separate_binary_heads_0_absent_1_present", mask_values={"0": "unknown", "1": "absent", "2": "present"})
    (output / "feature_config.json").write_text(json.dumps(feature_config, ensure_ascii=False, indent=2), encoding="utf-8")
    report = dict(schema="tobacco-human-pixel-trial-v1", status="training", model_version=version,
                  created_at=now.isoformat(), output_dir=str(output), dataset_id=manifest.get("dataset_id"),
                  dataset_kind=manifest.get("dataset_kind", "user_annotation_dataset"),
                  model_type="OpenCV CPU RTrees independent lesion/glare pixel classifiers",
                  feature_version=FEATURE_VERSION, feature_count=len(FEATURE_NAMES), seed=int(seed),
                  parameters=dict(max_samples_per_image=int(max_samples_per_image), max_samples_per_head=int(max_samples_per_head),
                                  validation_fraction=validation_fraction, trees=int(trees), max_depth=int(max_depth),
                                  sampling="balanced_training_per_image_and_head; validation_uniform_known_pixels"),
                  train_groups=train_groups, heldout_groups=validation_groups,
                  validation_status="independent_leaf_groups" if validation_groups else "no_independent_validation",
                  independent_validation=bool(validation_groups), heads={}, readiness=summary,
                  limitations=["模型仅使用已核对的人工标注，未涂区域始终未知；病斑与反光允许重叠。",
                               "验证指标仅评价所采样的已知人工像素，不代表整叶病斑面积或枯斑抑制率准确率。",
                               "同一物理叶片的连拍必须同组；默认文件分组不能证明叶片独立。",
                               "这是本地传统像素分类试训基线，不能据训练完成宣称识别效果已提升。"],
                  inputs=[dict(image_id=r["id"], filename=r["filename"], source_sha256=r["source_sha256"],
                               working_sha256=r["working_sha256"], leaf_group_id=r["group"], declared_leaf_group_id=r["declared_group"], revision=r["revision"],
                               annotation_sha256=r["annotation_sha256"], mask_sha256=r["mask_sha256"],
                               label_source=r["label_source"], preannotation=r["preannotation"],
                               mask_files={h: p.relative_to(root).as_posix() for h, p in r["mask_paths"].items()}) for r in records])
    if any(record["label_source"] == "human_assisted" for record in records):
        report["limitations"].append("部分标签来自自动候选经人工审核采用，仍可能保留候选算法偏差；来源记录已保留，不能把自动候选自身当成独立验证真值。")
    if split_warning:
        report["limitations"].append(split_warning)
    trained = 0
    try:
        for number, head in enumerate(HEADS):
            base = .05 + number * .45
            head_report = dict(status="skipped", reason=None, model_file=None, metrics=None,
                               train_groups=train_groups, heldout_groups=validation_groups)
            report["heads"][head] = head_report
            train_counts = [sum(r["counts"][head][name] for r in training) for name in ("absent", "present")]
            if not all(train_counts):
                head_report["reason"] = "训练组中缺少该头的人工正样本或负样本。"
                continue
            train_limit = max_samples_per_head if not validation else max(2, int(max_samples_per_head * (1 - validation_fraction)))
            validation_limit = max_samples_per_head - train_limit if validation else 0
            emit(base, "sample", f"正在提取 {head} 的人工已知像素特征…", head=head)
            x, y, per_image_counts = _sample_xy(training, head, seed + number * 31, int(max_samples_per_image),
                                               int(train_limit), True,
                                               progress=lambda done, total: emit(base + .17 * done / max(total, 1), "features", f"提取 {head} 训练特征 {done}/{total}", head=head))
            if not len(y) or len(np.unique(y)) < 2:
                head_report["reason"] = "采样后缺少正负两类人工标签。"
                continue
            emit(base + .2, "fit", f"正在训练 {head} CPU 随机森林…", head=head)
            with _TRAIN_LOCK:
                cv2.setRNGSeed(int(seed + number) & 0x7fffffff)
                model = cv2.ml.RTrees_create()
                model.setMaxDepth(int(max_depth))
                model.setMinSampleCount(2)
                model.setRegressionAccuracy(0)
                model.setUseSurrogates(False)
                model.setMaxCategories(2)
                model.setCalculateVarImportance(True)
                model.setActiveVarCount(0)
                model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, int(trees), 0))
                if not model.train(x, cv2.ml.ROW_SAMPLE, y):
                    raise RuntimeError(f"{head} 模型训练未成功。")
            model_path = output / f"{head}_rtrees.xml"
            _save_model(model, model_path)
            head_report.update(status="trained", model_file=model_path.name, model_sha256=_sha(model_path),
                               training_samples=int(len(y)), training_class_counts={"absent": int((y == 0).sum()), "present": int((y == 1).sum())},
                               per_image_samples_before_global_balance=per_image_counts)
            trained += 1
            del x, y
            if validation:
                emit(base + .31, "validate", f"正在验证 {head} 的独立叶片组人工标注…", head=head)
                vx, vy, validation_image_counts = _sample_xy(validation, head, seed + 900 + number,
                                                            int(max_samples_per_image), int(validation_limit), False)
                if len(vy):
                    _, predictions = model.predict(vx)
                    head_report["metrics"] = classification_metrics(vy, predictions.reshape(-1).astype(np.int32))
                    head_report["validation_class_counts"] = {"absent": int((vy == 0).sum()), "present": int((vy == 1).sum())}
                    head_report["validation_per_image_samples_before_global_cap"] = validation_image_counts
                    head_report["validation_note"] = "仅独立叶片组中采样的已知人工标注像素；未知像素不计入。"
                else:
                    head_report["validation_note"] = "保留组未提供该头已知标签，不能计算该头验证指标。"
                del vx, vy
            else:
                head_report["validation_note"] = "没有独立叶片验证组，不报告训练集重用指标。"
        if not trained:
            raise InsufficientLabelsError("没有分类头获得同时包含正负标签的训练样本，请增加人工标注。")
        report.update(status="complete", trained_heads=trained, elapsed_seconds=round(time.perf_counter() - started, 3))
        report_path = output / "report.json"
        report["report_path"] = str(report_path)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        emit(1, "complete", "试训完成；请查看独立组验证范围和限制，不能据此宣称整叶测量精度提高。")
        return report
    except Exception as exc:
        report.update(status="failed", error=str(exc), elapsed_seconds=round(time.perf_counter() - started, 3))
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        raise


def predict_pixels(model_dir, head, rgb, pixel_indices=None):
    """Binary candidate predictions for selected pixels; never fills ground truth."""
    if head not in HEADS:
        raise ValueError("未知分类头。")
    model_dir = Path(model_dir)
    config = _json(model_dir / "feature_config.json")
    if config.get("version") != FEATURE_VERSION or config.get("feature_names") != FEATURE_NAMES:
        raise ValueError("不支持的模型特征配置。")
    model_path = model_dir / f"{head}_rtrees.xml"
    if not model_path.is_file():
        raise ValueError("该分类头未训练。")
    model = _load_model(model_path)
    _, predictions = model.predict(extract_features(rgb, pixel_indices))
    return predictions.reshape(-1).astype(np.uint8)
