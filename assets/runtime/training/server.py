"""Local-only annotation storage and supervised training service (no uploads)."""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import hashlib
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import traceback
from urllib.parse import urlparse, unquote
from urllib.parse import parse_qs
from urllib.request import urlopen
import webbrowser
import zipfile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
MAX_BODY = 64 * 1024 * 1024


def run_preannotation(rgb, sensitivity=50):
    try:
        from .preannotate import propose
    except ImportError:
        from preannotate import propose
    return propose(rgb, sensitivity=sensitivity)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".saving_", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def decode_mask(value, width, height):
    if not isinstance(value, str):
        raise ValueError("缺少标注掩膜。")
    raw = value.split(",", 1)[1] if value.startswith("data:image/png;base64,") else value
    try:
        data = base64.b64decode(raw, validate=True)
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != (width, height):
                raise ValueError("标注PNG尺寸与工作图不一致。")
            array = np.asarray(image)
            if array.ndim == 3:
                if array.shape[2] not in (3, 4) or not np.array_equal(array[..., 0], array[..., 1]) or not np.array_equal(array[..., 0], array[..., 2]):
                    raise ValueError("标注必须为0/1/2灰度值。")
                if array.shape[2] == 4 and np.any(array[..., 3] != 255):
                    raise ValueError("标注PNG不能使用透明像素。")
                array = array[..., 0]
            if array.ndim != 2 or not np.isin(array, [0, 1, 2]).all():
                raise ValueError("标注只允许0未知、1否、2是。")
            array = array.astype(np.uint8, copy=True)
    except (ValueError, OSError) as exc:
        raise ValueError(f"标注PNG无效：{exc}") from exc
    out = io.BytesIO()
    Image.fromarray(array, "L").save(out, "PNG")
    return array, out.getvalue()


class RevisionConflict(ValueError):
    def __init__(self, revision):
        self.revision = revision
        super().__init__("磁盘已有更新的标注，请重新加载此照片后再编辑。")


class AnnotationStore:
    def __init__(self, dataset_root):
        self.root = Path(dataset_root).resolve()
        self.dataset = json.loads((self.root / "dataset.json").read_text(encoding="utf-8"))
        self.images = {image["id"]: image for image in self.dataset["images"]}
        self.lock = threading.RLock()
        self.job_lock = threading.Lock()
        self.preannotation_lock = threading.Lock()
        self.preannotation_cache = OrderedDict()
        self.job = dict(status="idle", progress=0, message="先采用自动预标注，修正错漏并核对正常样本，再勾选已核对。", report=None)

    def image(self, image_id):
        if not ID_PATTERN.fullmatch(image_id) or image_id not in self.images:
            raise ValueError("照片不存在。")
        return self.images[image_id]

    def annotation(self, image_id):
        self.image(image_id)
        path = self.root / "annotations" / f"{image_id}.json"
        with self.lock:
            if not path.exists():
                return None
            metadata = json.loads(path.read_text(encoding="utf-8"))
            response = dict(revision=metadata["revision"], metadata=metadata)
            for layer in ("lesion", "glare"):
                mask_file = metadata.get("mask_files", {}).get(layer, f"masks/{image_id}_{layer}.png")
                mask_path = (self.root / mask_file).resolve()
                if not mask_path.is_relative_to((self.root / "masks").resolve()):
                    raise ValueError("标注文件路径无效。")
                response[f"{layer}_png"] = "data:image/png;base64," + base64.b64encode(mask_path.read_bytes()).decode("ascii")
            return response

    def preannotation(self, image_id, sensitivity=50):
        info = self.image(image_id)
        try:
            sensitivity = float(sensitivity)
        except (TypeError, ValueError) as exc:
            raise ValueError("预标注灵敏度须为0至100之间的数值。") from exc
        if not np.isfinite(sensitivity) or not 0 <= sensitivity <= 100:
            raise ValueError("预标注灵敏度须为0至100之间的数值。")
        source = self.root / info.get("image_path", f"images/{image_id}.jpg")
        working_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if info.get("working_sha256") and working_hash != info["working_sha256"]:
            raise ValueError("工作图已变化，请重新准备数据，不能使用错位预标注。")
        algorithm_file = ROOT / "preannotate.py"
        algorithm_hash = hashlib.sha256(algorithm_file.read_bytes()).hexdigest()[:16] if algorithm_file.exists() else "pending"
        key = (image_id, info["sha256"], working_hash, sensitivity, algorithm_hash)
        cache_name = f"{image_id}_{sensitivity:g}_{working_hash[:12]}_{algorithm_hash}.json"
        cache_path = self.root / "preannotations" / cache_name
        with self.preannotation_lock:
            if key in self.preannotation_cache:
                self.preannotation_cache.move_to_end(key)
                return self.preannotation_cache[key]
            if cache_path.exists():
                try:
                    saved = json.loads(cache_path.read_text(encoding="utf-8"))
                    if (saved["source_sha256"] == info["sha256"] and saved["working_sha256"] == working_hash
                            and saved["width"] == info["width"] and saved["height"] == info["height"]
                            and saved.get("candidate_only") is True):
                        self.preannotation_cache[key] = saved
                        while len(self.preannotation_cache) > 8:
                            self.preannotation_cache.popitem(last=False)
                        return saved
                except (ValueError, KeyError):
                    pass
            with Image.open(source) as image:
                rgb = np.asarray(image.convert("RGB"))
            if rgb.shape[:2] != (info["height"], info["width"]):
                raise ValueError("工作图尺寸与数据集不一致。")
            proposal = run_preannotation(rgb, sensitivity=sensitivity)
            masks = {}
            for layer in ("lesion", "glare", "normal", "leaf"):
                value = proposal.get(f"{layer}_mask")
                if value is None and layer == "normal":
                    value = np.zeros(rgb.shape[:2], dtype=bool)
                mask = np.asarray(value)
                if mask.shape != rgb.shape[:2] or not np.isin(mask, (0, 1)).all():
                    raise ValueError("预标注返回的范围或尺寸无效。")
                masks[layer] = mask.astype(bool)
            for layer in ("lesion", "glare", "normal"):
                masks[layer] &= masks["leaf"]
            masks["normal"] &= ~(masks["lesion"] | masks["glare"])
            response = dict(image_id=image_id, source_sha256=info["sha256"], working_sha256=working_hash,
                            width=info["width"], height=info["height"], sensitivity=sensitivity,
                            algorithm_version=str(proposal.get("algorithm_version", "adaptive-preannotation-v1")),
                            candidate_only=True, reviewed=False, metadata=proposal.get("metadata", {}))
            for layer, mask in masks.items():
                stream = io.BytesIO()
                Image.fromarray(mask.astype(np.uint8) * 2, "L").save(stream, "PNG")
                response[f"{layer}_png"] = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
            atomic_write(cache_path, json.dumps(response, ensure_ascii=False).encode("utf-8"))
            self.preannotation_cache[key] = response
            while len(self.preannotation_cache) > 8:
                self.preannotation_cache.popitem(last=False)
            return response

    def save(self, image_id, payload):
        info = self.image(image_id)
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("标注信息无效。")
        if metadata.get("image_id") != image_id or metadata.get("source_sha256") != info["sha256"]:
            raise ValueError("标注和原照片身份不一致，请重新加载。")
        if metadata.get("width") != info["width"] or metadata.get("height") != info["height"]:
            raise ValueError("标注尺寸与工作图不一致。")
        revision = payload.get("revision")
        if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1 or revision > 2**53 - 1:
            raise ValueError("标注版本无效。")
        group = str(metadata.get("leaf_group_id", info["leaf_group_suggestion"])).strip()
        if not group or len(group) > 160:
            raise ValueError("请填写有效的叶片组编号。")
        if not isinstance(metadata.get("reviewed", False), bool):
            raise ValueError("核对状态无效。")
        masks = {layer: decode_mask(payload.get(f"{layer}_png"), info["width"], info["height"]) for layer in ("lesion", "glare")}
        try:
            from .trainer import _reviewed_label_origin
        except ImportError:
            from trainer import _reviewed_label_origin
        origin, _ = _reviewed_label_origin(metadata)
        assisted = origin == "human_assisted"
        source_kind = "human_assisted" if assisted else "human_brush"
        provenance = metadata.get("preannotation")
        if assisted and (not isinstance(provenance, dict) or not str(provenance.get("algorithm_version", "")).strip()):
            raise ValueError("采用预标注时需要保留识别算法来源。")
        extra = {}
        if provenance is not None:
            if not isinstance(provenance, dict) or len(json.dumps(provenance, ensure_ascii=False).encode()) > 16384:
                raise ValueError("预标注来源信息无效。")
            if provenance.get("source_sha256", info["sha256"]) != info["sha256"]:
                raise ValueError("预标注与原图身份不一致。")
            if provenance.get("working_sha256", info.get("working_sha256")) != info.get("working_sha256"):
                raise ValueError("预标注与工作图身份不一致。")
            extra["preannotation"] = provenance
        for key in ("proposal_rejected_png", "proposal_adopted_png", "glare_rejected_png", "glare_adopted_png", "normal_adopted_png"):
            if key in metadata:
                array, png = decode_mask(metadata[key], info["width"], info["height"])
                if (array == 1).any():
                    raise ValueError("预标注来源范围只能使用0/2掩膜。")
                extra[key] = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        counts = {layer: {"unknown": int((a == 0).sum()), "absent": int((a == 1).sum()), "present": int((a == 2).sum())} for layer, (a, _) in masks.items()}
        with self.lock:
            old = self.annotation(image_id)
            if old is not None and revision <= old["revision"]:
                raise RevisionConflict(old["revision"])
            # Immutable revision files make the metadata replacement the single
            # commit point. A crash never pairs new masks with old metadata.
            mask_files = {}
            for layer, (_, png) in masks.items():
                relative = f"masks/{image_id}_r{revision}_{layer}.png"
                atomic_write(self.root / relative, png)
                mask_files[layer] = relative
                # Stable copies are convenient for third-party consumers;
                # trainer and service always follow the committed revision.
                atomic_write(self.root / "masks" / f"{image_id}_{layer}.png", png)
            saved = dict(schema="tobacco-pixel-annotation-v1", image_id=image_id,
                         source_sha256=info["sha256"], working_sha256=info.get("working_sha256"),
                         width=info["width"], height=info["height"], leaf_group_id=group,
                         reviewed=metadata.get("reviewed", False), revision=revision,
                         mask_files=mask_files, counts=counts, saved_at=utc_now(),
                         coordinate_system=self.dataset.get("coordinate_system"),
                         label_source="human_assisted" if assisted else "human_brush", annotation_source=source_kind, unpainted_is_unknown=True,
                         assisted_requires_review=assisted, **extra)
            atomic_write(self.root / "annotations" / f"{image_id}.json", json.dumps(saved, ensure_ascii=False, indent=2).encode("utf-8"))
        return dict(revision=revision, saved_at=saved["saved_at"], counts=counts)

    def image_list(self):
        images = []
        ordered = sorted(self.images.items(), key=lambda pair: (pair[1].get("recommended_order", 9999), pair[1]["filename"]))
        for image_id, info in ordered:
            annotation = self.annotation(image_id)
            metadata = annotation["metadata"] if annotation else {}
            images.append(dict(image_id=image_id, name=info["filename"], source_sha256=info["sha256"],
                               width=info["width"], height=info["height"], url=f"/api/image/{image_id}",
                               thumbnail_url=f"/api/thumbnail/{image_id}",
                               leaf_group_id=metadata.get("leaf_group_id", info["leaf_group_suggestion"]),
                               recommended=bool(info.get("recommended", False)),
                               annotation=None if annotation is None else dict(revision=metadata["revision"], reviewed=metadata["reviewed"])))
        return dict(dataset_id=self.dataset["dataset_id"], dataset_name=self.dataset["dataset_name"],
                    source_directory=self.dataset["source_directory"], storage_directory=str(self.root), images=images)

    def readiness(self):
        reviewed, labels = 0, {name: dict(present=0, absent=0) for name in ("lesion", "glare")}
        for image_id in self.images:
            path = self.root / "annotations" / f"{image_id}.json"
            if path.exists():
                with self.lock:
                    record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("reviewed"):
                    reviewed += 1
                    for layer in labels:
                        for kind in labels[layer]:
                            labels[layer][kind] += record.get("counts", {}).get(layer, {}).get(kind, 0)
        return dict(reviewed_images=reviewed, total_images=len(self.images), heads=labels,
                    can_train=any(x["present"] > 0 and x["absent"] > 0 for x in labels.values()))

    def status(self):
        with self.job_lock:
            result = dict(self.job)
        result["readiness"] = self.readiness()
        return result

    def train(self):
        ready = self.readiness()
        if not ready["can_train"]:
            raise ValueError("还不能训练：先采用本图预标注并修正错漏，核对绿色正常样本，勾选‘已核对标注’后保存。未核对候选不参与训练。")
        with self.job_lock:
            if self.job["status"] == "running":
                return dict(self.job)
            self.job = dict(status="running", progress=0, message="正在准备已核对标注…", report=None)

        def worker():
            try:
                try:
                    from .trainer import train_dataset
                except ImportError:
                    from trainer import train_dataset

                def progress(*args, **kwargs):
                    value, message = 0, "正在训练…"
                    if args and isinstance(args[0], dict):
                        update = args[0]
                        value, message = update.get("progress", 0), update.get("message", message)
                    else:
                        if args:
                            value = args[0]
                        if len(args) > 1:
                            message = args[1]
                        value, message = kwargs.get("progress", value), kwargs.get("message", message)
                    with self.job_lock:
                        self.job.update(progress=max(0., min(1., float(value))), message=str(message))

                # Snapshot committed files before training. Later edits cannot
                # silently change an in-progress fit or validation split.
                with self.lock:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1000000:06d}"
                    snapshot = self.root.parent / "training_runs" / stamp / "dataset"
                    snapshot.mkdir(parents=True)
                    atomic_write(snapshot / "dataset.json", (self.root / "dataset.json").read_bytes())
                    for image_id, info in self.images.items():
                        annotation = self.annotation(image_id)
                        if annotation is None or not annotation["metadata"].get("reviewed"):
                            continue
                        metadata = annotation["metadata"]
                        atomic_write(snapshot / "annotations" / f"{image_id}.json", json.dumps(metadata, ensure_ascii=False).encode())
                        image_path = self.root / info.get("image_path", f"images/{image_id}.jpg")
                        destination = snapshot / info.get("image_path", f"images/{image_id}.jpg")
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            os.link(image_path, destination)
                        except OSError:
                            atomic_write(destination, image_path.read_bytes())
                        for layer in ("lesion", "glare"):
                            relative = metadata["mask_files"][layer]
                            data = (self.root / relative).read_bytes()
                            atomic_write(snapshot / relative, data)
                            atomic_write(snapshot / "masks" / f"{image_id}_{layer}.png", data)
                report = train_dataset(snapshot, snapshot.parent / "model", progress=progress)
                with self.job_lock:
                    self.job = dict(status="complete", progress=1, message="试训完成。请查看独立验证结果，再决定是否采用模型。", report=report)
            except Exception as exc:
                with self.job_lock:
                    self.job = dict(status="error", progress=0, message=str(exc), report=None)
                traceback.print_exc()

        threading.Thread(target=worker, name="annotation-training", daemon=True).start()
        return self.status()

    def export(self):
        with self.lock:
            folder = self.root.parent / "exports"
            folder.mkdir(exist_ok=True)
            path = folder / ("标注工程_" + datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1000000:06d}.zip")
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                archive.write(self.root / "dataset.json", "dataset/dataset.json")
                for info in self.images.values():
                    relative = info.get("image_path", f"images/{info['id']}.jpg")
                    archive.write(self.root / relative, f"dataset/{relative}")
                    annotation = self.annotation(info["id"])
                    if annotation is not None:
                        archive.write(self.root / "annotations" / f"{info['id']}.json", f"dataset/annotations/{info['id']}.json")
                        for layer, relative_mask in annotation["metadata"]["mask_files"].items():
                            archive.write(self.root / relative_mask, f"dataset/{relative_mask}")
                            archive.write(self.root / relative_mask, f"dataset/masks/{info['id']}_{layer}.png")
            return path


class Handler(BaseHTTPRequestHandler):
    server_version = "LeafAnnotation/1.0"

    @property
    def store(self):
        return self.server.store

    def log_message(self, fmt, *args):
        if not args or "/api/training/status" not in str(args[0]):
            super().log_message(fmt, *args)

    def json_response(self, data, status=200):
        content = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def file_response(self, path, content_type, download=False):
        path = Path(path)
        if not path.is_file():
            return self.json_response(dict(error="文件不存在。"), 404)
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(path.stat().st_size))
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="leaf_annotations.zip"')
        self.end_headers()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                self.wfile.write(block)

    def allowed_host(self):
        expected = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        return self.headers.get("Host") in expected

    def do_GET(self):
        if not self.allowed_host():
            return self.json_response(dict(error="仅允许本机访问。"), 403)
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/api/images":
                return self.json_response(self.store.image_list())
            if path == "/api/training/status":
                return self.json_response(self.store.status())
            if path == "/api/training/report":
                report = self.store.status().get("report")
                return self.json_response(report if report is not None else dict(error="尚无训练报告。"), 200 if report is not None else 404)
            if path.startswith("/api/preannotation/"):
                query = parse_qs(urlparse(self.path).query, keep_blank_values=True)
                values = query.get("sensitivity", ["50"])
                if len(values) != 1:
                    raise ValueError("只允许一个预标注灵敏度。")
                return self.json_response(self.store.preannotation(path.rsplit("/", 1)[1], values[0]))
            if path.startswith("/api/annotations/"):
                result = self.store.annotation(path.rsplit("/", 1)[1])
                return self.json_response(result if result is not None else dict(error="尚未标注。"), 200 if result is not None else 404)
            if path.startswith(("/api/image/", "/api/thumbnail/")):
                info = self.store.image(path.rsplit("/", 1)[1])
                key = "thumbnail_path" if path.startswith("/api/thumbnail/") else "image_path"
                return self.file_response(self.store.root / info[key], "image/jpeg")
            if path == "/api/export.zip":
                return self.file_response(self.store.export(), "application/zip", download=True)
            relative = "index.html" if path == "/" else path.lstrip("/")
            requested = (ROOT / "web" / relative).resolve()
            if not requested.is_relative_to((ROOT / "web").resolve()):
                return self.json_response(dict(error="路径无效。"), 403)
            types = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
            if requested.suffix not in types:
                return self.json_response(dict(error="文件不存在。"), 404)
            return self.file_response(requested, types[requested.suffix])
        except ValueError as exc:
            return self.json_response(dict(error=str(exc)), 400)
        except Exception as exc:
            traceback.print_exc()
            return self.json_response(dict(error=str(exc)), 500)

    def do_POST(self):
        if not self.allowed_host():
            return self.json_response(dict(error="仅允许本机访问。"), 403)
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}:
            return self.json_response(dict(error="请从本机标注页面操作。"), 403)
        if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
            return self.json_response(dict(error="请求须使用JSON。"), 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                return self.json_response(dict(error="请求大小无效。"), 413)
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("请求内容无效。")
            path = unquote(urlparse(self.path).path)
            if path.startswith("/api/annotations/"):
                return self.json_response(self.store.save(path.rsplit("/", 1)[1], payload))
            if path == "/api/train":
                return self.json_response(self.store.train(), 202)
            return self.json_response(dict(error="接口不存在。"), 404)
        except RevisionConflict as exc:
            return self.json_response(dict(error=str(exc), revision=exc.revision), 409)
        except (ValueError, KeyError, TypeError) as exc:
            return self.json_response(dict(error=str(exc), message=str(exc), readiness=self.store.readiness()), 400)
        except Exception as exc:
            traceback.print_exc()
            return self.json_response(dict(error=str(exc)), 500)


def make_server(dataset_root, port=8766):
    store = AnnotationStore(dataset_root)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.store = store
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "dataset"))
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    server = None
    for port in range(args.port, args.port + 12):
        url = f"http://127.0.0.1:{port}/"
        try:
            with urlopen(url + "api/images", timeout=.7) as response:
                existing = json.load(response)
            if Path(existing.get("storage_directory", "")).resolve() == Path(args.dataset).resolve():
                print(f"Annotation tool already running: {url}", flush=True)
                if args.open:
                    webbrowser.open(url)
                return
        except Exception:
            pass
        try:
            server = make_server(args.dataset, port)
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError("本机端口被占用，请关闭旧标注窗口或另选端口。")
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Annotation tool: {url}", flush=True)
    print(f"Dataset: {server.store.root}", flush=True)
    if args.open:
        threading.Timer(.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
