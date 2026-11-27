"""Stage and verify a self-contained offline OCR build without installing packages.

Usage (development):
    python ocr_bundle.py stage --source PATH_TO_EXISTING_OCRLIBS --fetch-licenses
    python ocr_bundle.py args
    python ocr_bundle.py probe --image PHOTO --report REPORT.json --require-rapid

The same probe command is supported by a frozen ocr_bundle.exe. Staging copies
runtime code/model files only. Network access, when explicitly requested, is
limited to upstream license text; photos are never sent anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
import urllib.request


MODULE_NAMES = (
    "rapidocr_onnxruntime", "onnxruntime", "shapely", "shapely.libs", "pyclipper",
    "yaml", "_yaml", "coloredlogs", "humanfriendly", "flatbuffers", "packaging",
    "google", "tqdm", "colorama", "pyreadline3",
)
SINGLE_FILES = ("six.py", "readline.py")
DIST_NAMES = (
    "rapidocr-onnxruntime", "onnxruntime", "shapely", "pyclipper", "PyYAML",
    "coloredlogs", "humanfriendly", "flatbuffers", "packaging", "protobuf",
    "tqdm", "colorama", "pyreadline3", "six",
)
MODELS = (
    "ch_PP-OCRv4_det_infer.onnx", "ch_PP-OCRv4_rec_infer.onnx",
    "ch_ppocr_mobile_v2.0_cls_infer.onnx",
)
LICENSE_URLS = {
    "RapidOCR-LICENSE.txt": "https://raw.githubusercontent.com/RapidAI/RapidOCR/v1.4.4/LICENSE",
    "PaddleOCR-LICENSE.txt": "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/LICENSE",
}


def _root():
    return Path(__file__).resolve().parent


def _canonical(name):
    return str(name).lower().replace("_", "-").replace(".", "-")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_tree(source, destination):
    shutil.copytree(source, destination, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests", "test", ".git"))


def stage(source, target=None, fetch_licenses=False):
    """Copy existing OCR distributions into this workspace; never install/upgrade."""
    source = Path(source).expanduser().resolve()
    target = Path(target).expanduser().resolve() if target else _root() / "ocrlibs"
    if not source.is_dir():
        raise FileNotFoundError(f"OCR dependency source is absent: {source}")
    if target == source or target.is_relative_to(source):
        raise ValueError("Staging destination must be outside the dependency source.")
    required = ("rapidocr_onnxruntime", "onnxruntime", "shapely", "pyclipper", "yaml")
    for name in required:
        if not (source / name).is_dir():
            raise FileNotFoundError(f"Missing required OCR package: {name}")
    target.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in MODULE_NAMES:
        item = source / name
        if item.is_dir():
            _copy_tree(item, target / name)
            copied.append(name)
    for name in SINGLE_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
            copied.append(name)
    versions = {}
    desired = {_canonical(name) for name in DIST_NAMES}
    for distribution in importlib.metadata.distributions(path=[str(source)]):
        name = distribution.metadata.get("Name", "")
        if _canonical(name) not in desired:
            continue
        metadata = Path(distribution._path)
        if metadata.is_dir():
            _copy_tree(metadata, target / metadata.name)
            versions[name] = distribution.version
    model_dir = target / "rapidocr_onnxruntime/models"
    for name in MODELS:
        if not (model_dir / name).is_file():
            raise FileNotFoundError(f"Missing packaged ONNX model: {name}")
    if not (target / "rapidocr_onnxruntime/config.yaml").is_file():
        raise FileNotFoundError("RapidOCR config.yaml was not copied.")
    notices = target / "third_party_licenses"
    notices.mkdir(exist_ok=True)
    upstream_files = []
    for item in list(target.glob("*.dist-info")) + [target / "onnxruntime"]:
        for path in item.rglob("*"):
            if path.is_file() and any(word in path.name.lower() for word in ("license", "licence", "notice")):
                relative = path.relative_to(target)
                destination = notices / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                upstream_files.append(str(relative).replace("\\", "/"))
    for filename, url in LICENSE_URLS.items():
        destination = notices / filename
        if fetch_licenses and not destination.is_file():
            with urllib.request.urlopen(url, timeout=30) as response:
                destination.write_bytes(response.read())
    attribution = (
        "Offline OCR components bundled without modifying the upstream code or model files.\n"
        "RapidOCR 1.4.4: Apache-2.0, https://github.com/RapidAI/RapidOCR/tree/v1.4.4\n"
        "ONNX Runtime 1.20.1: MIT, see onnxruntime/LICENSE and ThirdPartyNotices.txt.\n"
        "The bundled ch_PP-OCRv4 detector/recognizer and ch_ppocr_mobile_v2.0 classifier\n"
        "are PaddleOCR-derived ONNX inference assets shipped with RapidOCR. Upstream\n"
        "project license text is included as PaddleOCR-LICENSE.txt (Apache-2.0).\n"
        "Raw OCR model scores are not probabilities of correct experimental labels.\n"
        "No photograph or recognized label is uploaded by the OCR inference path.\n"
    )
    (notices / "OCR-NOTICES.txt").write_text(attribution, encoding="utf-8")
    model_info = {name: {"bytes": (model_dir / name).stat().st_size, "sha256": _sha(model_dir / name)} for name in MODELS}
    manifest = {
        "format": "offline-ocr-bundle-v1", "versions": versions,
        "copied_modules": copied, "models": model_info,
        "config_sha256": _sha(target / "rapidocr_onnxruntime/config.yaml"),
        "license_urls": LICENSE_URLS, "preserved_license_files": upstream_files,
        "total_bytes": sum(p.stat().st_size for p in target.rglob("*") if p.is_file()),
        "contains_development_path_dependency": False,
    }
    (target / "ocr_bundle_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target, manifest


def pyinstaller_args(stage_dir=None):
    """Append these arguments to the normal app.py PyInstaller command."""
    stage_dir = Path(stage_dir).resolve() if stage_dir else _root() / "ocrlibs"
    return ["--paths", str(stage_dir), "--collect-all", "rapidocr_onnxruntime",
            "--collect-binaries", "onnxruntime", "--copy-metadata", "rapidocr-onnxruntime",
            "--copy-metadata", "onnxruntime", "--copy-metadata", "shapely",
            "--add-data", f"{stage_dir / 'ocr_bundle_manifest.json'};.",
            "--add-data", f"{stage_dir / 'third_party_licenses'};third_party_licenses"]


def probe(image_path, report_path, require_rapid=False):
    """Exercise the same backend as the app; require actual bundled model use."""
    report_path = Path(report_path).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frozen = bool(getattr(sys, "frozen", False))
        if not frozen and (_root() / "ocrlibs").is_dir():
            sys.path.insert(0, str(_root() / "ocrlibs"))
        from PIL import Image, ImageOps
        import numpy as np
        import rapidocr_onnxruntime
        import onnxruntime
        from label_ocr import backend_status, recognize_label
        onnxruntime.disable_telemetry_events()
        package_dir = Path(rapidocr_onnxruntime.__file__).resolve().parent
        if frozen:
            runtime_root = Path(getattr(sys, "_MEIPASS")).resolve()
            if not package_dir.is_relative_to(runtime_root):
                raise AssertionError("Frozen probe imported OCR outside the executable bundle.")
            manifest_path = runtime_root / "ocr_bundle_manifest.json"
        else:
            manifest_path = _root() / "ocrlibs/ocr_bundle_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_hashes = {}
        for name in MODELS:
            path = package_dir / "models" / name
            actual = _sha(path)
            if actual != manifest["models"][name]["sha256"]:
                raise AssertionError(f"Bundled model checksum mismatch: {name}")
            model_hashes[name] = actual
        with Image.open(image_path) as source:
            rgb = np.array(ImageOps.exif_transpose(source).convert("RGB"))
        started = time.perf_counter()
        result = recognize_label(rgb)
        elapsed = round(time.perf_counter() - started, 3)
        if require_rapid and not any(c.get("engine") == "RapidOCR (offline)" and c.get("text") for c in result.get("candidates", [])):
            raise AssertionError(f"No actual offline-model handwriting candidate: {result}")
        report = dict(ok=True, frozen=frozen, elapsed_seconds=elapsed, backend=backend_status(),
                      rapidocr_file=str(package_dir), onnxruntime_file=str(Path(onnxruntime.__file__).resolve()),
                      versions={"rapidocr-onnxruntime": importlib.metadata.version("rapidocr-onnxruntime"),
                                "onnxruntime": onnxruntime.__version__}, models=model_hashes,
                      require_rapid=require_rapid, label=result)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except Exception:
        report_path.write_text(json.dumps(dict(ok=False, error=traceback.format_exc()), ensure_ascii=False, indent=2), encoding="utf-8")
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    staging = sub.add_parser("stage")
    staging.add_argument("--source", required=True)
    staging.add_argument("--target")
    staging.add_argument("--fetch-licenses", action="store_true")
    arguments = sub.add_parser("args")
    arguments.add_argument("--stage-dir")
    testing = sub.add_parser("probe")
    testing.add_argument("--image", required=True)
    testing.add_argument("--report", required=True)
    testing.add_argument("--require-rapid", action="store_true")
    args = parser.parse_args()
    if args.command == "stage":
        target, manifest = stage(args.source, args.target, args.fetch_licenses)
        print(json.dumps(dict(target=str(target), versions=manifest["versions"], total_bytes=manifest["total_bytes"]), ensure_ascii=False))
    elif args.command == "args":
        print(json.dumps(pyinstaller_args(args.stage_dir), ensure_ascii=False))
    elif args.command == "probe":
        raise SystemExit(probe(args.image, args.report, args.require_rapid))


if __name__ == "__main__":
    main()
