"""Offline Windows OCR for photographed treatment labels.

Results are suggestions only. The image text is data and is never interpreted
as commands. All image pixels remain on the local machine. The native backend
uses Windows' installed OCR languages. An optional bundled offline model adds
alternatives; neither a package nor a model is downloaded automatically.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageOps

ENGINE = "Windows.Media.Ocr"
_TIMEOUT = 60
_RAPID_ENGINE = None
_RAPID_LOCK = threading.Lock()

# Use only constant script text with paths delivered through the child process
# environment. In particular, neither file names nor recognized text become
# PowerShell code. -EncodedCommand also avoids an extra packaged .ps1 resource.
_SCRIPT = r'''
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
$utf8 = New-Object System.Text.UTF8Encoding($false)
function Save-Result($value) {
    $json = ConvertTo-Json -InputObject $value -Depth 9 -Compress
    [System.IO.File]::WriteAllText($env:TOBACCO_OCR_OUTPUT, $json, $utf8)
}
try {
    $languages = @([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages)
    $tags = @($languages | ForEach-Object { $_.LanguageTag })
    if ($languages.Count -eq 0) {
        Save-Result @{status='unavailable'; languages=@(); error='No installed Windows OCR language'}
        exit 0
    }
    if ($env:TOBACCO_OCR_PROBE -eq '1') {
        Save-Result @{status='ok'; languages=$tags; max_dimension=[Windows.Media.Ocr.OcrEngine]::MaxImageDimension}
        exit 0
    }
    $preferred = @($languages | Where-Object { $_.LanguageTag -like 'zh-Hans*' })
    if ($preferred.Count -eq 0) { $preferred = @($languages | Where-Object { $_.LanguageTag -like 'zh-*' }) }
    if ($preferred.Count -eq 0) { $preferred = @($languages | Where-Object { $_.LanguageTag -like 'en-*' }) }
    if ($preferred.Count -eq 0) { $preferred = @($languages[0]) }
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($preferred[0])
    if ($null -eq $engine) { throw 'Cannot initialize Windows OCR engine' }
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
    function Await-Result($operation, $resultType) {
        $task = $asTask.MakeGenericMethod($resultType).Invoke($null, @($operation))
        $task.Wait()
        return $task.Result
    }
    function Recognize-Image($path) {
        $file = Await-Result ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) ([Windows.Storage.StorageFile])
        $stream = Await-Result ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        try {
            $decoder = Await-Result ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await-Result ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            try {
                if ($bitmap.PixelWidth -gt [Windows.Media.Ocr.OcrEngine]::MaxImageDimension -or
                    $bitmap.PixelHeight -gt [Windows.Media.Ocr.OcrEngine]::MaxImageDimension) {
                    throw 'Image exceeds the Windows OCR maximum dimensions'
                }
                $result = Await-Result ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                $lines = @()
                foreach ($line in $result.Lines) {
                    $words = @()
                    foreach ($word in $line.Words) {
                        $box = $word.BoundingRect
                        $words += @{text=$word.Text; box=@($box.X, $box.Y, $box.Width, $box.Height)}
                    }
                    $lines += @{text=$line.Text; words=$words}
                }
                return @{status='ok'; text=$result.Text; lines=$lines; language=$engine.RecognizerLanguage.LanguageTag; languages=$tags}
            } finally { if ($bitmap) { $bitmap.Dispose() } }
        } finally { if ($stream) { $stream.Dispose() } }
    }
    if ($env:TOBACCO_OCR_MANIFEST) {
        $manifest = ConvertFrom-Json ([System.IO.File]::ReadAllText($env:TOBACCO_OCR_MANIFEST, $utf8))
        $results = @()
        foreach ($item in $manifest.tasks) {
            try { $one = Recognize-Image $item.path }
            catch { $one = @{status='error'; error=$_.Exception.Message} }
            $one.id = [string]$item.id
            $results += $one
        }
        Save-Result @{status='ok'; results=$results; language=$engine.RecognizerLanguage.LanguageTag; languages=$tags}
    } else {
        Save-Result (Recognize-Image $env:TOBACCO_OCR_INPUT)
    }
} catch {
    Save-Result @{status='error'; error=$_.Exception.Message}
    exit 1
}
'''


def normalize_label(text: str) -> str:
    """Normalize typography and whitespace without guessing or changing units."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = "".join(char for char in text if unicodedata.category(char) != "Cf")
    text = re.sub(r"\s+", " ", text).strip()
    # Windows Chinese OCR often separates every Han character with a space.
    text = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", text)
    return text


def _line_text(words: list[dict], fallback: str) -> str:
    """Rejoin numeric glyphs that Windows separated inside a printed number.

    Join only when the actual word rectangles are close. A large space between
    separate numeric fields is retained, and the unchanged native text remains
    available in raw_text for review.
    """
    if not words:
        return normalize_label(fallback)
    assembled = str(words[0].get("text", ""))
    previous = words[0]
    for current in words[1:]:
        previous_text, current_text = str(previous.get("text", "")), str(current.get("text", ""))
        px, py, pw, ph = previous["box"]
        cx, cy, cw, ch = current["box"]
        close_numbers = (re.fullmatch(r"[0-9.]+", previous_text) and re.fullmatch(r"[0-9.]+", current_text)
                         and -.2 * min(ph, ch) <= cx - (px + pw) <= .45 * min(ph, ch)
                         and abs((py + ph / 2) - (cy + ch / 2)) < .4 * max(ph, ch))
        assembled += ("" if close_numbers else " ") + current_text
        previous = current
    return normalize_label(assembled)


def _powershell():
    if os.name != "nt":
        return None
    root = Path(os.environ.get("SystemRoot", "C:/Windows"))
    candidate = root / "System32/WindowsPowerShell/v1.0/powershell.exe"
    return str(candidate) if candidate.is_file() else None


def _invoke(image_path: Path | None, output_path: Path) -> dict:
    exe = _powershell()
    if exe is None:
        return {"status": "unavailable", "error": "Windows PowerShell is unavailable"}
    env = os.environ.copy()
    manifest = image_path is not None and Path(image_path).suffix.lower() == ".json"
    env["TOBACCO_OCR_INPUT"] = str(image_path) if image_path and not manifest else ""
    env["TOBACCO_OCR_MANIFEST"] = str(image_path) if manifest else ""
    env["TOBACCO_OCR_OUTPUT"] = str(output_path)
    env["TOBACCO_OCR_PROBE"] = "0" if image_path else "1"
    encoded = base64.b64encode(_SCRIPT.encode("utf-16-le")).decode("ascii")
    try:
        subprocess.run([exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                       env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                       timeout=_TIMEOUT, check=False)
        if not output_path.is_file():
            return {"status": "error", "error": "Windows OCR returned no result"}
        return json.loads(output_path.read_text(encoding="utf-8-sig"))
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": "Windows OCR timed out"}
    except (OSError, ValueError) as exc:
        return {"status": "error", "error": str(exc)}


def backend_status() -> dict:
    """Check OCR and installed languages without opening any visible window."""
    with tempfile.TemporaryDirectory(prefix="tobacco_ocr_probe_") as directory:
        response = _invoke(None, Path(directory) / "result.json")
    available = response.get("status") == "ok"
    languages = response.get("languages", [])
    if isinstance(languages, str):
        languages = [languages]
    rapid_available = _rapid_available()
    return dict(available=available or rapid_available, engine=ENGINE, languages=languages,
                native_available=available, rapidocr_available=rapid_available,
                max_dimension=response.get("max_dimension"),
                message=("本机离线标签识别已就绪；结果仍需核对。" if available or rapid_available else
                         "本机 Windows OCR 不可用或未安装识别语言；仍可手工填写处理名。"),
                error=response.get("error", ""))


def _rapid_available():
    # An optional, portable OCR folder may accompany the executable. Never
    # fetch a package or a model, and never depend on an unrelated skill path.
    bundled = Path(__file__).resolve().parent / "ocrlibs"
    if bundled.is_dir() and str(bundled) not in sys.path:
        sys.path.append(str(bundled))
    try:
        return importlib.util.find_spec("rapidocr_onnxruntime") is not None
    except (ImportError, ValueError):
        return False


def detect_label_regions(rgb: np.ndarray) -> list[list[int]]:
    """Locate sizeable, pale paper/plastic tags while excluding green tissue.

    This is a conservative colour/shape locator, not an identity detector. It
    never derives a label from a leaf or from file names. Return axis-aligned
    boxes in the original image, with exclusive right/bottom boundaries.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("标签定位需要 uint8 RGB 三通道图像。")
    h, w = rgb.shape[:2]
    if min(h, w) < 8:
        return []
    scale = min(1.0, 1600 / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    channels = small.astype(np.float32)
    lo, hi = channels.min(axis=2), channels.max(axis=2)
    red, green, blue = [channels[..., index] for index in range(3)]
    pale = (hi >= 72) & ((hi - lo) <= np.maximum(hi * .36, 15)) & (green - red < 20)
    tissue = (green > red * 1.09) & (green > blue * 1.18) & (green - blue > 14)
    pale &= ~tissue
    binary = pale.astype(np.uint8) * 255
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    sh, sw = small.shape[:2]
    min_area = max(200, sh * sw * .0008)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if min(bw, bh) < max(18, min(sh, sw) * .018) or max(bw, bh) / min(bw, bh) > 12:
            continue
        fill = area / max(bw * bh, 1)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if fill < .48 or area / max(hull_area, 1) < .7:
            continue
        green_fraction = float(tissue[y:y + bh, x:x + bw].mean())
        pale_fraction = float(pale[y:y + bh, x:x + bw].mean())
        if green_fraction > .18 or pale_fraction < .38:
            continue
        pad = max(3, round(min(bw, bh) * .025))
        box = [max(0, math.floor((x - pad) / scale)), max(0, math.floor((y - pad) / scale)),
               min(w, math.ceil((x + bw + pad) / scale)), min(h, math.ceil((y + bh + pad) / scale))]
        found.append((area * fill * (1 - green_fraction), box))
    # A frame may contain multiple label pieces. Keep separate suggestions,
    # rather than concatenating unrelated tags into a fabricated identity.
    found.sort(key=lambda row: row[0], reverse=True)
    return [box for _, box in found[:3]]


def _map_box(box, region, scale_x, scale_y, rotation):
    """Undo OCR resizing and np.rot90; use continuous rectangle boundaries."""
    x0, y0, x1, y1 = region
    cw, ch = x1 - x0, y1 - y0
    bx, by, bw, bh = map(float, box)
    x, y, width, height = bx / scale_x, by / scale_y, bw / scale_x, bh / scale_y
    if rotation == 90:
        x, y, width, height = cw - y - height, x, height, width
    elif rotation == 180:
        x, y = cw - x - width, ch - y - height
    elif rotation == 270:
        x, y, width, height = y, ch - x - width, height, width
    return [x0 + x, y0 + y, width, height]


def _candidate(response, trial):
    """Normalize in the OCR plane, then project word rectangles to the photo."""
    lines, reading_lines = [], []
    for raw_line in response.get("lines", []) or []:
        reading_words, words = [], []
        for word in raw_line.get("words", []) or []:
            box = word.get("box", [])
            if len(box) == 4:
                reading_words.append({"text": str(word.get("text", "")), "box": list(map(float, box))})
                words.append({"text": str(word.get("text", "")),
                              "box": _map_box(box, trial["region"], trial["sx"], trial["sy"], trial["rotation"])})
        text = _line_text(reading_words, raw_line.get("text", ""))
        reading_lines.append({"text": text, "words": reading_words})
        lines.append({"text": text, "words": words})
    raw_text = str(response.get("text", ""))
    text = normalize_label(" ".join(line["text"] for line in lines)) if lines else normalize_label(raw_text)
    status = response.get("status", "error")
    if status == "ok" and not re.search(r"[A-Za-z0-9\u3400-\u9fff]", text):
        status, text = "no_text", ""
    elif status != "ok":
        text = ""
    meaningful = re.findall(r"[A-Za-z0-9\u3400-\u9fff]", text)
    # This only orders alternatives, and is deliberately not named confidence:
    # native OCR provides no confidence and handwriting can still be wrong.
    score = float(min(len(meaningful), 200))
    if meaningful:
        score += min(max((len(re.findall(r"[A-Za-z0-9]{2,}", text)) - 1), 0), 5) * .3
        shapes = []
        for line in reading_lines:
            boxes = [word["box"] for word in line["words"]]
            if boxes:
                lx, ly = min(b[0] for b in boxes), min(b[1] for b in boxes)
                lw = max(b[0] + b[2] for b in boxes) - lx
                lh = max(b[1] + b[3] for b in boxes) - ly
                shapes.append(min(lw / max(lh, 1), 5))
        if shapes:
            score += min(float(np.mean(shapes)), 5) * .2
    return dict(text=text, raw_text=raw_text, status=status, lines=lines,
                rotation=trial["rotation"], region=trial["region"], variant=trial["variant"],
                language=response.get("language", ""), error=response.get("error", ""),
                engine=ENGINE, ordering_score=round(score, 3))


def _rapid_candidates(rgb, regions):
    """Optional offline detector/recognizer alternatives for coarse handwriting.

    Detection is mandatory; direct recognition of an arbitrary whole image can
    turn veins into characters. A raw model score filters obvious noise, but it
    is not a probability of correctness and never confirms the label.
    """
    global _RAPID_ENGINE
    if not _rapid_available():
        return [], ""
    candidates = []
    try:
        with _RAPID_LOCK:
            if _RAPID_ENGINE is None:
                from rapidocr_onnxruntime import RapidOCR
                _RAPID_ENGINE = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=2)
            for box in regions:
                x0, y0, x1, y1 = box
                crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
                for rotation in (0, 90, 180, 270):
                    frame = np.ascontiguousarray(np.rot90(crop, rotation // 90))
                    factor = min(1.0, 1600 / max(frame.shape[:2]))
                    if factor < 1:
                        frame = cv2.resize(frame, (round(frame.shape[1] * factor), round(frame.shape[0] * factor)))
                    rotated_h, rotated_w = (y1 - y0, x1 - x0) if rotation % 180 == 0 else (x1 - x0, y1 - y0)
                    sx, sy = frame.shape[1] / rotated_w, frame.shape[0] / rotated_h
                    readings, _ = _RAPID_ENGINE(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), use_cls=True)
                    lines, scores = [], []
                    for reading in readings or []:
                        polygon, text, model_score = reading[:3]
                        if not text or float(model_score) < .5:
                            continue
                        polygon = np.asarray(polygon, dtype=float)
                        left, top = polygon.min(axis=0)
                        right, bottom = polygon.max(axis=0)
                        lines.append({"text": str(text), "words": [{"text": str(text),
                                     "box": [float(left), float(top), float(right - left), float(bottom - top)]}]})
                        scores.append(float(model_score))
                    if not lines:
                        continue
                    trial = dict(region=list(box), rotation=rotation, sx=sx, sy=sy, variant="offline_model")
                    candidate = _candidate(dict(status="ok", text=" ".join(line["text"] for line in lines),
                                                lines=lines, language="chinese_latin_model"), trial)
                    candidate["engine"] = "RapidOCR (offline)"
                    candidate["model_score"] = round(float(np.mean(scores)), 4)
                    candidate["model_score_is_probability"] = False
                    candidate["ordering_score"] = round(candidate["ordering_score"] + np.mean(scores) * .4, 3)
                    candidate["classifier_may_reverse"] = True
                    if candidate["text"]:
                        candidates.append(candidate)
    except Exception as exc:
        return candidates, f"离线辅助识别未完成：{type(exc).__name__}: {exc}"
    return candidates, ""


def recognize_label(rgb: np.ndarray, region: tuple | list | None = None) -> dict:
    """Recognize cropped tag candidates in four orientations, entirely locally.

    region is x0,y0,x1,y1 in original pixels (right/bottom exclusive). Without a
    manual region, pale tags are localized first. The selected text is only a
    suggestion: all nonempty orientation/contrast alternatives are returned in
    candidates and the native raw_text is retained. Rotation is the CCW angle
    used for recognition, and word boxes are always mapped to original pixels.
    """
    started = time.perf_counter()
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("标签识别需要 uint8 RGB 三通道原图。")
    h, w = rgb.shape[:2]
    if not h or not w:
        raise ValueError("图像不能为空。")
    crop_region = None
    if region is not None:
        try:
            values = [float(v) for v in region]
        except (TypeError, ValueError):
            raise ValueError("标签框需为 x0、y0、x1、y1 四个坐标。") from None
        if len(values) != 4 or not all(math.isfinite(v) for v in values):
            raise ValueError("标签框需为四个有限坐标。")
        x0, y0, x1, y1 = map(lambda v: int(round(v)), values)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("标签框需位于原图内，且右下角坐标大于左上角。")
        if min(x1 - x0, y1 - y0) < 8:
            raise ValueError("标签框太小，请重新框选。")
        crop_region = [x0, y0, x1, y1]
    detected = [] if crop_region is not None else detect_label_regions(rgb)
    regions = [crop_region] if crop_region is not None else detected
    is_fallback = not regions
    if not regions:
        regions = [[0, 0, w, h]]
    trials = []
    with tempfile.TemporaryDirectory(prefix="tobacco_label_ocr_") as directory:
        directory = Path(directory)
        for box in regions:
            x0, y0, x1, y1 = box
            crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
            # Do not search every orientation through a whole leaf photograph:
            # veins and damaged tissue can resemble isolated characters. A real
            # located/user-selected tag gets all four orientations instead.
            rotations = (0,) if is_fallback else (0, 90, 180, 270)
            variants = ("original",) if is_fallback else ("original", "contrast")
            for variant in variants:
                for rotation in rotations:
                    frame = np.ascontiguousarray(np.rot90(crop, rotation // 90))
                    image = Image.fromarray(frame)
                    if variant == "contrast":
                        image = ImageOps.autocontrast(image.convert("L"), cutoff=1).convert("RGB")
                    factor = min(1.0, 2400 / max(image.size))
                    if not is_fallback and max(image.size) < 800:
                        factor = min(3.0, 800 / max(image.size))
                    resized = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
                    sx, sy = resized[0] / image.width, resized[1] / image.height
                    if resized != image.size:
                        image = image.resize(resized, Image.Resampling.LANCZOS)
                    identifier = str(len(trials))
                    path = directory / f"frame_{identifier}.png"
                    image.save(path)
                    trials.append(dict(id=identifier, path=str(path), rotation=rotation,
                                       variant=variant, region=list(box), sx=sx, sy=sy))
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"tasks": trials}, ensure_ascii=False), encoding="utf-8")
        response = _invoke(manifest, directory / "result.json")
    # Single-result compatibility also makes legacy callers' mocked OCR adapter
    # meaningful, while the native path uses one process for the entire batch.
    if "results" in response:
        by_id = {str(row.get("id")): row for row in response.get("results", [])}
        results = [_candidate(by_id.get(t["id"], {"status": "error", "error": "Missing batch result"}), t) for t in trials]
    else:
        results = [_candidate(response, trials[0])]
    # An optional bundled offline model can provide handwriting alternatives;
    # it is restricted to an actual selected/located tag, never leaf fallback.
    # Use the heavier model for regions the native engine could not read as a
    # substantive label. It must not replace a good native printed transcription
    # merely because a wrong orientation happened to produce a longer string.
    weak_regions = []
    for box in regions if not is_fallback else []:
        native_readings = [item for item in results if item["region"] == box and item["status"] == "ok"]
        if not any(len(re.findall(r"[A-Za-z0-9\u3400-\u9fff]", item["text"])) >= 4 for item in native_readings):
            weak_regions.append(box)
    supplemental, supplemental_error = _rapid_candidates(rgb, weak_regions) if weak_regions else ([], "")
    results.extend(supplemental)
    results.sort(key=lambda item: item["ordering_score"], reverse=True)
    candidates, seen = [], set()
    for candidate in results:
        if not candidate["text"]:
            continue
        # Identical text from two contrast variants of the same orientation is
        # one choice, while a different orientation remains an inspectable choice.
        key = (candidate["text"], candidate["rotation"], tuple(candidate["region"]))
        if key not in seen:
            seen.add(key)
            candidates.append(candidate)
    best = candidates[0] if candidates else results[0]
    warnings = ["标签文字为自动识别候选，请核对药剂名、浓度、数字和单位后采用。"]
    if supplemental:
        warnings.append("含本机离线模型文字候选；手写字形可能读错，模型分数不是准确率，须人工确认。")
    if supplemental_error:
        warnings.append(supplemental_error)
    status, text = best["status"], best["text"]
    if len(candidates) > 1:
        warnings.append("不同方向或对比处理得到多个文字候选，请对照标签选取并修正；排序不代表识别准确率。")
    if status == "no_text":
        warnings.append("未识别到清晰标签；可以框选标签重试，或直接手工填写处理名。")
    elif status == "unavailable":
        text = ""
        warnings.append("本机 Windows OCR 不可用或缺少识别语言；请手工填写处理名。")
    elif status != "ok":
        text = ""
        warnings.append("标签识别未完成，可以框选重试或手工填写处理名。")
    if is_fallback and text:
        # A whole-photo fallback is intentionally never treated as a detected
        # paper label; the caller can display it for manual transcription only.
        warnings.append("未定位到浅色标签；全图文字仅作候选，须确认确实来自照片标签。")
    return dict(text=text, raw_text=best["raw_text"], lines=best["lines"], engine=best["engine"], status=status,
                warnings=warnings, region=crop_region if crop_region is not None else (best["region"] if detected else None),
                language=best.get("language", response.get("language", "")),
                languages=response.get("languages", []), error=best.get("error", response.get("error", "")),
                reviewed=False, candidates=candidates, detected_regions=detected,
                orientation=best["rotation"], elapsed_seconds=round(time.perf_counter() - started, 3),
                detection_mode="manual_region" if crop_region is not None else "pale_tag" if detected else "whole_image_fallback")
