"""Stable, explicit label-based photo IDs; R numbers do not imply biology."""
from __future__ import annotations

import re
import unicodedata


def normalize_label(text: str) -> str:
    """Normalize line wraps and full-width glyphs without guessing a treatment."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = "".join(" " if unicodedata.category(c).startswith("C") else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def label_key(text: str) -> str:
    return normalize_label(text).casefold()


def _sample_stem(text: str) -> str:
    stem = re.sub(r'[<>:"/\\|?*]', "_", normalize_label(text)).strip(". ")
    stem = stem[:100].strip() or "label"
    if stem.upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        stem = "leaf_" + stem
    return stem


def apply_label(record: dict, text: str, records, *, confirmed: bool = False,
                source: str = "ocr", ledger: dict | None = None) -> dict:
    """Apply an explicitly accepted OCR/manual label without changing a source path.

    A caller owns `ledger` for the life of a batch, so removed photos' IDs are
    not reused. Existing assignments are stable on retries and project import.
    Cross-label sanitized ID collisions also get a distinct R suffix.
    """
    label = normalize_label(text)
    if not label:
        raise ValueError("标签内容为空，不能生成处理名和 R 编号。")
    records = list(records)
    key = label_key(label)
    ledger = ledger if ledger is not None else {}
    used = set()
    existing_index = record.get("replicate_index")
    same_assignment = record.get("label_key") == key and isinstance(existing_index, int) and existing_index > 0
    highest = int(ledger.get(key, 0))
    for other in records:
        if other is not record:
            used.add(str(other.get("sample_id", "")).casefold())
        other_key = other.get("label_key") or label_key(other.get("label_text", ""))
        idx = other.get("replicate_index")
        if other_key == key and isinstance(idx, int) and idx > 0:
            highest = max(highest, idx)
    stem = _sample_stem(label)
    # Keep the assigned ID itself as well as its number; capitalization and
    # harmless OCR whitespace corrections should not rename an existing photo.
    if same_assignment and str(record.get("sample_id", "")).casefold() not in used:
        index = existing_index
        sample_id = record.get("sample_id") or f"{stem}_R{index}"
    else:
        index = highest + 1
        sample_id = f"{stem}_R{index}"
        while sample_id.casefold() in used:
            index += 1
            sample_id = f"{stem}_R{index}"
    ledger[key] = max(highest, index)
    record.update(treatment=label, sample_id=sample_id, label_text=label, label_key=key,
                  replicate_index=index, label_reviewed=bool(confirmed), name_source=source)
    return record
