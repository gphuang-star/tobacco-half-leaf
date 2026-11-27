"""Noninteractive check of the actual distributed executable and bundled DLLs."""
import json
from pathlib import Path
import sys
import traceback

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from export_results import APP_VERSION, METRIC_NAME, export_batch, load_session
from leaf_analysis import AnalysisSettings, analyze, load_rgb


def run(output, image_paths=()):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import tkinter as tk
        tcl_version = tk.Tcl().eval("info patchlevel")
        rgb = np.zeros((160, 120, 3), np.uint8)
        rgb[10:150, 10:110] = (55, 120, 30)
        leaf = np.any(rgb, axis=2)
        lesion = np.zeros(leaf.shape, bool)
        lesion[40:50, 75:95] = True
        lesion[40:50, 25:35] = True
        settings = AnalysisSettings(vein_exclusion_px=0, edge_exclusion_px=0)
        result = analyze(rgb, settings, midrib=[[60, 10], [60, 150]],
                         leaf_override=leaf, lesion_override=lesion)
        assert result.metrics["ck_lesion_px"] == 200
        assert result.metrics["treatment_lesion_px"] == 100
        assert result.metrics["efficacy_percent"] == 50.0
        records = [dict(path="synthetic.png", rgb=rgb, result=result, settings=settings,
                        midrib=result.midrib, ck_side="right", reviewed=False,
                        leaf_override=leaf, lesion_override=lesion)]
        bright_rgb = rgb.copy()
        bright_rgb[40:50, 75:95] = 255
        bright = analyze(bright_rgb, settings, midrib=result.midrib,
                         leaf_override=leaf, lesion_override=lesion)
        # A possible white lesion remains counted until the operator excludes it.
        assert bright.metrics["ck_lesion_px"] == 200 and bright.metrics["treatment_lesion_px"] == 100
        exclusion = np.zeros_like(leaf)
        exclusion[40:50, 75:80] = True
        clipped = analyze(bright_rgb, settings, midrib=result.midrib, leaf_override=leaf,
                          lesion_override=lesion, exclusion_override=exclusion)
        assert clipped.metrics["ck_lesion_px"] == 150 and clipped.metrics["treatment_lesion_px"] == 100
        assert clipped.metrics["ck_excluded_px"] == 50 and clipped.metrics["quality_review_required"]
        assert clipped.raw_lesion_mask[exclusion].all() and not clipped.lesion_mask[exclusion].any()
        records.append(dict(path="synthetic_glare.png", rgb=bright_rgb, result=clipped, settings=settings,
                            midrib=result.midrib, ck_side="right", reviewed=False, leaf_override=leaf,
                            lesion_override=lesion, exclusion_override=exclusion))
        healthy = analyze(bright_rgb, settings, midrib=result.midrib, leaf_override=leaf,
                          lesion_override=lesion, false_positive_override=exclusion)
        assert healthy.metrics["ck_lesion_px"] == 150
        assert healthy.metrics["ck_leaf_px"] == bright.metrics["ck_leaf_px"]
        assert healthy.metrics["ck_reflection_corrected_px"] == 50
        assert healthy.metrics["excluded_total_px"] == 0
        records.append(dict(path="synthetic_healthy_reflection.png", rgb=bright_rgb, result=healthy,
                            settings=settings, midrib=result.midrib, ck_side="right", reviewed=False,
                            leaf_override=leaf, lesion_override=lesion, false_positive_override=exclusion))
        from reflection_tools import erasable_glare_mask, erase_glare, brush_stroke_mask, undo_last_correction
        quick = dict(path="synthetic_purple_eraser.png", rgb=bright_rgb, result=bright,
                     settings=settings, midrib=result.midrib, ck_side="right", reviewed=False,
                     leaf_override=leaf, lesion_override=lesion, exclusion_override=None,
                     false_positive_override=None, undo=[])
        purple = erasable_glare_mask(quick)
        assert (purple & lesion).any()
        stroke = brush_stroke_mask(leaf.shape, (75, 45), (79, 45), 2)
        assert erase_glare(quick, stroke) and len(quick["undo"]) == 1
        assert not (quick["false_positive_override"] & ~purple).any()
        assert undo_last_correction(quick) and quick["false_positive_override"] is None
        assert erase_glare(quick) and len(quick["undo"]) == 1
        assert not erase_glare(quick) and len(quick["undo"]) == 1
        quick["result"] = analyze(bright_rgb, settings, midrib=result.midrib, leaf_override=leaf,
                                  lesion_override=lesion, false_positive_override=quick["false_positive_override"])
        assert quick["result"].metrics["ck_leaf_px"] == bright.metrics["ck_leaf_px"]
        assert quick["result"].metrics["treatment_leaf_px"] == bright.metrics["treatment_leaf_px"]
        assert np.array_equal(quick["result"].lesion_mask, bright.lesion_mask & ~purple)
        assert np.array_equal(quick["rgb"], bright_rgb)
        records.append(quick)
        from label_ocr import backend_status, recognize_label
        from label_naming import apply_label
        from midrib_editor import drag_points
        moved = drag_points([[60, 10], [60, 150]], [60, 150], [65, 145], "point", 1, 120, 160)
        assert moved == [[60.0, 10.0], [65.0, 145.0]]
        curved = analyze(rgb, settings, midrib=[[60, 10], [70, 60], [55, 100], [60, 150]],
                         midrib_mode="smooth", leaf_override=leaf, lesion_override=lesion)
        assert len(curved.midrib) > 4 and curved.midrib_mode == "smooth"
        from leaf_photo_export import export_leaf_photos
        photo_record = dict(records[0], sample_id="runtime_leaf_R1", photo_name_confirmed=True)
        photo_output = export_leaf_photos([photo_record], output.parent / "runtime_photos")
        assert (photo_output / "photos/runtime_leaf_R1.png").is_file()
        ocr_backend = backend_status()
        ocr_report = {"backend": ocr_backend}
        if ocr_backend["available"]:
            label_image = Image.new("RGB", (850, 170), "white")
            label_font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 48)
            ImageDraw.Draw(label_image).text((35, 45), "药剂 A 10 mg/L", fill="black", font=label_font)
            label_result = recognize_label(np.array(label_image))
            blank_result = recognize_label(np.full((120, 400, 3), 255, np.uint8))
            assert label_result["status"] == "ok", label_result
            assert "10" in label_result["text"] and "A" in label_result["text"], label_result
            assert blank_result["status"] == "no_text" and not blank_result["text"]
            ledger = {}
            apply_label(records[0], label_result["text"], records, ledger=ledger)
            records[0].update(label_ocr=label_result, label_number_ledger=ledger)
            ocr_report.update(printed_text=label_result["text"], blank_status=blank_result["status"],
                              numbered_sample_id=records[0]["sample_id"])
        candidate_metrics = []
        for filename in image_paths:
            image = load_rgb(filename)
            candidate = analyze(image, AnalysisSettings())
            candidate_metrics.append(dict(filename=Path(filename).name, metrics=candidate.metrics))
            records.append(dict(path=filename, rgb=image, result=candidate, settings=AnalysisSettings(),
                                midrib=candidate.midrib, ck_side="right", reviewed=False,
                                leaf_override=None, lesion_override=None))
        exported = export_batch(records, output.parent / "runtime_check_exports")
        restored = load_session(exported / "session.json")
        assert len(restored) == len(records)
        for before, after in zip(records, restored):
            assert before["result"].metrics == after["result"].metrics
            assert np.array_equal(before["result"].lesion_mask, after["result"].lesion_mask)
            assert np.array_equal(before["result"].excluded_mask, after["result"].excluded_mask)
            assert np.array_equal(before["result"].false_positive_mask, after["result"].false_positive_mask)
        report = dict(ok=True, app_version=APP_VERSION, metric_name=METRIC_NAME, frozen=bool(getattr(sys, "frozen", False)),
                      opencv=cv2.__version__, numpy=np.__version__, tcl=tcl_version,
                      pillow=Image.__version__, synthetic_efficacy_percent=50,
                      export_restore_passed=True, draggable_midrib_passed=True, ocr=ocr_report,
                      glare_default_keeps_white_lesions=True, glare_exclusion_passed=True,
                      curved_midrib_passed=True, confirmed_leaf_photo_export_passed=True,
                      healthy_reflection_correction_passed=True,
                      purple_eraser_and_one_click_passed=True,
                      candidates=candidate_metrics)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except Exception:
        output.write_text(json.dumps(dict(ok=False, error=traceback.format_exc()), ensure_ascii=False, indent=2), encoding="utf-8")
        return 1
