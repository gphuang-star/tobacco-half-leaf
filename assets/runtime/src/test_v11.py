"""Regression checks for editable midribs, OCR names and portable label state.

Tests use pure geometry and lightweight UI harnesses; no desktop input is sent.
The Windows OCR engine itself is exercised by its own runtime integration check.
"""
from __future__ import annotations

import copy
import csv
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from types import MethodType
from unittest.mock import patch

import numpy as np

from label_naming import apply_label, label_key, normalize_label


class LabelNamingTests(unittest.TestCase):
    def test_normalization_groups_full_width_and_line_wraps_without_guessing(self):
        self.assertEqual(normalize_label("  药剂Ａ\r\n１００ mg／L  "), "药剂A 100 mg/L")
        self.assertEqual(label_key("ＡＢ  100 mg/L"), label_key("ab 100 mg/L"))
        self.assertNotEqual(label_key("A 100 mg/L"), label_key("A 1000 mg/L"))

    def test_same_label_gets_stable_unique_r_numbers_without_renaming_sources(self):
        ledger = {}
        records = [dict(path=f"original_{i}.jpg", sample_id=f"original_{i}") for i in range(3)]
        for record in records:
            apply_label(record, "药液A 100 mg/L", records, ledger=ledger)
        self.assertEqual([r["replicate_index"] for r in records], [1, 2, 3])
        self.assertEqual([r["sample_id"] for r in records], [f"药液A 100 mg_L_R{i}" for i in (1, 2, 3)])
        self.assertEqual([r["path"] for r in records], [f"original_{i}.jpg" for i in range(3)])
        self.assertTrue(all(not r["label_reviewed"] for r in records))
        before = [r["sample_id"] for r in records]
        apply_label(records[0], "药液A 100 mg/L", records, ledger=ledger)
        self.assertEqual([r["sample_id"] for r in records], before)

    def test_deletion_does_not_reuse_previously_assigned_id_in_batch(self):
        ledger = {}
        first, removed, incoming = {}, {}, {}
        records = [first, removed]
        apply_label(first, "标签A", records, ledger=ledger)
        apply_label(removed, "标签A", records, ledger=ledger)
        records.pop()
        records.append(incoming)
        apply_label(incoming, "标签A", records, ledger=ledger)
        self.assertEqual(first["sample_id"], "标签A_R1")
        self.assertEqual(incoming["sample_id"], "标签A_R3")

    def test_distinct_label_does_not_merge_concentrations(self):
        records = [{}, {}, {}]
        ledger = {}
        for record, text in zip(records, ("药A 10 mg/L", "药A 100 mg/L", "药A 10 mg/L")):
            apply_label(record, text, records, confirmed=True, source="manual", ledger=ledger)
        self.assertEqual([r["replicate_index"] for r in records], [1, 1, 2])
        self.assertTrue(all(r["label_reviewed"] for r in records))

    def test_sanitized_name_collision_stays_unique_across_labels(self):
        records = [{}, {}, {"sample_id": "A_B_R2"}]
        apply_label(records[0], "A/B", records)
        apply_label(records[1], "A?B", records)
        self.assertEqual(records[0]["sample_id"], "A_B_R1")
        self.assertEqual(records[1]["sample_id"], "A_B_R3")
        self.assertNotEqual(records[0]["label_key"], records[1]["label_key"])

    def test_project_restored_assignments_seed_next_number_without_rewriting_ids(self):
        restored = dict(label_text="药A", label_key="药a", replicate_index=7, sample_id="药A_R7")
        incoming = {}
        records = [restored, incoming]
        apply_label(incoming, "药A", records, ledger={})
        self.assertEqual(incoming["sample_id"], "药A_R8")
        self.assertEqual(restored["sample_id"], "药A_R7")

    def test_empty_label_rejected_without_changing_manual_metadata(self):
        record = dict(sample_id="手工编号", treatment="手工药剂", path="source.jpg")
        before = copy.deepcopy(record)
        with self.assertRaises(ValueError):
            apply_label(record, " \n\t ", [record])
        self.assertEqual(record, before)


class MidribGeometryTests(unittest.TestCase):
    def test_hit_testing_prefers_control_points_then_segments(self):
        from midrib_editor import hit_test
        points = [[10, 10], [50, 30], [90, 10]]
        self.assertEqual(hit_test(points, (50, 31), tolerance=6), ("point", 1))
        self.assertEqual(hit_test(points, (30, 20), tolerance=6), ("line", 0))
        self.assertIsNone(hit_test(points, (40, 65), tolerance=6))

    def test_dragging_one_endpoint_changes_only_that_point(self):
        from midrib_editor import drag_points
        points = [[10, 10], [50, 30], [90, 10]]
        before = copy.deepcopy(points)
        moved = drag_points(points, [90, 10], [95, 25], "point", 2, 100, 80)
        self.assertEqual(moved, [[10, 10], [50, 30], [95, 25]])
        self.assertEqual(points, before)

    def test_dragging_whole_line_preserves_shape_and_clamps_as_one_object(self):
        from midrib_editor import drag_points
        points = [[10, 10], [50, 30], [90, 10]]
        moved = np.asarray(drag_points(points, [30, 20], [100, 120], "line", 0, 100, 80))
        np.testing.assert_array_equal(moved, [[19, 59], [59, 79], [99, 59]])
        np.testing.assert_array_equal(np.diff(moved, axis=0), np.diff(points, axis=0))
        self.assertTrue(np.all(moved[:, 0] >= 0) and np.all(moved[:, 0] < 100))
        self.assertTrue(np.all(moved[:, 1] >= 0) and np.all(moved[:, 1] < 80))

    def test_dragging_endpoint_from_click_near_handle_does_not_jump(self):
        from midrib_editor import drag_points
        points = [[10, 10], [90, 10]]
        moved = drag_points(points, [12, 11], [17, 15], "point", 0, 100, 80)
        self.assertEqual(moved, [[15, 14], [90, 10]])


class FakeVar:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def make_editor_harness(tool="主脉微调"):
    """Bind production handlers without constructing Tk or injecting input."""
    from app import LeafApp
    from leaf_analysis import AnalysisSettings
    points = [[20., 10.], [70., 60.]]
    rgb = np.zeros((80, 100, 3), np.uint8)
    record = dict(rgb=rgb, result=SimpleNamespace(midrib=copy.deepcopy(points)),
                  midrib=None, pending=False, reviewed=True, revision=0, path="source.jpg",
                  settings=AnalysisSettings(), leaf_override=None, lesion_override=None,
                  ck_side="right", error=None)
    jobs, updates, renders, paint_calls = [], [], [], []
    harness = SimpleNamespace(
        current=record, records=[record], tool=FakeVar(tool), reviewed=FakeVar(True),
        status=FakeVar(), scale=.5, offset=[10., 15.], draft_midrib=[],
        edit_midrib=None, _midrib_drag=None, _label_roi_drag=None, _pan_start=None,
        _painting=False, _last_point=None, active_jobs=0,
        canvas=SimpleNamespace(configure=lambda **kw: None),
        request_render=lambda: renders.append(True), _update_row=updates.append,
        _update_metrics=lambda: None, _update_batch=lambda: None,
        events=queue.Queue(), executor=SimpleNamespace(submit=jobs.append),
        progress=SimpleNamespace(start=lambda *a: None),
        paint=lambda *a: paint_calls.append(a),
    )
    for name in ("_visible_midrib", "_begin_midrib_drag", "_drag_midrib", "_finish_midrib_drag",
                 "_cancel_tool", "canvas_press", "canvas_drag", "canvas_release", "to_canvas",
                 "to_image", "submit_analysis"):
        setattr(harness, name, MethodType(getattr(LeafApp, name), harness))
    harness.test_jobs, harness.test_updates = jobs, updates
    harness.test_renders, harness.test_paint_calls = renders, paint_calls
    return harness


def at_image(harness, x, y):
    x, y = harness.to_canvas((x, y))
    return SimpleNamespace(x=x, y=y)


class MidribHandlerTests(unittest.TestCase):
    def test_endpoint_drag_uses_original_coordinates_and_submits_once_on_release(self):
        editor = make_editor_harness()
        editor.canvas_press(at_image(editor, 70, 60))
        editor.canvas_drag(at_image(editor, 80, 65))
        self.assertEqual(editor.edit_midrib, [[20., 10.], [80., 65.]])
        self.assertIsNone(editor.current["midrib"])
        self.assertTrue(editor.current["reviewed"])
        self.assertFalse(editor.test_jobs)
        editor.canvas_release(at_image(editor, 80, 65))
        editor.canvas_release(at_image(editor, 80, 65))
        self.assertEqual(editor.current["midrib"], [[20., 10.], [80., 65.]])
        self.assertFalse(editor.current["reviewed"])
        self.assertEqual(len(editor.test_jobs), 1)
        self.assertFalse(editor.test_paint_calls)

    def test_click_without_motion_keeps_review_and_does_not_reanalyze(self):
        editor = make_editor_harness()
        editor.canvas_press(at_image(editor, 70, 60))
        editor.canvas_release(at_image(editor, 70, 60))
        self.assertTrue(editor.current["reviewed"])
        self.assertIsNone(editor.current["midrib"])
        self.assertFalse(editor.test_jobs)

    def test_escape_during_drag_restores_saved_line_without_analysis(self):
        editor = make_editor_harness()
        editor.canvas_press(at_image(editor, 70, 60))
        editor.canvas_drag(at_image(editor, 80, 65))
        editor._cancel_tool()
        editor.canvas_release(at_image(editor, 80, 65))
        self.assertIsNone(editor.edit_midrib)
        self.assertIsNone(editor._midrib_drag)
        self.assertIsNone(editor.current["midrib"])
        self.assertEqual(editor._visible_midrib(), [[20., 10.], [70., 60.]])
        self.assertTrue(editor.current["reviewed"])
        self.assertFalse(editor.test_jobs)

    def test_draft_handle_can_move_without_adding_extra_points_or_submitting(self):
        editor = make_editor_harness(tool="主脉")
        editor.draft_midrib = [[20., 10.], [70., 60.]]
        editor.canvas_press(at_image(editor, 70, 60))
        editor.canvas_drag(at_image(editor, 80, 65))
        editor.canvas_release(at_image(editor, 80, 65))
        self.assertEqual(editor.draft_midrib, [[20., 10.], [80., 65.]])
        self.assertFalse(editor.test_jobs)
        self.assertFalse(editor.test_paint_calls)

    def test_escape_during_draft_drag_restores_draft_control_points(self):
        editor = make_editor_harness(tool="主脉")
        editor.draft_midrib = [[20., 10.], [70., 60.]]
        editor.canvas_press(at_image(editor, 70, 60))
        editor.canvas_drag(at_image(editor, 90, 75))
        editor._cancel_tool()
        self.assertEqual(editor.draft_midrib, [[20., 10.], [70., 60.]])
        self.assertEqual(editor.tool.get(), "主脉")
        self.assertFalse(editor.test_jobs)

    def test_whole_line_drag_keeps_relative_positions_and_does_not_paint(self):
        editor = make_editor_harness()
        editor.canvas_press(at_image(editor, 45, 35))
        self.assertEqual(editor._midrib_drag["kind"], "line")
        editor.canvas_drag(at_image(editor, 55, 40))
        editor.canvas_release(at_image(editor, 55, 40))
        self.assertEqual(editor.current["midrib"], [[30., 15.], [80., 65.]])
        self.assertEqual(len(editor.test_jobs), 1)
        self.assertFalse(editor.test_paint_calls)


class OCRCompletionTests(unittest.TestCase):
    def make_harness(self, record):
        from app import LeafApp
        updates, syncs = [], []
        harness = SimpleNamespace(records=[record], current=record,
                                  label_number_ledger={}, _update_row=updates.append,
                                  _sync_label_fields=syncs.append, status=FakeVar())
        harness.complete = MethodType(LeafApp._complete_ocr, harness)
        harness.test_updates, harness.test_syncs = updates, syncs
        return harness

    def test_fresh_ocr_names_candidate_and_keeps_segmentation_review(self):
        record = dict(path="original.jpg", sample_id="original", treatment="", reviewed=True,
                      metadata_revision=0, metadata_manual=False, ocr_revision=1, ocr_pending=True)
        harness = self.make_harness(record)
        payload = dict(status="ok", text="药剂A 100 mg/L", warnings=[])
        harness.complete(record, 1, 0, payload)
        self.assertEqual(record["sample_id"], "药剂A 100 mg_L_R1")
        self.assertEqual(record["treatment"], "药剂A 100 mg/L")
        self.assertFalse(record["ocr_pending"])
        self.assertFalse(record["label_reviewed"])
        self.assertTrue(record["reviewed"])
        self.assertIs(record["label_ocr"], payload)

    def test_manual_edit_while_ocr_runs_preserves_manual_fields_and_keeps_candidate(self):
        record = dict(path="original.jpg", sample_id="手工编号", treatment="手工药剂", reviewed=True,
                      metadata_revision=3, metadata_manual=True, ocr_revision=1, ocr_pending=True)
        harness = self.make_harness(record)
        payload = dict(status="ok", text="OCR药剂", warnings=[])
        harness.complete(record, 1, 2, payload)
        self.assertEqual(record["sample_id"], "手工编号")
        self.assertEqual(record["treatment"], "手工药剂")
        self.assertIs(record["label_ocr"], payload)
        self.assertTrue(record["reviewed"])
        self.assertFalse(harness.label_number_ledger)

    def test_old_ocr_or_removed_record_cannot_overwrite_new_candidate(self):
        record = dict(path="original.jpg", sample_id="original", treatment="", reviewed=True,
                      metadata_revision=0, ocr_revision=2, ocr_pending=True,
                      label_ocr=dict(status="ok", text="newer"))
        harness = self.make_harness(record)
        payload = dict(status="ok", text="stale", warnings=[])
        harness.complete(record, 1, 0, payload)
        self.assertEqual(record["label_ocr"]["text"], "newer")
        self.assertTrue(record["ocr_pending"])
        harness.records = []
        harness.complete(record, 2, 0, payload)
        self.assertEqual(record["label_ocr"]["text"], "newer")
        self.assertFalse(harness.test_updates)

    def test_no_text_does_not_create_treatment_or_r_number(self):
        record = dict(path="original.jpg", sample_id="original", treatment="", reviewed=True,
                      metadata_revision=0, metadata_manual=False, ocr_revision=1, ocr_pending=True)
        harness = self.make_harness(record)
        harness.complete(record, 1, 0, dict(status="no_text", text="", warnings=[]))
        self.assertEqual(record["sample_id"], "original")
        self.assertEqual(record["treatment"], "")
        self.assertNotIn("replicate_index", record)
        self.assertTrue(record["reviewed"])

    def test_corrected_confirmed_candidate_stays_visible_after_field_sync(self):
        from app import LeafApp
        record = dict(sample_id="正确标签_R1", treatment="正确标签", label_text="正确标签",
                      label_reviewed=True, label_ocr={"text": "错误OCR", "status": "ok"})
        harness = SimpleNamespace(current=record, sample_id=FakeVar(), treatment=FakeVar(),
                                  label_candidate=FakeVar(), _loading=False,
                                  _candidate_value=LeafApp._candidate_value,
                                  _update_label_status=lambda: None)
        LeafApp._sync_label_fields(harness, record)
        self.assertEqual(harness.label_candidate.get(), "正确标签")
        self.assertEqual(record["label_ocr"]["text"], "错误OCR")

    def test_candidate_edit_while_ocr_runs_is_not_replaced_or_auto_adopted(self):
        record = dict(path="original.jpg", sample_id="original", treatment="", reviewed=True,
                      metadata_revision=0, metadata_manual=False, ocr_revision=1, ocr_pending=True,
                      _candidate_revision=1, _ocr_candidate_revision=0,
                      label_candidate_text="手工修正候选")
        harness = self.make_harness(record)
        payload = dict(status="ok", text="在途旧OCR", warnings=[])
        harness.complete(record, 1, 0, payload)
        self.assertEqual(record["label_candidate_text"], "手工修正候选")
        self.assertEqual(record["treatment"], "")
        self.assertEqual(record["sample_id"], "original")
        self.assertEqual(record["label_ocr"]["text"], "在途旧OCR")
        self.assertTrue(record["reviewed"])


class LabelOCRContractTests(unittest.TestCase):
    def test_crop_word_boxes_return_original_pixels_and_keep_raw_text(self):
        import label_ocr
        rgb = np.zeros((800, 1000, 3), np.uint8)
        raw = {"status": "ok", "text": "药 剂 Ａ\n１００ mg／L", "language": "zh-Hans-CN",
               "lines": [{"text": "药 剂 Ａ", "words": [{"text": "药剂", "box": [30, 60, 90, 30]},
                                                          {"text": "Ａ", "box": [150, 60, 30, 30]}]},
                         {"text": "１００ mg／L", "words": []}]}
        with patch.object(label_ocr, "_invoke", return_value=raw) as invoke:
            result = label_ocr.recognize_label(rgb, region=[100, 200, 300, 300])
        self.assertEqual(invoke.call_count, 1)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["region"], [100, 200, 300, 300])
        self.assertEqual(result["raw_text"], raw["text"])
        self.assertEqual(result["text"], "药剂 A 100 mg/L")
        self.assertFalse(result["reviewed"])
        np.testing.assert_allclose(result["lines"][0]["words"][0]["box"], [110, 220, 30, 10])

    def test_blank_recognition_produces_no_text_candidate(self):
        import label_ocr
        rgb = np.zeros((80, 100, 3), np.uint8)
        with patch.object(label_ocr, "_invoke", return_value={"status": "ok", "text": " \n.,?!", "lines": []}):
            result = label_ocr.recognize_label(rgb)
        self.assertEqual(result["status"], "no_text")
        self.assertEqual(result["text"], "")
        self.assertTrue(result["warnings"])

    def test_unavailable_engine_cannot_create_false_label(self):
        import label_ocr
        rgb = np.zeros((80, 100, 3), np.uint8)
        with patch.object(label_ocr, "_invoke", return_value={"status": "unavailable", "text": "untrusted stray text"}):
            result = label_ocr.recognize_label(rgb)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["text"], "")
        self.assertFalse(result["reviewed"])

    def test_invalid_crop_fails_before_invoking_external_ocr(self):
        import label_ocr
        rgb = np.zeros((80, 100, 3), np.uint8)
        with patch.object(label_ocr, "_invoke") as invoke:
            for bad in ([-1, 0, 20, 20], [1, 2, 1, 20], [0, 0, 101, 50],
                        [0, 0, 5, 5], [0, 0, float("nan"), 20], [0, 0, 20]):
                with self.subTest(region=bad), self.assertRaises(ValueError):
                    label_ocr.recognize_label(rgb, region=bad)
            self.assertFalse(invoke.called)


class LabelSessionTests(unittest.TestCase):
    def test_ocr_origin_and_number_high_water_survive_portable_session(self):
        from export_results import export_batch, load_session, LABEL_FIELDS
        from leaf_analysis import AnalysisSettings, analyze
        from test_analysis import sample_data
        rgb, leaf, lesions, midrib = sample_data()
        settings = AnalysisSettings(vein_exclusion_px=0, edge_exclusion_px=0)
        result = analyze(rgb, settings, midrib=midrib, leaf_override=leaf, lesion_override=lesions)
        record = dict(path="source.jpg", source_path="source.jpg", rgb=rgb, result=result,
                      settings=settings, midrib=midrib, reviewed=True, ck_side="right",
                      leaf_override=leaf, lesion_override=lesions)
        apply_label(record, "药剂A 100 mg/L", [record], confirmed=True, source="manual_label")
        record.update(label_ocr={"text": "药剂A 100 mg/L", "raw_text": "药剂Ａ\n100 mg/L",
                                 "status": "ok", "reviewed": False},
                      label_region=[1, 2, 30, 40], metadata_manual=True,
                      label_number_ledger={record["label_key"]: 5})
        with tempfile.TemporaryDirectory(prefix="label_roundtrip_") as directory:
            exported = export_batch([record], directory)
            restored = load_session(Path(exported) / "session.json")
            self.assertEqual(len(restored), 1)
            after = restored[0]
            for field in LABEL_FIELDS:
                if field in record:
                    self.assertEqual(after.get(field), record[field], field)
            self.assertEqual(after["sample_id"], record["sample_id"])
            self.assertTrue(after["reviewed"])
            self.assertEqual(after["label_number_ledger"], record["label_number_ledger"])
            incoming = {}
            apply_label(incoming, record["label_text"], [after, incoming], ledger=after["label_number_ledger"])
            self.assertEqual(incoming["replicate_index"], 6)
            with (Path(exported) / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["标签核对状态"], "已核对")
            self.assertEqual(row["标签R编号"], "1")
            self.assertEqual(row["OCR候选"], record["label_ocr"]["text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
