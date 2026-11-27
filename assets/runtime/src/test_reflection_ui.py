"""Per-image reflection editing invariants; no classifier-accuracy claims.

Synthetic masks isolate measured area policy and reversible UI interactions.
No desktop input or new dependency is required.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from leaf_analysis import AnalysisSettings, analyze


def make_record():
    rgb = np.zeros((81, 81, 3), np.uint8)
    rgb[5:76, 5:76] = (55, 130, 35)
    leaf = np.zeros((81, 81), bool)
    leaf[5:76, 5:76] = True
    lesions = np.zeros_like(leaf)
    lesions[20:30, 55:65] = True  # CK 100
    lesions[20:25, 20:25] = True  # treatment 25
    rec = dict(path="C:/source/leaf.png", rgb=rgb,
               settings=AnalysisSettings(min_spot_area=1, vein_exclusion_px=0, edge_exclusion_px=0),
               midrib=[[40., 5.], [40., 75.]], midrib_mode="polyline", ck_side="right",
               leaf_override=leaf, lesion_override=lesions, exclusion_override=None,
               false_positive_override=None, reviewed=True, photo_name_confirmed=True,
               sample_id="A_R1", treatment="A", pending=False, undo=[])
    rec["result"] = recompute(rec)
    return rec


def recompute(rec):
    return analyze(rec["rgb"], rec["settings"], midrib=rec["midrib"],
                   midrib_mode=rec.get("midrib_mode", "polyline"), ck_side=rec["ck_side"],
                   leaf_override=rec.get("leaf_override"), lesion_override=rec.get("lesion_override"),
                   exclusion_override=rec.get("exclusion_override"),
                   false_positive_override=rec.get("false_positive_override"))


def selected_ck():
    mask = np.zeros((81, 81), bool)
    mask[20:30, 55:60] = True  # 50 candidate lesion pixels
    return mask


class ReflectionMeasurementTests(unittest.TestCase):
    def test_false_positive_only_reduces_lesions_and_keeps_source_and_raw_candidates(self):
        rec = make_record()
        baseline = rec["result"]
        correction = selected_ck()
        correction[40:42, 55:60] = True  # ten healthy pixels, not ten corrections
        rec["false_positive_override"] = correction
        saved_rgb = rec["rgb"].copy()
        saved_correction = correction.copy()
        result = recompute(rec)
        self.assertFalse(baseline.false_positive_mask.any())
        np.testing.assert_array_equal(result.ck_mask, baseline.ck_mask)
        np.testing.assert_array_equal(result.treatment_mask, baseline.treatment_mask)
        self.assertEqual(result.metrics["ck_leaf_px"], baseline.metrics["ck_leaf_px"])
        self.assertEqual(result.metrics["ck_lesion_px"], 50)
        self.assertEqual(result.metrics["treatment_lesion_px"], 25)
        self.assertAlmostEqual(result.metrics["efficacy_percent"], 50)
        self.assertEqual(result.metrics["ck_reflection_corrected_px"], 50)
        self.assertEqual(result.metrics["reflection_corrected_total_px"], 50)
        self.assertEqual(int(result.false_positive_mask.sum()), 60)
        np.testing.assert_array_equal(result.raw_lesion_mask, baseline.raw_lesion_mask)
        np.testing.assert_array_equal(rec["rgb"], saved_rgb)
        np.testing.assert_array_equal(correction, saved_correction)

    def test_unreadable_and_false_positive_overlap_does_not_double_count_actual_corrections(self):
        rec = make_record()
        baseline = rec["result"]
        rec["false_positive_override"] = selected_ck()
        rec["exclusion_override"] = np.zeros((81, 81), bool)
        rec["exclusion_override"][20:24, 55:60] = True  # 20 within the 50 confirmed pixels
        result = recompute(rec)
        self.assertEqual(result.metrics["ck_excluded_px"], 20)
        self.assertEqual(result.metrics["ck_leaf_px"], baseline.metrics["ck_leaf_px"] - 20)
        self.assertEqual(result.metrics["ck_reflection_corrected_px"], 30)
        self.assertEqual(result.metrics["reflection_corrected_total_px"], 30)
        self.assertEqual(result.metrics["ck_lesion_px"], 50)
        self.assertTrue(np.any(result.false_positive_mask & result.excluded_mask))
        np.testing.assert_array_equal(result.raw_lesion_mask, baseline.raw_lesion_mask)
        # Removing only the unreadable mark retains the previous healthy decision.
        rec["exclusion_override"] = None
        restored_area = recompute(rec)
        self.assertEqual(restored_area.metrics["ck_leaf_px"], baseline.metrics["ck_leaf_px"])
        self.assertEqual(restored_area.metrics["ck_lesion_px"], 50)
        rec["false_positive_override"] = None
        cleared = recompute(rec)
        np.testing.assert_array_equal(cleared.lesion_mask, baseline.lesion_mask)

    def test_manual_masks_are_clipped_to_leaf_and_divider_without_mutating_inputs(self):
        rec = make_record()
        correction = selected_ck()
        correction[:4] = True
        correction[:, 40] = True
        correction.setflags(write=False)
        rec["false_positive_override"] = correction
        result = recompute(rec)
        expected = correction & (rec["result"].ck_mask | rec["result"].treatment_mask)
        np.testing.assert_array_equal(result.false_positive_mask, expected)
        self.assertFalse(result.false_positive_mask[0, 0])
        self.assertFalse(result.false_positive_mask[30, 40])
        self.assertEqual(result.false_positive_mask.dtype, np.dtype(bool))
        self.assertEqual(result.metrics["reflection_corrected_total_px"], 50)


class ReflectionSelectionTests(unittest.TestCase):
    def test_component_click_selects_one_region_and_never_clamps_an_outside_click(self):
        from reflection_tools import select_component
        candidates = np.zeros((81, 81), bool)
        candidates[10:20, 10:20] = True
        candidates[40:55, 50:65] = True
        saved = candidates.copy()
        chosen = select_component(candidates, (15, 15))
        self.assertEqual(int(chosen.sum()), 100)
        self.assertFalse(chosen[45, 55])
        for point in ((-1, 15), (81, 45), (30, 30)):
            self.assertFalse(select_component(candidates, point).any())
        fallback = np.zeros_like(candidates)
        fallback[25:30, 25:30] = True
        self.assertEqual(int(select_component(candidates, (27, 27), fallback_mask=fallback).sum()), 25)
        np.testing.assert_array_equal(candidates, saved)

    def test_display_rectangle_maps_all_four_vertices_through_affine_inverse(self):
        from reflection_tools import display_polygon_to_source, polygon_mask
        from orientation import tip_down_transform
        transform = tip_down_transform((81, 81), [[10, 10], [70, 60]])
        scale, offset = .5, (7., 11.)
        canvas = np.array([[23., 25.], [38., 25.], [38., 40.], [23., 40.]])
        displayed = (canvas - offset) / scale
        homogeneous = np.column_stack((displayed, np.ones(len(displayed))))
        expected = homogeneous @ np.asarray(transform["inverse"]).T
        source = display_polygon_to_source(canvas.tolist(), scale=scale, offset=offset, inverse=transform["inverse"])
        np.testing.assert_allclose(source, expected, atol=1e-8)
        chosen = polygon_mask((81, 81), source)
        center = np.rint(expected.mean(axis=0)).astype(int)
        self.assertTrue(chosen[center[1], center[0]])
        self.assertFalse(chosen[0, 0])
        # Mapping just the drag's opposite corners cannot represent this polygon.
        self.assertGreater(abs(expected[1, 1] - expected[0, 1]), 1)

    def test_polygon_at_canvas_boundary_is_clipped_and_respects_leaf(self):
        from reflection_tools import polygon_mask
        leaf = make_record()["result"].leaf_mask
        chosen = polygon_mask(leaf.shape, [[-20, -20], [30, -20], [30, 30], [-20, 30]], leaf_mask=leaf)
        self.assertEqual(chosen.shape, leaf.shape)
        self.assertEqual(int(chosen.sum()), 26 * 26)
        self.assertFalse(np.any(chosen & ~leaf))
        self.assertFalse(polygon_mask(leaf.shape, [[-20, -20], [-10, -20], [-10, -10], [-20, -10]]).any())

    def test_selection_preview_combination_does_not_mutate_input_masks(self):
        from reflection_tools import combine_selection
        current = selected_ck()
        incoming = np.zeros_like(current)
        incoming[22:25, 58:63] = True
        current_copy, incoming_copy = current.copy(), incoming.copy()
        combined = combine_selection(current, incoming, operation="add")
        self.assertTrue(combined[24, 62])
        subtracted = combine_selection(combined, incoming, operation="subtract")
        self.assertFalse(subtracted[24, 62])
        np.testing.assert_array_equal(current, current_copy)
        np.testing.assert_array_equal(incoming, incoming_copy)
        replaced = combine_selection(current, incoming, operation="replace")
        replaced[:] = False
        np.testing.assert_array_equal(incoming, incoming_copy)

    def test_reclassification_and_single_undo_restore_both_original_overrides(self):
        from reflection_tools import apply_selection, undo_last_correction
        rec = make_record()
        selection = selected_ck()
        self.assertTrue(apply_selection(rec, selection, action="unreadable"))
        rec["result"] = recompute(rec)
        unknown_before = rec["exclusion_override"].copy()
        healthy_before = None if rec["false_positive_override"] is None else rec["false_positive_override"].copy()
        self.assertTrue(apply_selection(rec, selection, action="false_positive"))
        corrected = recompute(rec)
        self.assertEqual(corrected.metrics["excluded_total_px"], 0)
        self.assertEqual(corrected.metrics["reflection_corrected_total_px"], 50)
        self.assertEqual(rec["undo"][-1][0], "reflection_pair")
        self.assertTrue(undo_last_correction(rec))
        np.testing.assert_array_equal(rec["exclusion_override"], unknown_before)
        if healthy_before is None:
            self.assertIsNone(rec["false_positive_override"])
        else:
            np.testing.assert_array_equal(rec["false_positive_override"], healthy_before)
        restored = recompute(rec)
        self.assertEqual(restored.metrics["excluded_total_px"], 50)
        self.assertEqual(restored.metrics["reflection_corrected_total_px"], 0)
        self.assertTrue(undo_last_correction(rec))
        self.assertIsNone(rec["exclusion_override"])
        self.assertIsNone(rec["false_positive_override"])
        self.assertTrue(rec["photo_name_confirmed"])

    def test_restore_clears_both_classes_only_on_current_image_and_keeps_legacy_undo(self):
        from reflection_tools import apply_selection, undo_last_correction
        first, other = make_record(), make_record()
        selection = selected_ck()
        apply_selection(first, selection, action="false_positive")
        first["result"] = recompute(first)
        self.assertIsNone(other["false_positive_override"])
        self.assertIsNone(other["exclusion_override"])
        self.assertFalse(other["undo"])
        self.assertTrue(apply_selection(first, selection, action="restore"))
        restored = recompute(first)
        np.testing.assert_array_equal(restored.lesion_mask, other["result"].lesion_mask)
        other["undo"] = [("lesion_override", None)]
        self.assertFalse(undo_last_correction(other))
        self.assertEqual(other["undo"], [("lesion_override", None)])


class ReflectionSessionTests(unittest.TestCase):
    def test_project_roundtrip_keeps_both_overrides_raw_candidates_and_clear_restores_original(self):
        from export_results import export_batch, load_session
        from reflection_tools import apply_selection
        rec = make_record()
        baseline = rec["result"]
        rec["false_positive_override"] = selected_ck()
        rec["exclusion_override"] = np.zeros((81, 81), bool)
        rec["exclusion_override"][20:24, 55:60] = True
        rec["result"] = recompute(rec)
        with tempfile.TemporaryDirectory(prefix="reflection_session_") as directory:
            target = Path(export_batch([rec], directory))
            restored = load_session(target / "session.json")[0]
            for key in ("false_positive_override", "exclusion_override"):
                np.testing.assert_array_equal(restored[key], rec[key])
            for key in ("false_positive_mask", "excluded_mask", "raw_lesion_mask", "lesion_mask"):
                np.testing.assert_array_equal(getattr(restored["result"], key), getattr(rec["result"], key))
            self.assertEqual(restored["result"].metrics["reflection_corrected_total_px"], 30)
            apply_selection(restored, restored["result"].leaf_mask, action="restore")
            cleared = recompute(restored)
            np.testing.assert_array_equal(cleared.lesion_mask, baseline.lesion_mask)

    def test_legacy_project_without_false_positive_fields_loads_with_empty_confirmation_mask(self):
        from export_results import export_batch, load_session
        rec = make_record()
        with tempfile.TemporaryDirectory(prefix="legacy_reflection_") as directory:
            target = Path(export_batch([rec], directory))
            path = target / "session.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            item = manifest["images"][0]
            item.pop("has_false_positive_override", None)
            for key in ("ck_reflection_corrected_px", "treatment_reflection_corrected_px",
                        "reflection_corrected_total_px", "manual_reflection_correction"):
                item["metrics"].pop(key, None)
            mask_path = target / item["folder"] / "masks.npz"
            with np.load(mask_path, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in archive.files
                          if key not in {"false_positive_mask", "false_positive_override"}}
            np.savez_compressed(mask_path, **arrays)
            item["masks_sha256"] = hashlib.sha256(mask_path.read_bytes()).hexdigest()
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            restored = load_session(path)[0]
            self.assertIsNone(restored.get("false_positive_override"))
            self.assertFalse(restored["result"].false_positive_mask.any())
            self.assertEqual(restored["result"].metrics["reflection_corrected_total_px"], 0)
            np.testing.assert_array_equal(restored["result"].lesion_mask, rec["result"].lesion_mask)


class Var:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class ReflectionHandlerTests(unittest.TestCase):
    def harness(self, mode="point"):
        from app import LeafApp
        from glare_ui import ReflectionSelectionMixin
        from types import MethodType
        first, other = make_record(), make_record()
        first["result"].glare_mask = selected_ck()
        first["result"].glare_mask[40:45, 20:25] = True
        other["result"].glare_mask[:] = False
        app = ReflectionSelectionMixin()
        app.current, app.records = first, [first, other]
        app.reflection_selection = None
        app._reflection_gesture = None
        app.scale, app.offset, app.view_transform = 1., (0., 0.), None
        app.tool, app.view, app.status = Var(), Var("反光检查"), Var()
        app.reviewed, app.selection_status = Var(True), Var()
        app.sample_id, app.treatment, app.label_candidate, app.midrib_mode = Var(), Var(), Var(), Var()
        app.canvas = SimpleNamespace(configure=lambda **kw: None, focus_set=lambda: None)
        app.request_render = lambda: None
        app._update_metrics, app._update_label_status = lambda: None, lambda: None
        app._candidate_value = LeafApp._candidate_value
        app.param_vars = {}
        app.to_image = MethodType(LeafApp.to_image, app)
        app.to_canvas = MethodType(LeafApp.to_canvas, app)
        jobs = []

        def submit(rec):
            jobs.append(rec)
            rec["result"] = recompute(rec)

        app.submit_analysis = submit
        app.set_reflection_tool(mode)
        return app, first, other, jobs

    def test_point_preview_cancel_and_confirm_only_change_the_current_record_after_confirmation(self):
        from app import LeafApp
        app, first, other, jobs = self.harness()
        before = copy.deepcopy(first["result"].metrics)
        event = SimpleNamespace(x=56., y=21., state=0)
        self.assertTrue(app.reflection_press(event))
        self.assertEqual(int(app.reflection_selection.sum()), 50)
        self.assertFalse(app.reflection_selection[42, 22])
        self.assertEqual(first["result"].metrics, before)
        self.assertIsNone(first["false_positive_override"])
        self.assertIsNone(first["exclusion_override"])
        self.assertTrue(first["reviewed"])
        self.assertFalse(jobs)
        app.cancel_reflection_selection()
        self.assertIsNone(app.reflection_selection)
        self.assertEqual(first["result"].metrics, before)
        app.reflection_press(SimpleNamespace(x=-5., y=21., state=0))
        self.assertIsNone(app.reflection_selection)
        app.reflection_press(event)
        app.confirm_reflection("false_positive")
        self.assertEqual(len(jobs), 1)
        self.assertIs(jobs[0], first)
        self.assertEqual(first["result"].metrics["ck_lesion_px"], 50)
        self.assertEqual(first["result"].metrics["ck_leaf_px"], before["ck_leaf_px"])
        self.assertIsNone(app.reflection_selection)
        self.assertTrue(first["photo_name_confirmed"])
        self.assertFalse(first["reviewed"])
        self.assertIsNone(other["false_positive_override"])
        self.assertIsNone(other["exclusion_override"])
        app.cancel_reflection_selection()
        self.assertEqual(first["result"].metrics["ck_lesion_px"], 50)
        LeafApp.undo_paint(app)
        self.assertIsNone(first["false_positive_override"])
        self.assertIsNone(first["exclusion_override"])
        self.assertEqual(first["result"].metrics["ck_lesion_px"], 100)

    def test_rectangle_and_lasso_preview_use_display_polygon_and_switching_images_discards_the_gesture(self):
        from app import LeafApp
        from orientation import tip_down_transform
        from reflection_tools import display_polygon_to_source, polygon_mask
        vertices = [(25., 25.), (40., 25.), (40., 40.), (25., 40.)]
        for mode in ("rectangle", "lasso"):
            with self.subTest(mode=mode):
                app, first, other, jobs = self.harness(mode)
                app.scale, app.offset = .5, (5., 7.)
                app.view_transform = tip_down_transform(first["rgb"].shape[:2], [[5, 10], [70, 65]])
                metrics = copy.deepcopy(first["result"].metrics)
                app.reflection_press(SimpleNamespace(x=25., y=25., state=0))
                path = [vertices[2]] if mode == "rectangle" else vertices[1:]
                for x, y in path:
                    app.reflection_drag(SimpleNamespace(x=x, y=y, state=0))
                last = vertices[2] if mode == "rectangle" else vertices[0]
                app.reflection_release(SimpleNamespace(x=last[0], y=last[1], state=0))
                expected = polygon_mask(first["result"].leaf_mask.shape,
                                        display_polygon_to_source(vertices, scale=app.scale, offset=app.offset,
                                                                  inverse=app.view_transform["inverse"]),
                                        leaf_mask=first["result"].leaf_mask)
                self.assertTrue(expected.any())
                np.testing.assert_array_equal(app.reflection_selection, expected)
                self.assertEqual(first["result"].metrics, metrics)
                self.assertIsNone(first["false_positive_override"])
                self.assertIsNone(first["exclusion_override"])
                self.assertFalse(jobs)
                # A drag begun on A must not survive the normal switch to B.
                app.reflection_press(SimpleNamespace(x=25., y=25., state=0))
                app.reflection_drag(SimpleNamespace(x=40., y=40., state=0))
                LeafApp.select_record(app, other)
                self.assertIsNone(app.reflection_selection)
                self.assertIsNone(app._reflection_gesture)
                app.reflection_release(SimpleNamespace(x=40., y=40., state=0))
                app.confirm_reflection("unreadable")
                self.assertFalse(jobs)
                self.assertIsNone(other["false_positive_override"])
                self.assertIsNone(other["exclusion_override"])
                self.assertFalse(other["result"].glare_mask.any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
