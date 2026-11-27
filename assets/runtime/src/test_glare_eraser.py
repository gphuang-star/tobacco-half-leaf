"""Purple-only erasing policy and direct mouse-handler regressions.

Glare candidates are supplied explicitly to isolate UI policy from detector
accuracy. All area computations still use the production analysis function.
"""
from __future__ import annotations

import copy
from types import MethodType, SimpleNamespace
import unittest

import numpy as np

from leaf_analysis import AnalysisSettings, analyze


def make_record():
    rgb = np.zeros((81, 81, 3), np.uint8)
    rgb[5:76, 5:76] = (55, 130, 35)
    leaf = np.zeros((81, 81), bool)
    leaf[5:76, 5:76] = True
    lesions = np.zeros_like(leaf)
    lesions[20:30, 55:65] = True
    lesions[40:45, 55:61] = True  # CK 130, including nonpurple disease
    lesions[20:30, 20:25] = True
    lesions[40:44, 20:25] = True  # treatment 70
    glare = np.zeros_like(leaf)
    glare[20:30, 55:60] = True  # CK candidate disease 50
    glare[20:30, 20:23] = True  # treatment candidate disease 30
    glare[55:60, 55:60] = True  # 25 purple healthy pixels
    rec = dict(path="C:/source/leaf.png", rgb=rgb,
               settings=AnalysisSettings(min_spot_area=1, vein_exclusion_px=0, edge_exclusion_px=0),
               leaf_override=leaf, lesion_override=lesions, false_positive_override=None,
               exclusion_override=None, midrib=[[40., 5.], [40., 75.]], midrib_mode="polyline",
               ck_side="right", reviewed=True, photo_name_confirmed=True, pending=False,
               sample_id="A_R1", treatment="A", undo=[], _fixed_glare=glare)
    rec["result"] = recompute(rec)
    return rec


def recompute(rec):
    result = analyze(rec["rgb"], rec["settings"], midrib=rec["midrib"],
                     midrib_mode=rec["midrib_mode"], ck_side=rec["ck_side"],
                     leaf_override=rec["leaf_override"], lesion_override=rec["lesion_override"],
                     false_positive_override=rec["false_positive_override"],
                     exclusion_override=rec["exclusion_override"])
    result.glare_mask = rec["_fixed_glare"].copy()
    return result


class GlareEraserPolicyTests(unittest.TestCase):
    def test_one_click_erases_both_halves_only_on_current_photo_and_one_undo_restores_all(self):
        from reflection_tools import erase_glare, undo_last_correction
        current, other = make_record(), make_record()
        other["_fixed_glare"][:] = False
        other["result"] = recompute(other)
        source = current["rgb"].copy()
        baseline = current["result"]
        self.assertTrue(erase_glare(current))
        self.assertEqual(len(current["undo"]), 1)
        self.assertTrue(current["photo_name_confirmed"])
        # A stale pre-analysis result must not make a second click add history.
        self.assertFalse(erase_glare(current))
        self.assertEqual(len(current["undo"]), 1)
        current["result"] = recompute(current)
        self.assertEqual(current["result"].metrics["ck_lesion_px"], 80)
        self.assertEqual(current["result"].metrics["treatment_lesion_px"], 40)
        self.assertEqual(current["result"].metrics["reflection_corrected_total_px"], 80)
        for name in ("ck_mask", "treatment_mask", "leaf_mask"):
            np.testing.assert_array_equal(getattr(current["result"], name), getattr(baseline, name))
        self.assertTrue(current["result"].lesion_mask[24, 62])
        self.assertTrue(current["result"].lesion_mask[42, 57])
        self.assertTrue(current["result"].lesion_mask[24, 24])
        self.assertIsNone(other["false_positive_override"])
        self.assertIsNone(other["exclusion_override"])
        self.assertFalse(erase_glare(other))
        self.assertFalse(other["undo"])
        self.assertEqual(other["result"].metrics["ck_lesion_px"], 130)
        self.assertTrue(undo_last_correction(current))
        self.assertIsNone(current["false_positive_override"])
        self.assertIsNone(current["exclusion_override"])
        restored = recompute(current)
        np.testing.assert_array_equal(restored.lesion_mask, baseline.lesion_mask)
        np.testing.assert_array_equal(current["rgb"], source)

    def test_only_unresolved_purple_is_erasable_with_saved_and_unrecomputed_marks(self):
        from reflection_tools import erasable_glare_mask
        rec = make_record()
        healthy_raw = np.zeros((81, 81), bool)
        healthy_raw[20:22, 20:23] = True
        unknown_raw = np.zeros_like(healthy_raw)
        unknown_raw[20:22, 55:60] = True
        healthy_saved = np.zeros_like(healthy_raw)
        healthy_saved[22:24, 20:23] = True
        unknown_saved = np.zeros_like(healthy_raw)
        unknown_saved[22:24, 55:60] = True
        rec["false_positive_override"] = healthy_raw
        rec["exclusion_override"] = unknown_raw
        rec["result"].false_positive_mask = healthy_saved
        rec["result"].excluded_mask = unknown_saved
        expected = rec["_fixed_glare"] & ~(healthy_raw | unknown_raw | healthy_saved | unknown_saved)
        result = erasable_glare_mask(rec)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.dtype(bool))
        self.assertFalse(np.any(result & ~rec["result"].leaf_mask))

    def test_one_click_does_not_reclassify_unknown_pixels_or_change_existing_exclusion_area(self):
        from reflection_tools import erase_glare
        rec = make_record()
        unknown = np.zeros((81, 81), bool)
        unknown[20:22, 55:60] = True
        rec["exclusion_override"] = unknown
        rec["result"] = recompute(rec)
        before_area = rec["result"].metrics["ck_leaf_px"]
        self.assertTrue(erase_glare(rec))
        np.testing.assert_array_equal(rec["exclusion_override"], unknown)
        self.assertFalse(np.any(rec["false_positive_override"] & unknown))
        result = recompute(rec)
        self.assertEqual(result.metrics["excluded_total_px"], 10)
        self.assertEqual(result.metrics["ck_leaf_px"], before_area)
        self.assertEqual(result.metrics["reflection_corrected_total_px"], 70)

    def test_continuous_brush_capsule_erases_only_crossed_purple_and_blank_stroke_is_noop(self):
        from reflection_tools import brush_stroke_mask, erase_glare
        rec = make_record()
        blank = brush_stroke_mask((81, 81), (30, 45), (45, 45), 2)
        self.assertFalse(erase_glare(rec, region=blank))
        self.assertFalse(rec["undo"])
        self.assertIsNone(rec["false_positive_override"])
        stroke = brush_stroke_mask((81, 81), (15, 24), (66, 24), 2)
        self.assertTrue(stroke[24, 15:67].all())
        self.assertEqual(stroke.shape, (81, 81))
        self.assertTrue(erase_glare(rec, region=stroke))
        np.testing.assert_array_equal(rec["false_positive_override"], stroke & rec["_fixed_glare"])
        result = recompute(rec)
        self.assertTrue(result.lesion_mask[24, 62])
        self.assertTrue(result.lesion_mask[24, 24])
        self.assertFalse(result.lesion_mask[24, 56])
        self.assertFalse(result.lesion_mask[24, 21])
        self.assertTrue(result.lesion_mask[20, 56])  # purple outside brush remains
        click = brush_stroke_mask((81, 81), (56, 24), (56, 24), 2)
        self.assertTrue(click[24, 56])
        self.assertGreater(int(click.sum()), 1)


class Var:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class GlareEraserHandlerTests(unittest.TestCase):
    def harness(self):
        from app import LeafApp
        from glare_ui import ReflectionSelectionMixin
        first, other = make_record(), make_record()
        other["_fixed_glare"][:] = False
        other["result"] = recompute(other)
        app = ReflectionSelectionMixin()
        app.current, app.records = first, [first, other]
        app.reflection_selection = None
        app._reflection_gesture = app._glare_erase_gesture = None
        app._painting, app._last_point, app._pan_start = False, None, None
        app.scale, app.offset, app.view_transform = 1., (0., 0.), None
        app.tool, app.view, app.status = Var(), Var("反光检查"), Var()
        app.reviewed, app.selection_status, app.brush_size = Var(True), Var(), Var(2)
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
        app.set_glare_eraser()
        return app, first, other, jobs

    def test_single_click_erases_immediately_on_release_with_one_undo_and_repeating_is_noop(self):
        from app import LeafApp
        app, first, _, jobs = self.harness()
        before = copy.deepcopy(first["result"].metrics)
        event = SimpleNamespace(x=56., y=24., state=0)
        LeafApp.canvas_press(app, event)
        self.assertIsNone(first["false_positive_override"])
        self.assertFalse(first["undo"])
        self.assertFalse(jobs)
        self.assertTrue(app._glare_erase_gesture["mask"].any())
        LeafApp.canvas_release(app, event)
        self.assertEqual(len(jobs), 1)
        self.assertIs(jobs[0], first)
        self.assertEqual(len(first["undo"]), 1)
        self.assertTrue(first["false_positive_override"][24, 56])
        self.assertLess(first["result"].metrics["ck_lesion_px"], before["ck_lesion_px"])
        self.assertEqual(first["result"].metrics["ck_leaf_px"], before["ck_leaf_px"])
        self.assertIsNone(app._glare_erase_gesture)
        self.assertTrue(first["photo_name_confirmed"])
        LeafApp.canvas_press(app, event)
        LeafApp.canvas_release(app, event)
        self.assertEqual(len(first["undo"]), 1)
        self.assertEqual(len(jobs), 1)
        LeafApp.undo_paint(app)
        self.assertIsNone(first["false_positive_override"])
        self.assertIsNone(first["exclusion_override"])
        self.assertEqual(first["result"].metrics["ck_lesion_px"], before["ck_lesion_px"])

    def test_rotated_panned_drag_maps_to_a_continuous_source_stroke_and_only_one_history_entry(self):
        from app import LeafApp
        from orientation import tip_down_transform
        from reflection_tools import brush_stroke_mask
        app, first, _, jobs = self.harness()
        app.scale, app.offset = .75, (30., -5.)
        app.view_transform = tip_down_transform((81, 81), [[10, 40], [70, 40]])
        source_points = [(56, 21), (56, 24), (56, 28)]
        events = [SimpleNamespace(x=app.to_canvas(p)[0], y=app.to_canvas(p)[1], state=0)
                  for p in source_points]
        LeafApp.canvas_press(app, events[0])
        app.brush_size.set(20)  # radius remains the value sampled at mouse-down
        for event in events[1:]:
            LeafApp.canvas_drag(app, event)
        self.assertIsNone(first["false_positive_override"])
        self.assertFalse(first["undo"])
        self.assertFalse(jobs)
        LeafApp.canvas_release(app, events[-1])
        expected = brush_stroke_mask((81, 81), source_points[0], source_points[-1], 2) & first["_fixed_glare"]
        np.testing.assert_array_equal(first["false_positive_override"], expected)
        self.assertEqual(len(first["undo"]), 1)
        self.assertEqual(len(jobs), 1)
        self.assertTrue(first["result"].lesion_mask[24, 62])
        self.assertTrue(first["result"].lesion_mask[24, 21])

    def test_pending_and_image_switch_cancel_strokes_and_one_click_acts_on_current_photo_only(self):
        from app import LeafApp
        app, first, other, jobs = self.harness()
        event = SimpleNamespace(x=56., y=24., state=0)
        first["pending"] = True
        LeafApp.canvas_press(app, event)
        LeafApp.canvas_release(app, event)
        self.assertIsNone(app._glare_erase_gesture)
        self.assertFalse(jobs)
        first["pending"] = False
        LeafApp.canvas_press(app, event)
        first["pending"] = True
        LeafApp.canvas_drag(app, event)
        LeafApp.canvas_release(app, event)
        self.assertIsNone(app._glare_erase_gesture)
        self.assertIsNone(first["false_positive_override"])
        first["pending"] = False
        LeafApp.canvas_press(app, event)
        LeafApp.select_record(app, other)
        self.assertIsNone(app._glare_erase_gesture)
        LeafApp.canvas_release(app, event)
        self.assertFalse(jobs)
        self.assertIsNone(first["false_positive_override"])
        self.assertIsNone(other["false_positive_override"])
        app.erase_all_glare()
        self.assertFalse(jobs)
        self.assertFalse(other["undo"])
        LeafApp.select_record(app, first)
        app.erase_all_glare()
        self.assertEqual(len(jobs), 1)
        self.assertIs(jobs[0], first)
        self.assertEqual(first["result"].metrics["ck_lesion_px"], 80)
        self.assertEqual(first["result"].metrics["treatment_lesion_px"], 40)
        self.assertIsNone(other["false_positive_override"])
        app.erase_all_glare()
        self.assertEqual(len(jobs), 1)
        self.assertEqual(len(first["undo"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
