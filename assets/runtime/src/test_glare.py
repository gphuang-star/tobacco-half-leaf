"""Reflection review invariants, independent of the detector's colour thresholds.

Tests check measurement policy and reversible edits, not detector accuracy.
The golden fixture was captured from the accepted pre-reflection backend.
Run with: python -m unittest -v test_glare
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from leaf_analysis import AnalysisSettings, analyze, make_overlay


BASE_MASKS = ("leaf_mask", "lesion_mask", "ck_mask", "treatment_mask")
AREA_FIELDS = ("ck_leaf_px", "treatment_leaf_px", "ck_lesion_px", "treatment_lesion_px",
               "ck_lesion_percent", "treatment_lesion_percent", "efficacy_percent",
               "normalized_efficacy_percent")


def settings(**changes):
    values = dict(sensitivity=0, min_spot_area=1, vein_exclusion_px=0, edge_exclusion_px=0)
    values.update(changes)
    return AnalysisSettings(**values)


def manual_fixture():
    rgb = np.zeros((81, 81, 3), np.uint8)
    rgb[5:76, 5:76] = (55, 130, 35)
    leaf = np.zeros((81, 81), bool)
    leaf[5:76, 5:76] = True
    lesions = np.zeros_like(leaf)
    lesions[20:30, 55:65] = True  # CK 100, tip points down
    lesions[20:25, 20:25] = True  # treatment 25
    return rgb, leaf, lesions, [[40., 5.], [40., 75.]]


def white_fixture():
    """True pale lesions and specular light cannot be identified by colour alone."""
    y, x = np.indices((121, 161))
    leaf = ((x - 80) / 65) ** 2 + ((y - 60) / 50) ** 2 <= 1
    rgb = np.zeros((121, 161, 3), np.uint8)
    rgb[leaf, 0] = (45 + x[leaf] % 15).astype(np.uint8)
    rgb[leaf, 1] = (125 + y[leaf] % 15).astype(np.uint8)
    rgb[leaf, 2] = (25 + x[leaf] % 9).astype(np.uint8)
    rgb[30:50, 100:125] = (248, 249, 249)
    rgb[60:70, 40:50] = (250, 250, 250)
    rgb[70:82, 100:115] = (190, 170, 135)
    rgb[35:42, 45:50] = (180, 165, 135)
    rgb[2:7, 2:7] = (255, 255, 255)  # bright background is not a leaf warning
    return rgb, [[80., 10.], [80., 110.]]


def run_manual(exclusion=None, **kwargs):
    rgb, leaf, lesions, midrib = manual_fixture()
    return analyze(rgb, kwargs.pop("settings", settings()), midrib=midrib,
                   leaf_override=leaf, lesion_override=lesions,
                   exclusion_override=exclusion, **kwargs)


class GlareMeasurementTests(unittest.TestCase):
    def test_default_retains_prechange_segmentation_and_pale_lesions(self):
        rgb, midrib = white_fixture()
        result = analyze(rgb, settings(), midrib=midrib)
        golden = {
            "leaf_mask": "3d04687fc27ef0925feac64f2e1fdb86b5d22b45806626a80f8d42f76deee568",
            "lesion_mask": "50d2501b2288d87fcba25cb93caaa86509284799af5b5af11b5dc24f1409374f",
            "ck_mask": "46879e5b8599210eba5a5303526e2bee954b8d5ede21d3a51ef675c183b3a707",
            "treatment_mask": "78fed8860502d7cffc40ed5854ed75dd7ec1dc64fefba528fe21bf3f06471391",
        }
        for name, digest in golden.items():
            self.assertEqual(hashlib.sha256(getattr(result, name).tobytes()).hexdigest(), digest, name)
        self.assertEqual(result.metrics["ck_lesion_px"], 672)
        self.assertEqual(result.metrics["treatment_lesion_px"], 127)
        self.assertAlmostEqual(result.metrics["efficacy_percent"], 81.10119047619048)
        self.assertTrue(result.glare_mask.any())
        self.assertTrue(np.any(result.glare_mask & result.lesion_mask))
        self.assertFalse(result.excluded_mask.any())
        self.assertTrue(result.metrics["quality_review_required"])
        self.assertTrue(result.metrics["quality_warnings"])
        self.assertEqual(result.metrics["excluded_total_px"], 0)
        self.assertFalse(np.any(result.glare_mask & ~result.leaf_mask))

    def test_glare_sensitivity_alters_no_measurement_without_explicit_exclusion(self):
        rgb, midrib = white_fixture()
        results = [analyze(rgb, settings(glare_sensitivity=value), midrib=midrib)
                   for value in (0, 50, 100)]
        for result in results[1:]:
            for name in BASE_MASKS:
                np.testing.assert_array_equal(getattr(result, name), getattr(results[0], name))
            for name in AREA_FIELDS:
                self.assertEqual(result.metrics[name], results[0].metrics[name])
            self.assertFalse(result.excluded_mask.any())

    def test_manual_exclusion_is_unknown_tissue_removed_from_both_numerators_and_areas(self):
        baseline = run_manual()
        exclusion = np.zeros((81, 81), bool)
        exclusion[20:30, 55:60] = True  # 50 CK lesion pixels
        result = run_manual(exclusion)
        self.assertEqual(result.metrics["ck_lesion_px"], 50)
        self.assertEqual(result.metrics["treatment_lesion_px"], 25)
        self.assertAlmostEqual(result.metrics["efficacy_percent"], 50)
        self.assertEqual(result.metrics["ck_leaf_px"], baseline.metrics["ck_leaf_px"] - 50)
        self.assertEqual(result.metrics["treatment_leaf_px"], baseline.metrics["treatment_leaf_px"])
        self.assertEqual(result.metrics["ck_excluded_px"], 50)
        self.assertEqual(result.metrics["treatment_excluded_px"], 0)
        self.assertEqual(result.metrics["excluded_total_px"], 50)
        self.assertTrue(result.metrics["quality_review_required"])
        self.assertEqual(result.metrics["measurement_scope"], "remaining_readable_area_after_manual_exclusion")
        self.assertTrue(any("候选估计" in w for w in result.warnings))
        self.assertFalse(np.any(result.excluded_mask & (result.ck_mask | result.treatment_mask | result.lesion_mask)))
        np.testing.assert_array_equal(result.leaf_mask, baseline.leaf_mask)
        np.testing.assert_array_equal(result.raw_lesion_mask, baseline.lesion_mask)

    def test_background_midrib_and_leaf_edges_are_not_counted_twice_as_manual_exclusion(self):
        exclusions = np.ones((81, 81), bool)
        options = settings(vein_exclusion_px=4, edge_exclusion_px=3)
        before = run_manual(settings=options)
        after = run_manual(exclusions, settings=options)
        expected = before.ck_mask | before.treatment_mask
        np.testing.assert_array_equal(after.excluded_mask, expected)
        self.assertEqual(after.metrics["ck_excluded_px"], int(before.ck_mask.sum()))
        self.assertEqual(after.metrics["treatment_excluded_px"], int(before.treatment_mask.sum()))
        self.assertEqual(after.metrics["excluded_total_px"], int(expected.sum()))
        self.assertFalse(after.lesion_mask.any())
        self.assertIsNone(after.metrics["efficacy_percent"])
        self.assertIsNone(after.metrics["normalized_efficacy_percent"])
        self.assertFalse(after.excluded_mask[0, 0])
        self.assertFalse(after.excluded_mask[40, 40])
        self.assertFalse(after.excluded_mask[5, 20])

    def test_only_background_or_midrib_marks_do_not_change_results(self):
        exclusion = np.zeros((81, 81), bool)
        exclusion[:4, :] = True
        exclusion[:, 40] = True
        before = run_manual()
        after = run_manual(exclusion)
        self.assertEqual(after.metrics["excluded_total_px"], 0)
        for name in BASE_MASKS:
            np.testing.assert_array_equal(getattr(after, name), getattr(before, name))

    def test_glare_statistics_are_not_erased_by_excluding_the_suggestions(self):
        rgb, midrib = white_fixture()
        baseline = analyze(rgb, settings(), midrib=midrib)
        excluded = analyze(rgb, settings(), midrib=midrib, exclusion_override=baseline.glare_mask)
        np.testing.assert_array_equal(excluded.glare_mask, baseline.glare_mask)
        self.assertEqual(excluded.metrics["ck_glare_px"], baseline.metrics["ck_glare_px"])
        self.assertEqual(excluded.metrics["treatment_glare_px"], baseline.metrics["treatment_glare_px"])
        self.assertEqual(excluded.metrics["excluded_total_px"], int(baseline.glare_mask.sum()))
        self.assertTrue(excluded.metrics["quality_review_required"])
        self.assertTrue(excluded.metrics["quality_warnings"])

    def test_zero_ck_after_exclusion_is_undefined_and_negative_values_are_preserved(self):
        exclude_ck = np.zeros((81, 81), bool)
        exclude_ck[20:30, 55:65] = True
        result = run_manual(exclude_ck)
        self.assertIsNone(result.metrics["efficacy_percent"])
        self.assertIsNone(result.metrics["normalized_efficacy_percent"])
        negative = run_manual(exclude_ck, ck_side="left")
        self.assertAlmostEqual(negative.metrics["efficacy_percent"], 100.0)
        exclude_most_ck = exclude_ck.copy()
        exclude_most_ck[20, 55:65] = False
        negative = run_manual(exclude_most_ck)
        self.assertEqual(negative.metrics["ck_lesion_px"], 10)
        self.assertAlmostEqual(negative.metrics["efficacy_percent"], -150)

    def test_exclusions_rotate_with_original_coordinates_and_side_mapping(self):
        rgb, leaf, lesions, midrib = manual_fixture()
        exclusion = np.zeros_like(leaf)
        exclusion[20:25, 55:60] = True
        original = run_manual(exclusion)
        rotated = analyze(np.ascontiguousarray(np.rot90(rgb)), settings(),
                          midrib=[[y, rgb.shape[1] - 1 - x] for x, y in midrib],
                          leaf_override=np.rot90(leaf), lesion_override=np.rot90(lesions),
                          exclusion_override=np.rot90(exclusion))
        for name in BASE_MASKS + ("excluded_mask", "glare_mask"):
            np.testing.assert_array_equal(np.rot90(getattr(original, name)), getattr(rotated, name))
        for name in AREA_FIELDS + ("ck_excluded_px", "treatment_excluded_px"):
            self.assertEqual(original.metrics[name], rotated.metrics[name])
        swapped = run_manual(exclusion, ck_side="left")
        self.assertEqual(swapped.metrics["treatment_excluded_px"], original.metrics["ck_excluded_px"])

    def test_full_resolution_masks_and_input_pixels_are_preserved(self):
        rgb = np.zeros((460, 630, 3), np.uint8)
        rgb[20:440, 20:610] = (55, 130, 35)
        rgb[80:120, 440:490] = (254, 254, 254)
        leaf = np.zeros(rgb.shape[:2], bool)
        leaf[20:440, 20:610] = True
        lesion = np.zeros_like(leaf)
        lesion[80:120, 440:490] = True
        exclusion = np.zeros_like(leaf)
        exclusion[80:100, 440:460] = True
        source_arrays = [rgb, leaf, lesion, exclusion]
        saved = [a.copy() for a in source_arrays]
        result = analyze(rgb, settings(max_image_size=200), midrib=[[315, 20], [315, 439]],
                         leaf_override=leaf, lesion_override=lesion, exclusion_override=exclusion)
        for name in BASE_MASKS + ("excluded_mask", "glare_mask", "raw_lesion_mask"):
            self.assertEqual(getattr(result, name).shape, leaf.shape)
            self.assertEqual(getattr(result, name).dtype, np.dtype(bool))
        self.assertEqual(result.metrics["ck_excluded_px"], 400)
        self.assertEqual(result.metrics["ck_lesion_px"], 1600)
        make_overlay(result, show_glare=True)
        for actual, expected in zip(source_arrays, saved):
            np.testing.assert_array_equal(actual, expected)

    def test_invalid_exclusion_shape_and_glare_sensitivity_fail_clearly(self):
        with self.assertRaises(ValueError):
            run_manual(np.zeros((80, 80), bool))
        for value in (-1, 101, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                run_manual(settings=settings(glare_sensitivity=value))


class GlareProjectTests(unittest.TestCase):
    def record(self, exclusion=True):
        rgb, midrib = white_fixture()
        raw_exclusion = np.zeros(rgb.shape[:2], bool) if exclusion else None
        if raw_exclusion is not None:
            raw_exclusion[:4] = True
            raw_exclusion[30:40, 100:110] = True
        options = settings(glare_sensitivity=70)
        result = analyze(rgb, options, midrib=midrib, exclusion_override=raw_exclusion)
        return {"path": "C:/原图/反光测试.png", "rgb": rgb, "result": result, "settings": options,
                "reviewed": True, "ck_side": "right", "midrib": midrib,
                "leaf_override": None, "lesion_override": None, "exclusion_override": raw_exclusion,
                "sample_id": "反光复核-01", "treatment": "药液A"}

    def test_new_project_restores_suggestions_raw_exclusion_and_quality_after_review(self):
        from export_results import export_batch, load_session
        record = self.record()
        with tempfile.TemporaryDirectory(prefix="glare_project_") as directory:
            folder = Path(export_batch([record], directory))
            restored = load_session(folder / "session.json")[0]
            self.assertTrue(restored["reviewed"])
            self.assertEqual(asdict(restored["settings"]), asdict(record["settings"]))
            np.testing.assert_array_equal(restored["exclusion_override"], record["exclusion_override"])
            for name in BASE_MASKS + ("glare_mask", "excluded_mask", "raw_lesion_mask"):
                np.testing.assert_array_equal(getattr(restored["result"], name), getattr(record["result"], name))
            self.assertTrue(restored["result"].metrics["quality_review_required"])
            self.assertTrue(restored["result"].metrics["quality_warnings"])
            self.assertTrue(any("候选估计" in w for w in restored["result"].warnings))
            self.assertTrue(list(folder.rglob("glare_mask.png")))
            self.assertTrue(list(folder.rglob("excluded_mask.png")))

    def test_clearing_reloaded_exclusion_restores_original_pale_lesions(self):
        from export_results import export_batch, load_session
        record = self.record()
        baseline = analyze(record["rgb"], record["settings"], midrib=record["midrib"])
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(export_batch([record], directory))
            restored = load_session(folder / "session.json")[0]
            result = analyze(restored["rgb"], restored["settings"], midrib=restored["midrib"],
                             leaf_override=restored["leaf_override"], lesion_override=restored["lesion_override"],
                             exclusion_override=None)
            for name in BASE_MASKS:
                np.testing.assert_array_equal(getattr(result, name), getattr(baseline, name))

    def test_legacy_project_without_new_masks_retains_numbers_and_gains_quality_hints(self):
        from export_results import export_batch, load_session
        record = self.record(exclusion=False)
        with tempfile.TemporaryDirectory(prefix="legacy_glare_") as directory:
            folder = Path(export_batch([record], directory))
            session_path = folder / "session.json"
            manifest = json.loads(session_path.read_text(encoding="utf-8"))
            item = manifest["images"][0]
            item["settings"].pop("glare_sensitivity", None)
            item.pop("has_exclusion_override", None)
            # Keep only fields available before the reflection feature.
            item["metrics"] = {k: v for k, v in item["metrics"].items()
                               if k in AREA_FIELDS or k in {"whole_leaf_px", "excluded_leaf_px",
                                                           "ck_components", "treatment_components", "formula"}}
            item["warnings"] = ["旧工程已人工核对病斑；反光仍需检查。"]
            mask_path = folder / item["folder"] / "masks.npz"
            with np.load(mask_path, allow_pickle=False) as archive:
                arrays = {k: archive[k].copy() for k in archive.files
                          if k in BASE_MASKS + ("leaf_override", "lesion_override")}
            np.savez_compressed(mask_path, **arrays)
            item["masks_sha256"] = hashlib.sha256(mask_path.read_bytes()).hexdigest()
            session_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            restored = load_session(session_path)[0]
            self.assertEqual(restored["settings"].glare_sensitivity, 50)
            self.assertIsNone(restored.get("exclusion_override"))
            self.assertFalse(restored["result"].excluded_mask.any())
            for name in BASE_MASKS:
                np.testing.assert_array_equal(getattr(restored["result"], name), getattr(record["result"], name))
            for name in AREA_FIELDS:
                self.assertEqual(restored["result"].metrics[name], record["result"].metrics[name])
            self.assertTrue(restored["result"].glare_mask.any())
            self.assertTrue(restored["result"].metrics["quality_review_required"])
            self.assertTrue(restored["result"].metrics["quality_warnings"])


class GlareUiStateTests(unittest.TestCase):
    def harness(self, tool="反光排除增加", exclusion=None):
        rgb, leaf, lesions, midrib = manual_fixture()
        result = analyze(rgb, settings(), midrib=midrib, leaf_override=leaf,
                         lesion_override=lesions, exclusion_override=exclusion)
        record = {"rgb": rgb, "result": result, "reviewed": True, "pending": False,
                  "lesion_override": None, "exclusion_override": exclusion, "undo": []}
        actions = []
        harness = SimpleNamespace(
            current=record, tool=SimpleNamespace(get=lambda: tool),
            brush_size=SimpleNamespace(get=lambda: 3), reviewed=SimpleNamespace(set=lambda *a: None),
            scale=0.25, to_canvas=lambda p: (p[0] * .25, p[1] * .25),
            canvas=SimpleNamespace(create_line=lambda *a, **kw: None, create_oval=lambda *a, **kw: None),
            _update_row=lambda *a: None, view=SimpleNamespace(set=lambda *a: None),
            request_render=lambda: None, status=SimpleNamespace(set=lambda *a: None),
            submit_analysis=actions.append,
        )
        return harness, record, actions

    def test_exclusion_brush_is_independent_of_lesion_mask_and_clears_review(self):
        from app import LeafApp
        harness, record, _ = self.harness()
        before = record["result"].lesion_mask.copy()
        LeafApp.paint(harness, (60, 25), (60, 25))
        self.assertIsNone(record["lesion_override"])
        self.assertTrue(record["exclusion_override"][25, 60])
        self.assertFalse(record["exclusion_override"][25, 67])
        self.assertFalse(record["reviewed"])
        np.testing.assert_array_equal(record["result"].lesion_mask, before)

    def test_exclusion_stroke_is_undoable_and_never_changes_lesion_override(self):
        from app import LeafApp
        harness, record, actions = self.harness()
        harness.to_image = lambda *a, **kw: (60, 25)
        harness._midrib_drag = None
        harness._pan_start = None
        harness._painting = False
        harness._last_point = None
        harness.paint = lambda start, end: LeafApp.paint(harness, start, end)
        self.assertIsNone(record["exclusion_override"])
        LeafApp.canvas_press(harness, SimpleNamespace(x=15, y=6))
        self.assertTrue(record["exclusion_override"][25, 60])
        self.assertEqual(len(actions), 0)
        LeafApp.canvas_release(harness, SimpleNamespace(x=15, y=6))
        self.assertEqual(len(actions), 1)
        self.assertIsNone(record["lesion_override"])
        self.assertEqual(record["undo"][-1][0], "exclusion_override")
        LeafApp.undo_paint(harness)
        self.assertIsNone(record["exclusion_override"])
        self.assertIsNone(record["lesion_override"])
        self.assertEqual(len(actions), 2)

    def test_quality_warnings_remain_visible_after_manual_review(self):
        from app import LeafApp
        harness, record, _ = self.harness()
        rgb, midrib = white_fixture()
        record["result"] = analyze(rgb, settings(), midrib=midrib)
        harness._number = LeafApp._number
        captured = {}
        for name in ("review_check", "efficacy", "metric_label", "warning_label", "direction_label", "override_label"):
            setattr(harness, name, SimpleNamespace(configure=lambda _name=name, **kw: captured.setdefault(_name, {}).update(kw)))
        record["reviewed"] = False
        LeafApp._update_metrics(harness)
        warning_before = captured["warning_label"]["text"]
        record["reviewed"] = True
        LeafApp._update_metrics(harness)
        self.assertEqual(captured["warning_label"]["text"], warning_before)
        self.assertIn("疑似反光", warning_before)
        self.assertTrue(record["result"].metrics["quality_review_required"])

    def test_lesion_edit_does_not_bake_excluded_lesions_into_healthy_tissue(self):
        from app import LeafApp
        exclusion = np.zeros((81, 81), bool)
        exclusion[20:30, 55:65] = True
        harness, record, _ = self.harness(tool="病斑增加", exclusion=exclusion)
        self.assertFalse(record["result"].lesion_mask[25, 60])
        self.assertTrue(record["result"].raw_lesion_mask[25, 60])
        LeafApp.paint(harness, (20, 60), (20, 60))
        self.assertTrue(record["lesion_override"][25, 60])
        np.testing.assert_array_equal(record["exclusion_override"], exclusion)


if __name__ == "__main__":
    unittest.main(verbosity=2)
