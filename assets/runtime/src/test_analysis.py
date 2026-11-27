"""半叶药效分析的几何、计算与结果复现测试。

使用人工掩膜验证计算，不将这些测试视为自动病斑识别准确率验证。
运行：python -m unittest -v test_analysis
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import queue
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from leaf_analysis import AnalysisSettings, analyze, load_rgb


def sample_data():
    rgb = np.zeros((81, 81, 3), dtype=np.uint8)
    rgb[5:76, 5:76] = (55, 130, 35)
    leaf = np.zeros((81, 81), dtype=bool)
    leaf[5:76, 5:76] = True
    lesions = np.zeros_like(leaf)
    lesions[20:30, 55:65] = True  # CK: 100 px
    lesions[20:25, 20:25] = True  # treatment: 25 px
    return rgb, leaf, lesions, [[40.0, 5.0], [40.0, 75.0]]


class AnalysisGeometryTests(unittest.TestCase):
    def setUp(self):
        self.settings = AnalysisSettings(
            sensitivity=0, min_spot_area=1, vein_exclusion_px=0,
            edge_exclusion_px=0, max_image_size=1800,
        )

    def run_sample(self, rgb=None, leaf=None, lesions=None, midrib=None, **kwargs):
        default = sample_data()
        return analyze(
            default[0] if rgb is None else rgb,
            kwargs.pop("settings", self.settings),
            midrib=default[3] if midrib is None else midrib,
            leaf_override=default[1] if leaf is None else leaf,
            lesion_override=default[2] if lesions is None else lesions,
            **kwargs,
        )

    def test_tip_down_assigns_ck_to_right(self):
        result = self.run_sample()
        self.assertTrue(result.ck_mask[40, 60])
        self.assertTrue(result.treatment_mask[40, 20])
        self.assertFalse(np.any(result.ck_mask & result.treatment_mask))
        self.assertEqual(result.metrics["ck_lesion_px"], 100)
        self.assertEqual(result.metrics["treatment_lesion_px"], 25)
        self.assertAlmostEqual(result.metrics["efficacy_percent"], 75.0)

    def test_tip_right_assigns_ck_above_midrib(self):
        result = self.run_sample(midrib=[[5, 40], [75, 40]])
        self.assertTrue(result.ck_mask[20, 40])
        self.assertTrue(result.treatment_mask[60, 40])

    def test_tip_up_assigns_ck_to_image_left(self):
        result = self.run_sample(midrib=[[40, 75], [40, 5]])
        self.assertTrue(result.ck_mask[40, 20])
        self.assertTrue(result.treatment_mask[40, 60])

    def test_explicit_ck_swap_swaps_all_area_metrics(self):
        right = self.run_sample()
        left = self.run_sample(ck_side="left")
        np.testing.assert_array_equal(right.ck_mask, left.treatment_mask)
        np.testing.assert_array_equal(right.treatment_mask, left.ck_mask)
        self.assertEqual(left.metrics["ck_lesion_px"], 25)
        self.assertEqual(left.metrics["treatment_lesion_px"], 100)
        self.assertAlmostEqual(left.metrics["efficacy_percent"], -300.0)

    def test_quarter_turn_preserves_measurement_and_side(self):
        rgb, leaf, lesions, midrib = sample_data()
        original = self.run_sample()
        rotated_midrib = [[y, rgb.shape[1] - 1 - x] for x, y in midrib]
        rotated = self.run_sample(
            rgb=np.ascontiguousarray(np.rot90(rgb)),
            leaf=np.ascontiguousarray(np.rot90(leaf)),
            lesions=np.ascontiguousarray(np.rot90(lesions)),
            midrib=rotated_midrib,
        )
        np.testing.assert_array_equal(np.rot90(original.ck_mask), rotated.ck_mask)
        np.testing.assert_array_equal(np.rot90(original.treatment_mask), rotated.treatment_mask)
        for name in ["ck_lesion_px", "treatment_lesion_px", "efficacy_percent"]:
            self.assertAlmostEqual(original.metrics[name], rotated.metrics[name])

    def test_mirror_plus_side_swap_preserves_identified_ck(self):
        rgb, leaf, lesions, midrib = sample_data()
        original = self.run_sample()
        reflected = self.run_sample(
            rgb=np.ascontiguousarray(rgb[:, ::-1]),
            leaf=np.ascontiguousarray(leaf[:, ::-1]),
            lesions=np.ascontiguousarray(lesions[:, ::-1]),
            midrib=[[rgb.shape[1] - 1 - x, y] for x, y in midrib],
            ck_side="left",
        )
        np.testing.assert_array_equal(original.ck_mask[:, ::-1], reflected.ck_mask)
        self.assertEqual(original.metrics["efficacy_percent"], reflected.metrics["efficacy_percent"])

    def test_zero_ck_is_not_reported_as_zero_or_infinite_efficacy(self):
        _, _, lesions, _ = sample_data()
        lesions[:, 41:] = False
        result = self.run_sample(lesions=lesions)
        self.assertEqual(result.metrics["ck_lesion_px"], 0)
        self.assertIsNone(result.metrics["efficacy_percent"])
        self.assertIsNone(result.metrics["normalized_efficacy_percent"])
        self.assertTrue(result.warnings)

    def test_unbalanced_halves_do_not_replace_requested_raw_area_formula(self):
        rgb, leaf, lesions, midrib = sample_data()
        leaf[:, 5:15] = False
        result = self.run_sample(leaf=leaf)
        self.assertAlmostEqual(result.metrics["efficacy_percent"], 75.0)
        ck_area = result.metrics["ck_leaf_px"]
        tr_area = result.metrics["treatment_leaf_px"]
        self.assertAlmostEqual(result.metrics["ck_lesion_percent"], 100.0 * 100 / ck_area)
        self.assertAlmostEqual(result.metrics["treatment_lesion_percent"], 100.0 * 25 / tr_area)
        expected_normalized = (1 - (25 / tr_area) / (100 / ck_area)) * 100
        self.assertAlmostEqual(result.metrics["normalized_efficacy_percent"], expected_normalized)
        self.assertNotAlmostEqual(result.metrics["efficacy_percent"], expected_normalized)

    def test_background_and_excluded_vein_never_count_as_lesions(self):
        _, leaf, lesions, _ = sample_data()
        lesions[0:4, :] = True
        lesions[30:50, 38:43] = True
        settings = AnalysisSettings(
            sensitivity=0, min_spot_area=1, vein_exclusion_px=4,
            edge_exclusion_px=3, max_image_size=1800,
        )
        result = self.run_sample(lesions=lesions, settings=settings)
        self.assertFalse(np.any(result.lesion_mask & ~leaf))
        self.assertFalse(np.any(result.ck_mask[30:50, 40]))
        self.assertFalse(np.any(result.treatment_mask[30:50, 40]))
        self.assertEqual(result.metrics["ck_lesion_px"], 100)
        self.assertEqual(result.metrics["treatment_lesion_px"], 25)

    def test_large_input_preserves_original_coordinates_and_shape(self):
        rgb = np.zeros((460, 630, 3), dtype=np.uint8)
        rgb[20:440, 20:610] = (55, 130, 35)
        leaf = np.zeros(rgb.shape[:2], dtype=bool)
        leaf[20:440, 20:610] = True
        lesions = np.zeros_like(leaf)
        lesions[90:130, 450:500] = True
        settings = AnalysisSettings(
            sensitivity=0, min_spot_area=1, vein_exclusion_px=0,
            edge_exclusion_px=0, max_image_size=100,
        )
        midrib = [[315, 20], [310, 200], [315, 439]]
        result = self.run_sample(rgb=rgb, leaf=leaf, lesions=lesions, midrib=midrib, settings=settings)
        self.assertEqual(result.rgb.shape, rgb.shape)
        for mask_name in ["leaf_mask", "lesion_mask", "ck_mask", "treatment_mask"]:
            self.assertEqual(getattr(result, mask_name).shape, leaf.shape)
        np.testing.assert_allclose(result.midrib, midrib)
        self.assertEqual(result.metrics["ck_lesion_px"], 2000)
        self.assertEqual(result.metrics["treatment_lesion_px"], 0)

    def test_analysis_leaves_source_arrays_unchanged(self):
        rgb, leaf, lesions, midrib = sample_data()
        before = [x.copy() for x in [rgb, leaf, lesions]]
        self.run_sample(rgb=rgb, leaf=leaf, lesions=lesions, midrib=midrib)
        for actual, expected in zip([rgb, leaf, lesions], before):
            np.testing.assert_array_equal(actual, expected)

    def test_metrics_match_exportable_boolean_masks(self):
        result = self.run_sample()
        for mask_name in ["leaf_mask", "lesion_mask", "ck_mask", "treatment_mask"]:
            self.assertEqual(getattr(result, mask_name).dtype, np.dtype(bool))
        for side, mask in [("ck", result.ck_mask), ("treatment", result.treatment_mask)]:
            leaf_pixels = int(np.count_nonzero(mask))
            lesion_pixels = int(np.count_nonzero(mask & result.lesion_mask))
            self.assertEqual(result.metrics[f"{side}_leaf_px"], leaf_pixels)
            self.assertEqual(result.metrics[f"{side}_lesion_px"], lesion_pixels)
            self.assertAlmostEqual(result.metrics[f"{side}_lesion_percent"], lesion_pixels / leaf_pixels * 100)

    def test_unicode_image_path_loads_rgb(self):
        from PIL import Image
        rgb, _, _, _ = sample_data()
        with tempfile.TemporaryDirectory(prefix="烟草测试_") as directory:
            path = Path(directory) / "试验叶片.png"
            Image.fromarray(rgb).save(path)
            np.testing.assert_array_equal(load_rgb(path), rgb)

    def test_exif_camera_orientation_is_applied_before_coordinates(self):
        from PIL import Image
        rgb = np.zeros((20, 40, 3), dtype=np.uint8)
        rgb[:, :20] = (240, 15, 15)
        rgb[:, 20:] = (15, 240, 15)
        exif = Image.Exif()
        exif[274] = 6  # 90 degrees clockwise for display
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.jpg"
            Image.fromarray(rgb).save(path, quality=100, exif=exif)
            loaded = load_rgb(path)
            self.assertEqual(loaded.shape, (40, 20, 3))
            self.assertGreater(int(loaded[5, 10, 0]), 200)
            self.assertGreater(int(loaded[35, 10, 1]), 200)


class ExportRoundtripTests(unittest.TestCase):
    def test_export_roundtrip_keeps_masks_metrics_review_and_formula(self):
        from export_results import export_batch, load_session
        import csv
        import json

        rgb, leaf, lesions, midrib = sample_data()
        settings = AnalysisSettings(
            sensitivity=0, min_spot_area=1, vein_exclusion_px=0,
            edge_exclusion_px=0, max_image_size=1800,
        )
        result = analyze(rgb, settings, midrib=midrib, leaf_override=leaf, lesion_override=lesions)
        record = {
            "path": "C:/原图/复核叶片.png", "rgb": rgb, "result": result,
            "settings": settings, "reviewed": True, "ck_side": "right",
            "midrib": midrib, "leaf_override": leaf, "lesion_override": lesions,
            "sample_id": "烟草-CK配对-01", "treatment": "药液A 100 mg/L",
        }
        with tempfile.TemporaryDirectory(prefix="药效导出测试_") as directory:
            exported = Path(export_batch([record], directory))
            self.assertTrue(exported.is_dir())
            self.assertEqual((exported / "results.csv").read_bytes()[:3], b"\xef\xbb\xbf")
            with (exported / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["样本编号"], record["sample_id"])
            self.assertEqual(rows[0]["处理或浓度"], record["treatment"])
            self.assertTrue(list(exported.rglob("*.png")))
            self.assertTrue(list(exported.rglob("*.npz")))
            session_path = exported / "session.json"
            json.loads(session_path.read_text(encoding="utf-8-sig"))
            reloaded = load_session(session_path)
            self.assertEqual(len(reloaded), 1)
            saved = reloaded[0]
            self.assertTrue(saved["reviewed"])
            self.assertEqual(saved["ck_side"], "right")
            self.assertEqual(saved["sample_id"], record["sample_id"])
            self.assertEqual(saved["treatment"], record["treatment"])
            self.assertEqual(asdict(saved["settings"]), asdict(settings))
            self.assertAlmostEqual(saved["result"].metrics["efficacy_percent"], 75)
            for name in ["leaf_mask", "lesion_mask", "ck_mask", "treatment_mask"]:
                np.testing.assert_array_equal(getattr(saved["result"], name), getattr(result, name))
            np.testing.assert_array_equal(saved["rgb"], rgb)
            repeated = Path(export_batch([record], directory))
            self.assertNotEqual(repeated, exported)


class DesktopStateTests(unittest.TestCase):
    """Test coordinate and background-job behavior without opening a GUI window."""

    def test_canvas_coordinates_convert_back_to_original_pixels(self):
        from app import LeafApp
        rgb, _, _, _ = sample_data()
        harness = SimpleNamespace(current={"rgb": rgb}, scale=0.4, offset=[10.0, 20.0])
        self.assertEqual(LeafApp.to_image(harness, SimpleNamespace(x=34, y=32)), (60, 30))
        self.assertIsNone(LeafApp.to_image(harness, SimpleNamespace(x=0, y=0)))
        self.assertEqual(LeafApp.to_image(harness, SimpleNamespace(x=500, y=-100), clip=True), (80, 0))
        self.assertEqual(LeafApp.to_canvas(harness, [60, 30]), (34.0, 32.0))

    def test_paint_uses_original_pixel_radius_and_invalidates_review(self):
        from app import LeafApp
        rgb, leaf, lesions, midrib = sample_data()
        settings = AnalysisSettings(min_spot_area=1, vein_exclusion_px=0, edge_exclusion_px=0)
        result = analyze(rgb, settings, midrib=midrib, leaf_override=leaf, lesion_override=lesions)
        record = {"rgb": rgb, "result": result, "reviewed": True, "lesion_override": None}
        updated = []
        review_flags = []
        harness = SimpleNamespace(
            current=record, tool=SimpleNamespace(get=lambda: "病斑增加"),
            brush_size=SimpleNamespace(get=lambda: 3),
            reviewed=SimpleNamespace(set=review_flags.append), scale=0.25,
            to_canvas=lambda point: (point[0] * 0.25, point[1] * 0.25),
            canvas=SimpleNamespace(create_line=lambda *a, **kw: None, create_oval=lambda *a, **kw: None),
            _update_row=updated.append,
        )
        LeafApp.paint(harness, (65, 50), (65, 50))
        self.assertTrue(record["lesion_override"][50, 65])
        self.assertFalse(record["lesion_override"][50, 72])
        self.assertFalse(result.lesion_mask[50, 65])
        self.assertFalse(record["reviewed"])
        self.assertEqual(review_flags, [False])
        self.assertEqual(len(updated), 1)

    def test_stale_background_job_cannot_overwrite_latest_revision(self):
        from app import LeafApp
        rgb, _, _, _ = sample_data()
        record = {"revision": 2, "pending": True, "path": "example.png", "result": "previous"}
        events = queue.Queue()
        events.put(("analysis", record, 1, rgb, "stale", None))
        updates = []
        harness = SimpleNamespace(
            records=[record], current=record, events=events, active_jobs=2,
            _update_row=updates.append, _update_metrics=lambda: None,
            request_render=lambda: None, _update_batch=lambda: None,
            progress=SimpleNamespace(stop=lambda: None),
            after=lambda *a: None, _poll=lambda: None,
            status=SimpleNamespace(set=lambda *a: None),
        )
        LeafApp._poll(harness)
        self.assertEqual(record["result"], "previous")
        self.assertTrue(record["pending"])
        self.assertFalse(updates)
        events.put(("analysis", record, 2, rgb, "latest", None))
        LeafApp._poll(harness)
        self.assertEqual(record["result"], "latest")
        self.assertFalse(record["pending"])
        self.assertEqual(len(updates), 1)

    def test_remove_duplicate_session_record_uses_identity(self):
        from app import LeafApp
        rgb, _, _, _ = sample_data()
        first = {"path": "same.png", "rgb": rgb.copy(), "iid": "first", "revision": 0}
        second = {"path": "same.png", "rgb": rgb.copy(), "iid": "second", "revision": 0}
        selected = []
        harness = SimpleNamespace(
            records=[first, second], current=second,
            tree=SimpleNamespace(delete=lambda *a: None, selection_set=lambda *a: None),
            select_record=selected.append, _update_batch=lambda: None,
        )
        LeafApp.remove_current(harness)
        self.assertEqual(len(harness.records), 1)
        self.assertIs(harness.records[0], first)
        self.assertIs(selected[0], first)


if __name__ == "__main__":
    unittest.main(verbosity=2)
