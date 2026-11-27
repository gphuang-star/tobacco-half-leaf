"""v1.3 curved dividers, reviewed photo names, crops and OCR geometry.

These tests exercise policy and coordinate transformations. They do not
measure recognition accuracy of handwritten labels or biological lesions.
No desktop input is sent.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from PIL import Image


def fixture():
    from leaf_analysis import AnalysisSettings
    rgb = np.zeros((101, 101, 3), np.uint8)
    rgb[5:96, 5:96] = (50, 135, 35)
    # Keep enough nonuniform source pixels to detect accidental recolouring.
    rgb[10:18, 15:30] = (70, 150, 45)
    leaf = np.zeros((101, 101), bool)
    leaf[5:96, 5:96] = True
    leaf[5:16, 5:16] = False
    leaf[85:96, 85:96] = False
    lesions = np.zeros_like(leaf)
    lesions[20:30, 70:85] = True
    lesions[50:57, 20:30] = True
    controls = [[50., 5.], [58., 30.], [43., 64.], [50., 95.]]
    settings = AnalysisSettings(min_spot_area=1, vein_exclusion_px=0, edge_exclusion_px=0)
    return rgb, leaf, lesions, controls, settings


def analyze_fixture(mode="smooth", controls=None):
    from leaf_analysis import analyze
    rgb, leaf, lesions, defaults, settings = fixture()
    return analyze(rgb, settings, midrib=defaults if controls is None else controls,
                   midrib_mode=mode, leaf_override=leaf, lesion_override=lesions)


def record(mode="smooth", confirmed=True):
    rgb, leaf, lesions, controls, settings = fixture()
    return dict(path="C:/source/原照片.png", source_path="C:/source/原照片.png", rgb=rgb,
                result=analyze_fixture(mode), settings=settings, midrib=controls, midrib_mode=mode,
                ck_side="right", reviewed=False, photo_name_confirmed=confirmed,
                sample_id="药剂A_100mg_L_R1", treatment="药剂A 100 mg/L",
                leaf_override=leaf, lesion_override=lesions, exclusion_override=None)


def transform_points(matrix, points):
    """Independent homogeneous-coordinate application for affine checks."""
    values = np.asarray(matrix, dtype=float)
    if values.shape == (2, 3):
        values = np.vstack((values, [0., 0., 1.]))
    vectors = np.column_stack((np.asarray(points, dtype=float), np.ones(len(points))))
    output = vectors @ values.T
    return output[:, :2] / output[:, 2:3]


class TipDownOrientationTests(unittest.TestCase):
    def test_all_tip_directions_rotate_down_and_affine_inverse_roundtrips(self):
        from orientation import tip_down_transform
        shape = (100, 150)
        corners = [[0, 0], [149, 0], [149, 99], [0, 99]]
        for midrib in ([[20, 50], [120, 50]], [[70, 90], [70, 10]],
                       [[70, 10], [70, 90]], [[20, 15], [125, 85]]):
            with self.subTest(midrib=midrib):
                transform = tip_down_transform(shape, midrib)
                mapped = transform_points(transform["matrix"], midrib)
                self.assertAlmostEqual(mapped[-1, 0], mapped[0, 0], places=7)
                self.assertGreater(mapped[-1, 1], mapped[0, 1])
                displayed_corners = transform_points(transform["matrix"], corners)
                self.assertGreaterEqual(displayed_corners[:, 0].min(), -1e-7)
                self.assertGreaterEqual(displayed_corners[:, 1].min(), -1e-7)
                self.assertLessEqual(displayed_corners[:, 0].max(), transform["width"] - 1 + 1e-7)
                self.assertLessEqual(displayed_corners[:, 1].max(), transform["height"] - 1 + 1e-7)
                back = transform_points(transform["inverse"], displayed_corners)
                np.testing.assert_allclose(back, corners, atol=1e-7)

    def test_warp_rotates_actual_marker_pixels_down_and_preserves_source(self):
        from orientation import tip_down_transform, warp_rgb
        rgb = np.zeros((100, 150, 3), np.uint8)
        rgb[20:80, 10:140] = (50, 135, 35)
        rgb[46:55, 16:25] = (250, 30, 30)  # base marker
        rgb[46:55, 116:125] = (30, 30, 250)  # tip marker
        saved = rgb.copy()
        transform = tip_down_transform(rgb.shape[:2], [[20, 50], [120, 50]])
        rotated = np.asarray(warp_rgb(rgb, transform))
        self.assertEqual(rotated.shape, (transform["height"], transform["width"], 3))
        self.assertEqual(rotated.dtype, np.dtype(np.uint8))
        by, bx = np.nonzero((rotated[..., 0] > 180) & (rotated[..., 2] < 80))
        ty, tx = np.nonzero((rotated[..., 2] > 180) & (rotated[..., 0] < 80))
        self.assertTrue(bx.size and tx.size)
        self.assertLess(abs(float(bx.mean() - tx.mean())), 1)
        self.assertGreater(float(ty.mean()), float(by.mean()))
        np.testing.assert_array_equal(rgb, saved)
        identity = tip_down_transform(rgb.shape[:2], [[70, 10], [70, 90]])
        np.testing.assert_array_equal(warp_rgb(rgb, identity), rgb)

    def test_oblique_rotation_keeps_every_corner_region_visible(self):
        from orientation import tip_down_transform, warp_rgb
        rgb = np.zeros((120, 170, 3), np.uint8)
        colors = [(250, 20, 20), (20, 250, 20), (20, 20, 250), (250, 250, 20)]
        for (ys, xs), color in zip(((slice(0, 12), slice(0, 12)), (slice(0, 12), slice(-12, None)),
                                   (slice(-12, None), slice(0, 12)), (slice(-12, None), slice(-12, None))), colors):
            rgb[ys, xs] = color
        transform = tip_down_transform(rgb.shape[:2], [[20, 20], [150, 100]])
        rotated = np.asarray(warp_rgb(rgb, transform))
        for color in colors:
            distance = np.max(np.abs(rotated.astype(np.int16) - np.array(color)), axis=2)
            self.assertGreater(int((distance < 8).sum()), 100)

    def test_display_rotation_keeps_original_ck_half_on_display_right(self):
        from orientation import tip_down_transform
        from leaf_analysis import analyze
        rgb, leaf, lesions, _, settings = fixture()
        midrib = [[5., 50.], [95., 50.]]
        result = analyze(rgb, settings, midrib=midrib, leaf_override=leaf, lesion_override=lesions)
        self.assertTrue(result.ck_mask[30, 50])
        transform = tip_down_transform(rgb.shape[:2], midrib)
        line = transform_points(transform["matrix"], midrib)
        ck = transform_points(transform["matrix"], [[50, 30]])[0]
        self.assertGreater(ck[0], line[0, 0])
        self.assertEqual(result.rgb.shape, rgb.shape)
        self.assertEqual(result.ck_mask.shape, leaf.shape)
        np.testing.assert_array_equal(result.rgb, rgb)

    def test_canvas_and_image_coordinates_roundtrip_after_nonidentity_rotation(self):
        from orientation import tip_down_transform
        from app import LeafApp
        rgb = np.zeros((100, 150, 3), np.uint8)
        transform = tip_down_transform(rgb.shape[:2], [[20, 50], [120, 50]])
        harness = SimpleNamespace(current={"rgb": rgb}, scale=.5, offset=[10., 20.], view_transform=transform)
        original = [60, 40]
        displayed = transform_points(transform["matrix"], [original])[0] * .5 + [10, 20]
        np.testing.assert_allclose(LeafApp.to_canvas(harness, original), displayed)
        event = SimpleNamespace(x=float(displayed[0]), y=float(displayed[1]))
        self.assertEqual(LeafApp.to_image(harness, event), tuple(original))

    def test_annotated_photo_export_is_also_tip_down(self):
        from export_results import annotated_image
        from leaf_analysis import analyze
        rgb, leaf, lesions, _, settings = fixture()
        rgb[43:58, 6:21] = (250, 30, 30)
        rgb[43:58, 80:95] = (30, 30, 250)
        result = analyze(rgb, settings, midrib=[[12, 50], [89, 50]],
                         leaf_override=leaf, lesion_override=lesions)
        saved = rgb.copy()
        output = np.asarray(annotated_image(result))
        by, bx = np.nonzero((output[..., 0] > 180) & (output[..., 1] < 80) & (output[..., 2] < 80))
        ty, tx = np.nonzero((output[..., 2] > 180) & (output[..., 1] < 80) & (output[..., 0] < 80))
        self.assertTrue(bx.size and tx.size)
        # Small text/endpoint overlays may obscure a few marker pixels.
        self.assertLess(abs(float(bx.mean() - tx.mean())), 8)
        self.assertGreater(float(ty.mean()), float(by.mean()))
        np.testing.assert_array_equal(rgb, saved)


class CurveDividerTests(unittest.TestCase):
    def test_smooth_curve_interpolates_control_points_and_preserves_input(self):
        from midrib_editor import sample_curve
        controls = fixture()[3]
        saved = copy.deepcopy(controls)
        dense = np.asarray(sample_curve(controls, mode="smooth"))
        self.assertEqual(controls, saved)
        self.assertGreater(len(dense), len(controls))
        self.assertTrue(np.isfinite(dense).all())
        np.testing.assert_allclose(dense[0], controls[0], atol=1e-10)
        np.testing.assert_allclose(dense[-1], controls[-1], atol=1e-10)
        for point in controls:
            self.assertLess(np.linalg.norm(dense - point, axis=1).min(), 1e-9)
        self.assertTrue(np.all(np.diff(dense[:, 1]) >= -1e-8))

    def test_two_point_smooth_mode_is_still_a_straight_divider(self):
        from midrib_editor import sample_curve
        points = [[50., 5.], [50., 95.]]
        dense = np.asarray(sample_curve(points, mode="smooth"))
        np.testing.assert_allclose(dense[:, 0], 50)
        np.testing.assert_allclose(dense[[0, -1]], points)
        smooth, straight = analyze_fixture("smooth", points), analyze_fixture("polyline", points)
        for name in ("ck_mask", "treatment_mask", "lesion_mask"):
            np.testing.assert_array_equal(getattr(smooth, name), getattr(straight, name))

    def test_analyzer_and_preview_helper_use_the_same_sampled_curve(self):
        from midrib_editor import sample_curve
        from leaf_analysis import analyze
        rgb, leaf, lesions, controls, settings = fixture()
        smooth = analyze_fixture()
        dense = sample_curve(controls, mode="smooth")
        np.testing.assert_allclose(smooth.midrib, dense)
        np.testing.assert_allclose(smooth.midrib_control_points, controls)
        self.assertEqual(smooth.midrib_mode, "smooth")
        straight_dense = analyze(rgb, settings, midrib=dense, midrib_mode="polyline",
                                 leaf_override=leaf, lesion_override=lesions)
        for name in ("ck_mask", "treatment_mask", "lesion_mask"):
            np.testing.assert_array_equal(getattr(smooth, name), getattr(straight_dense, name))
        self.assertEqual(smooth.metrics["ck_lesion_px"], 150)
        self.assertEqual(smooth.metrics["treatment_lesion_px"], 70)

    def test_curve_is_rotation_equivariant_in_original_pixel_coordinates(self):
        from leaf_analysis import analyze
        rgb, leaf, lesions, controls, settings = fixture()
        original = analyze_fixture()
        rotated_controls = [[y, rgb.shape[1] - 1 - x] for x, y in controls]
        rotated = analyze(np.ascontiguousarray(np.rot90(rgb)), settings,
                          midrib=rotated_controls, midrib_mode="smooth",
                          leaf_override=np.rot90(leaf), lesion_override=np.rot90(lesions))
        np.testing.assert_allclose(np.asarray(original.midrib)[:, [1, 0]] * [1, -1] + [0, 100],
                                   rotated.midrib, atol=1e-8)
        for name in ("ck_mask", "treatment_mask", "lesion_mask"):
            np.testing.assert_array_equal(np.rot90(getattr(original, name)), getattr(rotated, name))
        self.assertAlmostEqual(original.metrics["efficacy_percent"], rotated.metrics["efficacy_percent"])

    def test_invalid_or_zero_length_controls_fail_without_nan(self):
        from midrib_editor import sample_curve
        invalid = ([[10, 10], [10, 10], [30, 60]], [[10, 10]], [[10, 10], [30, 30], [10, 10]],
                   [[10, 10], [float("nan"), 30]], [[10, 10], [float("inf"), 30]])
        for points in invalid:
            with self.subTest(points=points), self.assertRaises(ValueError):
                sample_curve(points, mode="smooth")
        with self.assertRaises(ValueError):
            sample_curve(fixture()[3], mode="unsupported")


class NameConfirmationTests(unittest.TestCase):
    def test_name_confirmation_is_independent_from_lesion_review_and_sources(self):
        from review_dialog import confirm_photo_name
        rec = dict(path="原照片.jpg", sample_id="药A_R1", treatment="药A", reviewed=False)
        confirm_photo_name(rec, [rec])
        self.assertTrue(rec["photo_name_confirmed"])
        self.assertFalse(rec["reviewed"])
        self.assertEqual(rec["path"], "原照片.jpg")

    def test_metadata_changes_invalidate_only_name_confirmation(self):
        from review_dialog import edit_photo_metadata
        rec = dict(sample_id="A_R1", treatment="A", photo_name_confirmed=True,
                   label_reviewed=True, reviewed=True, metadata_revision=5)
        edit_photo_metadata(rec, sample_id="B_R1", treatment="B")
        self.assertFalse(rec["photo_name_confirmed"])
        self.assertFalse(rec["label_reviewed"])
        self.assertTrue(rec["reviewed"])
        self.assertGreater(rec["metadata_revision"], 5)
        rec["photo_name_confirmed"] = True
        revision = rec["metadata_revision"]
        edit_photo_metadata(rec, sample_id="B_R1", treatment="B")
        self.assertTrue(rec["photo_name_confirmed"])
        self.assertEqual(rec["metadata_revision"], revision)

    def test_illegal_or_duplicate_names_are_rejected_before_confirmation(self):
        from review_dialog import confirm_photo_name
        for name in ("", "..", "A/B", "A:B", "CON", "CON.txt", "NUL.png", "bad.", "x" * 161):
            rec = dict(sample_id=name, reviewed=True, photo_name_confirmed=False)
            before = copy.deepcopy(rec)
            with self.subTest(name=name), self.assertRaises(ValueError):
                confirm_photo_name(rec, [rec])
            self.assertEqual(rec, before)
        first = dict(sample_id="Test_R1", photo_name_confirmed=True)
        incoming = dict(sample_id="test_r1", photo_name_confirmed=False, reviewed=True)
        with self.assertRaises(ValueError):
            confirm_photo_name(incoming, [first, incoming])
        self.assertFalse(incoming["photo_name_confirmed"])
        self.assertTrue(incoming["reviewed"])
        incoming["sample_id"] = "Ｔｅｓｔ＿Ｒ１"
        with self.assertRaises(ValueError):
            confirm_photo_name(incoming, [first, incoming])
        self.assertFalse(incoming["photo_name_confirmed"])

    def test_group_name_generates_unique_ids_without_confirming_or_renaming_sources(self):
        from review_dialog import apply_group_name
        records = [dict(path=f"original_{i}.jpg", sample_id=f"before_{i}", reviewed=True,
                        photo_name_confirmed=True) for i in range(3)]
        apply_group_name(records, records[:2], "药液A 100 mg/L", ledger={})
        self.assertEqual([r["path"] for r in records], [f"original_{i}.jpg" for i in range(3)])
        self.assertEqual([r["sample_id"] for r in records[:2]], ["药液A 100 mg_L_R1", "药液A 100 mg_L_R2"])
        self.assertTrue(all(not r["photo_name_confirmed"] for r in records[:2]))
        self.assertTrue(all(r["reviewed"] for r in records))
        self.assertTrue(records[2]["photo_name_confirmed"])
        self.assertEqual(records[2]["sample_id"], "before_2")

    def test_delayed_ocr_cannot_replace_an_explicitly_confirmed_photo_name(self):
        from app import LeafApp
        rec = dict(path="source.jpg", sample_id="手工确认_R1", treatment="手工确认", reviewed=True,
                   photo_name_confirmed=True, metadata_revision=0, metadata_manual=False,
                   label_reviewed=False, ocr_revision=1, ocr_pending=True)
        harness = SimpleNamespace(records=[rec], current=rec, label_number_ledger={},
                                  _update_row=lambda *a: None, _sync_label_fields=lambda *a: None,
                                  status=SimpleNamespace(set=lambda *a: None))
        payload = dict(status="ok", text="在途OCR候选", warnings=[])
        LeafApp._complete_ocr(harness, rec, 1, 0, payload)
        self.assertEqual(rec["sample_id"], "手工确认_R1")
        self.assertEqual(rec["treatment"], "手工确认")
        self.assertTrue(rec["photo_name_confirmed"])
        self.assertTrue(rec["reviewed"])
        self.assertIs(rec["label_ocr"], payload)

    def test_batch_confirmation_validates_every_selected_row_before_committing(self):
        from review_dialog import NameReviewDialog
        records = [dict(sample_id="A_R1", photo_name_confirmed=False, reviewed=True),
                   dict(sample_id="A_R1", photo_name_confirmed=False, reviewed=False)]
        notices, changes = [], []
        harness = SimpleNamespace(records=records, selected=lambda: records,
                                  notice=SimpleNamespace(set=notices.append),
                                  _changed_rows=lambda: changes.append(True))
        NameReviewDialog.confirm_selected(harness)
        self.assertTrue(all(not rec["photo_name_confirmed"] for rec in records))
        self.assertFalse(changes)
        self.assertTrue(notices)
        records[1]["sample_id"] = "A_R2"
        NameReviewDialog.confirm_selected(harness)
        self.assertTrue(all(rec["photo_name_confirmed"] for rec in records))
        self.assertEqual([rec["reviewed"] for rec in records], [True, False])
        self.assertEqual(len(changes), 1)


class CurveProjectTests(unittest.TestCase):
    def test_project_restores_control_points_mode_and_separate_name_confirmation(self):
        from export_results import export_batch, load_session
        rec = record()
        with tempfile.TemporaryDirectory(prefix="curve_project_") as directory:
            folder = Path(export_batch([rec], directory))
            restored = load_session(folder / "session.json")[0]
            self.assertTrue(restored["photo_name_confirmed"])
            self.assertFalse(restored["reviewed"])
            self.assertEqual(restored["midrib_mode"], "smooth")
            np.testing.assert_allclose(restored["midrib"], rec["midrib"])
            np.testing.assert_allclose(restored["result"].midrib_control_points, rec["midrib"])
            np.testing.assert_allclose(restored["result"].midrib, rec["result"].midrib)
            for name in ("ck_mask", "treatment_mask", "lesion_mask"):
                np.testing.assert_array_equal(getattr(restored["result"], name), getattr(rec["result"], name))

    def test_legacy_curve_fields_missing_restore_saved_polyline_and_unconfirmed_name(self):
        from export_results import export_batch, load_session
        rec = record(mode="polyline")
        with tempfile.TemporaryDirectory(prefix="old_curve_project_") as directory:
            folder = Path(export_batch([rec], directory))
            path = folder / "session.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            item = manifest["images"][0]
            item.pop("photo_name_confirmed", None)
            item.pop("midrib_control_points", None)
            item.pop("midrib_mode", None)
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            restored = load_session(path)[0]
            self.assertEqual(restored["midrib_mode"], "polyline")
            self.assertFalse(restored.get("photo_name_confirmed", False))
            np.testing.assert_allclose(restored["result"].midrib_control_points, item["midrib"])
            np.testing.assert_allclose(restored["result"].midrib, item["midrib"])
            self.assertEqual(restored["result"].metrics["efficacy_percent"], rec["result"].metrics["efficacy_percent"])


class LeafPhotoExportTests(unittest.TestCase):
    def test_leaf_photo_is_displayed_tip_down_without_rotating_measurement_arrays(self):
        from leaf_photo_export import make_leaf_photo
        from leaf_analysis import analyze
        rec = record(mode="polyline")
        rec["rgb"][46:55, 8:17] = (250, 30, 30)
        rec["rgb"][46:55, 85:94] = (30, 30, 250)
        rec["midrib"] = [[12., 50.], [89., 50.]]
        rec["result"] = analyze(rec["rgb"], rec["settings"], midrib=rec["midrib"],
                                leaf_override=rec["leaf_override"], lesion_override=rec["lesion_override"])
        saved_rgb = rec["rgb"].copy()
        saved_masks = {name: getattr(rec["result"], name).copy()
                       for name in ("leaf_mask", "lesion_mask", "ck_mask", "treatment_mask")}
        saved_metrics = copy.deepcopy(rec["result"].metrics)
        saved_midrib = copy.deepcopy(rec["result"].midrib)
        saved_controls = copy.deepcopy(rec["result"].midrib_control_points)
        image, bbox = make_leaf_photo(rec, margin_px=0)
        self.assertEqual(list(bbox), [5, 5, 96, 96])
        pixels = np.asarray(image)
        by, bx = np.nonzero((pixels[..., 0] > 180) & (pixels[..., 2] < 80))
        ty, tx = np.nonzero((pixels[..., 2] > 180) & (pixels[..., 0] < 80))
        self.assertTrue(bx.size and tx.size)
        self.assertLess(abs(float(bx.mean() - tx.mean())), 1)
        self.assertGreater(float(ty.mean()), float(by.mean()))
        np.testing.assert_array_equal(rec["rgb"], saved_rgb)
        self.assertEqual(rec["result"].metrics, saved_metrics)
        np.testing.assert_allclose(rec["result"].midrib, saved_midrib)
        np.testing.assert_allclose(rec["result"].midrib_control_points, saved_controls)
        for name, original in saved_masks.items():
            np.testing.assert_array_equal(getattr(rec["result"], name), original)

    def test_confirmed_leaf_export_keeps_source_pixels_and_records_unconfirmed_skips(self):
        from leaf_photo_export import export_leaf_photos
        from leaf_analysis import analyze
        rec = record()
        # Unreadable measurement exclusions still belong in a photo copy.
        rec["exclusion_override"] = np.zeros(rec["rgb"].shape[:2], bool)
        rec["exclusion_override"][20:30, 70:85] = True
        rec["result"] = analyze(rec["rgb"], rec["settings"], midrib=rec["midrib"], midrib_mode="smooth",
                                leaf_override=rec["leaf_override"], lesion_override=rec["lesion_override"],
                                exclusion_override=rec["exclusion_override"])
        saved_rgb = rec["rgb"].copy()
        with tempfile.TemporaryDirectory(prefix="leaf_photo_") as directory:
            source = Path(directory) / "原照片.png"
            Image.fromarray(rec["rgb"]).save(source)
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            rec["path"] = rec["source_path"] = str(source)
            unconfirmed = dict(path="C:/source/尚未确认.png", sample_id="未确认_R2",
                               photo_name_confirmed=False, result=None, rgb=None)
            output_root = Path(directory) / "exports"
            target = Path(export_leaf_photos([rec, unconfirmed], output_root, margin_px=0))
            self.assertTrue(target.resolve().is_relative_to(output_root.resolve()))
            images = list(target.rglob("*.png"))
            self.assertEqual(len(images), 1)
            self.assertEqual(images[0].name, rec["sample_id"] + ".png")
            with Image.open(images[0]) as image:
                pixels = np.asarray(image)
            expected_rgb = saved_rgb[5:96, 5:96]
            expected_mask = rec["result"].leaf_mask[5:96, 5:96]
            self.assertEqual(pixels.shape[:2], expected_mask.shape)
            np.testing.assert_array_equal(pixels[..., :3][expected_mask], expected_rgb[expected_mask])
            if pixels.shape[2] == 4:
                self.assertTrue(np.all(pixels[..., 3][~expected_mask] == 0))
            else:
                self.assertTrue(np.all(pixels[~expected_mask] == 0))
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), source_hash)
            np.testing.assert_array_equal(rec["rgb"], saved_rgb)
            csv_files = list(target.rglob("*.csv"))
            self.assertEqual(len(csv_files), 1)
            with csv_files[0].open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertIn(str(source), rows[0].values())
            self.assertTrue(any(value.endswith(images[0].name) for value in rows[0].values()))
            self.assertEqual(json.loads(rows[0]["裁剪框_x0_y0_x1_y1"]), [5, 5, 96, 96])
            self.assertEqual(rows[0]["照片名称已确认"], "True")
            self.assertEqual(rows[0]["测量图已复核"], "False")
            manifests = list(target.rglob("*.json"))
            self.assertTrue(manifests)
            self.assertTrue(any("尚未确认.png" in p.read_text(encoding="utf-8-sig") for p in manifests))
            manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["images"][0]["crop_box"], [5, 5, 96, 96])
            self.assertEqual(manifest["images"][0]["sha256"], hashlib.sha256(images[0].read_bytes()).hexdigest())

    def test_invalid_or_conflicting_confirmed_names_cannot_write_leaf_photos(self):
        from leaf_photo_export import export_leaf_photos
        for invalid_name in ("", "../escape", "CON.txt", "A?B", "bad."):
            rec = record()
            rec["sample_id"] = invalid_name
            with tempfile.TemporaryDirectory() as directory:
                with self.subTest(name=invalid_name), self.assertRaises(ValueError):
                    export_leaf_photos([rec], directory)
                self.assertFalse(list(Path(directory).rglob("*.png")))
        first, second = record(), record()
        second["sample_id"] = first["sample_id"].lower()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                export_leaf_photos([first, second], directory)
            self.assertFalse(list(Path(directory).rglob("*.png")))

    def test_repeated_export_creates_new_batch_and_never_overwrites_previous_copy(self):
        from leaf_photo_export import export_leaf_photos
        rec = record()
        with tempfile.TemporaryDirectory() as directory:
            first = Path(export_leaf_photos([rec], directory))
            png = next(first.rglob("*.png"))
            digest = hashlib.sha256(png.read_bytes()).hexdigest()
            second = Path(export_leaf_photos([rec], directory))
            self.assertNotEqual(first.resolve(), second.resolve())
            self.assertEqual(hashlib.sha256(png.read_bytes()).hexdigest(), digest)
            self.assertEqual(len(list(second.rglob("*.png"))), 1)


class OcrOrientationTests(unittest.TestCase):
    def test_all_four_orientation_boxes_map_back_to_original_region(self):
        import label_ocr
        rgb = np.zeros((140, 220, 3), np.uint8)
        region = [20, 30, 160, 100]
        rgb[30:100, 20:160] = 250
        rgb[50:65, 45:85] = 10
        before = rgb.copy()
        seen = []

        def fake_native(manifest_path, output_path):
            payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            responses = []
            for task in payload["tasks"]:
                seen.append(task)
                with Image.open(task["path"]) as image:
                    pixels = np.asarray(image.convert("L"))
                yy, xx = np.nonzero(pixels < 100)
                self.assertTrue(xx.size)
                box = [float(xx.min()), float(yy.min()), float(xx.max() - xx.min() + 1), float(yy.max() - yy.min() + 1)]
                text = f"A{task['rotation']} {task['variant']} 100"
                responses.append(dict(id=task["id"], status="ok", text=text, language="en-US",
                                      lines=[dict(text=text, words=[dict(text=text, box=box)])]))
            return dict(status="ok", results=responses[::-1])

        with patch.object(label_ocr, "_invoke", side_effect=fake_native), \
                patch.object(label_ocr, "_rapid_available", return_value=False, create=True):
            result = label_ocr.recognize_label(rgb, region=region)
        self.assertEqual({t["rotation"] for t in seen}, {0, 90, 180, 270})
        self.assertEqual({t["variant"] for t in seen}, {"original", "contrast"})
        self.assertEqual(len(seen), 8)
        self.assertEqual({c["rotation"] for c in result["candidates"]}, {0, 90, 180, 270})
        for candidate in result["candidates"]:
            self.assertEqual(candidate["region"], region)
            box = candidate["lines"][0]["words"][0]["box"]
            np.testing.assert_allclose(box, [45, 50, 40, 15], atol=1.0)
        self.assertFalse(result["reviewed"])
        np.testing.assert_array_equal(rgb, before)

    def test_paper_region_is_detected_separately_from_green_leaf_and_small_pale_spots(self):
        import cv2
        from label_ocr import detect_label_regions
        rgb = np.zeros((600, 800, 3), np.uint8)
        cv2.ellipse(rgb, (350, 230), (140, 190), 0, 0, 360, (55, 140, 35), -1)
        rgb[190:200, 310:320] = (245, 245, 230)
        rgb[240:250, 365:375] = (240, 240, 230)
        paper = [240, 460, 580, 540]
        rgb[460:540, 240:580] = (240, 238, 232)
        cv2.putText(rgb, "A 100 mg/L", (260, 510), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 3)
        boxes = detect_label_regions(rgb)
        self.assertTrue(boxes)
        paper_area = (paper[2] - paper[0]) * (paper[3] - paper[1])
        coverages = []
        for x0, y0, x1, y1 in boxes:
            intersection = max(0, min(x1, paper[2]) - max(x0, paper[0])) * max(0, min(y1, paper[3]) - max(y0, paper[1]))
            coverages.append(intersection / paper_area)
            self.assertTrue(0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0])
        self.assertGreater(max(coverages), .75)


if __name__ == "__main__":
    unittest.main(verbosity=2)
