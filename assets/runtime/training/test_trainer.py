"""Synthetic-only verification; never creates labels in a user's dataset."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

try:
    from . import trainer
except ImportError:
    import trainer


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SyntheticDataset:
    def __init__(self, root):
        self.root = Path(root) / "verification_synthetic_dataset"
        for name in ("images", "annotations", "masks"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.data = dict(dataset_id="SYNTHETIC-VERIFICATION-ONLY", dataset_kind="synthetic_verification", images=[])
        self.write()

    def write(self):
        (self.root / "dataset.json").write_text(json.dumps(self.data), encoding="utf-8")

    def add(self, image_id, group, lesion=True, glare=True, reviewed=True, revision=False):
        # Each fake source hash is unique, representing a test-only source. Do
        # not claim this constructed image is a real biological experiment.
        rgb = np.zeros((36, 48, 3), np.uint8)
        rgb[:] = (25, 100, 35)
        rgb[5:17, 7:21] = (175, 160, 105)
        rgb[19:31, 26:42] = (245, 245, 245)
        rgb[0, 0] = (len(self.data["images"]) + 1, 5, 9)
        image_path = self.root / "images" / f"{image_id}.jpg"
        Image.fromarray(rgb).save(image_path, quality=98)
        source_hash = hashlib.sha256(("SYNTHETIC_SOURCE:" + image_id).encode()).hexdigest()
        row = dict(id=image_id, filename=image_id + "_original.jpg", width=48, height=36,
                   sha256=source_hash, working_sha256=digest(image_path), leaf_group_suggestion="suggestion_is_not_confirmed")
        self.data["images"].append(row)
        annotation = dict(image_id=image_id, source_sha256=source_hash, width=48, height=36,
                          leaf_group_id=group, reviewed=reviewed, revision=1, label_source="human_brush")
        for head, has_labels in (("lesion", lesion), ("glare", glare)):
            mask = np.zeros((36, 48), np.uint8)
            if has_labels:
                mask[3:16, 3:21] = 1
                mask[19:32, 25:43] = 2
            filename = f"{image_id}_r1_{head}.png" if revision else f"{image_id}_{head}.png"
            Image.fromarray(mask).save(self.root / "masks" / filename)
            if revision:
                annotation.setdefault("mask_files", {})[head] = "masks/" + filename
                # A stable copy may already have been overwritten by a future
                # UI save. Only committed immutable revision paths are truth.
                Image.fromarray(np.zeros_like(mask)).save(self.root / "masks" / f"{image_id}_{head}.png")
        self.save_annotation(image_id, annotation)
        self.write()
        return row, annotation

    def save_annotation(self, image_id, annotation):
        (self.root / "annotations" / f"{image_id}.json").write_text(json.dumps(annotation), encoding="utf-8")


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="verification_training_")
        self.base = Path(self.temp.name)
        self.dataset = SyntheticDataset(self.base)

    def tearDown(self):
        self.temp.cleanup()

    def run_train(self, **kwargs):
        return trainer.train_dataset(self.dataset.root, self.base / "模型输出_仅验证", trees=6, max_depth=5,
                                     max_samples_per_image=120, max_samples_per_head=800, **kwargs)

    def test_empty_or_unreviewed_annotations_do_not_train(self):
        self.dataset.add("image_a", "leaf_a", reviewed=False)
        ready = trainer.inspect_dataset(self.dataset.root)
        self.assertFalse(ready["ready"])
        self.assertEqual(ready["reviewed_valid_images"], 0)
        with self.assertRaises(trainer.InsufficientLabelsError):
            self.run_train()
        self.assertFalse((self.base / "模型输出_仅验证").exists())

    def test_mismatched_identity_dimensions_and_auto_origin_rejected(self):
        for image_id in ("wrong_sha", "wrong_dimensions", "automatic"):
            _, annotation = self.dataset.add(image_id, image_id)
            if image_id == "wrong_sha":
                annotation["source_sha256"] = "0" * 64
            elif image_id == "wrong_dimensions":
                annotation["width"] = 47
            else:
                annotation["label_source"] = "automatic_purple_removal"
            self.dataset.save_annotation(image_id, annotation)
        ready = trainer.readiness(self.dataset.root)
        self.assertFalse(ready["ready"])
        self.assertEqual(len(ready["skipped"]), 3)
        self.assertTrue(all(r["reason"] == "invalid_annotation" for r in ready["skipped"]))

    def test_reviewed_assisted_labels_require_provenance_and_keep_it_in_model_report(self):
        _, annotation = self.dataset.add("assisted", "leaf_a", revision=True)
        provenance = dict(algorithm_version="synthetic-proposal-v1", sensitivity=50,
                          accepted_at="2026-11-19T08:00:00+08:00")
        annotation.update(label_source="human_assisted", preannotation=provenance)
        self.dataset.save_annotation("assisted", annotation)
        ready = trainer.inspect_dataset(self.dataset.root)
        self.assertEqual(ready["reviewed_valid_images"], 1)
        self.assertTrue(ready["ready"])
        report = self.run_train()
        self.assertEqual(report["inputs"][0]["label_source"], "human_assisted")
        self.assertEqual(report["inputs"][0]["preannotation"], provenance)
        self.assertTrue(any("自动候选" in note for note in report["limitations"]))

    def test_assisted_labels_without_valid_algorithm_parameter_and_acceptance_time_are_rejected(self):
        valid = dict(algorithm_version="synthetic-v1", sensitivity=50, accepted_at="2026-11-19T00:00:00Z")
        variants = [None, {}, {**valid, "algorithm_version": " "}, {**valid, "sensitivity": -1},
                    {**valid, "sensitivity": 101}, {**valid, "sensitivity": True},
                    {**valid, "sensitivity": float("nan")}, {**valid, "accepted_at": "bad-date"},
                    {**valid, "accepted_at": "2026-11-19T00:00:00"}]
        for index, provenance in enumerate(variants):
            image_id = f"invalid_assisted_{index}"
            _, annotation = self.dataset.add(image_id, "leaf_a")
            annotation.update(label_source="human_assisted", preannotation=provenance)
            self.dataset.save_annotation(image_id, annotation)
        inspected = trainer.inspect_dataset(self.dataset.root)
        self.assertEqual(inspected["reviewed_valid_images"], 0)
        self.assertEqual(len(inspected["skipped"]), len(variants))
        self.assertTrue(all(item["reason"] == "invalid_annotation" for item in inspected["skipped"]))

    def test_assisted_review_flag_does_not_whitelist_raw_automatic_labels(self):
        provenance = dict(algorithm_version="synthetic-v1", sensitivity=50, accepted_at="2026-11-19T00:00:00Z")
        _, unreviewed = self.dataset.add("unreviewed_assisted", "leaf_a", reviewed=False)
        unreviewed.update(label_source="human_assisted", preannotation=None)
        self.dataset.save_annotation("unreviewed_assisted", unreviewed)
        invalid = ({"auto_generated": True}, {"automatic_labels": True},
                   {"annotation_source": "auto"}, {"label_source": "automatic_preannotation"})
        for index, extra in enumerate(invalid):
            image_id = f"raw_automatic_{index}"
            _, annotation = self.dataset.add(image_id, "leaf_a")
            annotation.update(label_source="human_assisted", preannotation=provenance)
            annotation.update(extra)
            self.dataset.save_annotation(image_id, annotation)
        inspected = trainer.inspect_dataset(self.dataset.root)
        self.assertEqual(inspected["reviewed_valid_images"], 0)
        reasons = {item["image_id"]: item["reason"] for item in inspected["skipped"]}
        self.assertEqual(reasons["unreviewed_assisted"], "not_reviewed")
        self.assertTrue(all(reasons[f"raw_automatic_{i}"] == "invalid_annotation" for i in range(len(invalid))))

    def test_invalid_mask_values_and_size_are_rejected(self):
        self.dataset.add("invalid_values", "leaf_a")
        Image.fromarray(np.full((36, 48), 255, np.uint8)).save(self.dataset.root / "masks/invalid_values_lesion.png")
        self.dataset.add("invalid_size", "leaf_b")
        Image.fromarray(np.zeros((3, 4), np.uint8)).save(self.dataset.root / "masks/invalid_size_glare.png")
        self.assertEqual(trainer.readiness(self.dataset.root)["reviewed_valid_images"], 0)

    def test_committed_mask_revision_used_instead_of_stable_copy(self):
        self.dataset.add("revision", "leaf_a", revision=True)
        ready = trainer.readiness(self.dataset.root)
        self.assertTrue(ready["heads"]["lesion"]["ready"])
        report = self.run_train()
        self.assertEqual(report["heads"]["lesion"]["status"], "trained")
        self.assertTrue(report["inputs"][0]["mask_files"]["lesion"].endswith("_r1_lesion.png"))

    def test_referenced_mask_cannot_escape_masks_directory(self):
        _, annotation = self.dataset.add("escape", "leaf_a")
        annotation["mask_files"] = {"lesion": "../outside.png"}
        self.dataset.save_annotation("escape", annotation)
        ready = trainer.readiness(self.dataset.root)
        self.assertFalse(ready["ready"])
        self.assertIn("越界", ready["skipped"][0]["message"])

    def test_unknown_lesion_glare_only_trains_glare_head(self):
        self.dataset.add("glare_only", "leaf_a", lesion=False)
        report = self.run_train()
        self.assertEqual(report["heads"]["lesion"]["status"], "skipped")
        self.assertEqual(report["heads"]["glare"]["status"], "trained")
        self.assertFalse((Path(report["output_dir"]) / "lesion_rtrees.xml").exists())
        self.assertEqual(report["validation_status"], "no_independent_validation")
        self.assertIsNone(report["heads"]["glare"]["metrics"])
        self.assertEqual(report["dataset_kind"], "synthetic_verification")

    def test_overlapping_heads_keep_both_positive_labels(self):
        self.dataset.add("overlap", "leaf_a")
        ready = trainer.readiness(self.dataset.root)
        self.assertGreater(ready["heads"]["lesion"]["present"], 0)
        self.assertEqual(ready["heads"]["lesion"]["present"], ready["heads"]["glare"]["present"])
        report = self.run_train()
        self.assertEqual(report["trained_heads"], 2)
        for head in trainer.HEADS:
            self.assertEqual(report["heads"][head]["training_class_counts"]["absent"], report["heads"][head]["training_class_counts"]["present"])

    def test_grouped_split_is_deterministic_and_never_splits_leaf_burst(self):
        for group in ("leaf_a", "leaf_b", "leaf_c", "leaf_d"):
            for photo in (1, 2):
                self.dataset.add(f"{group}_{photo}", group)
        progress = []
        first = self.run_train(seed=7, progress=progress.append)
        second = self.run_train(seed=7)
        self.assertEqual(first["heldout_groups"], second["heldout_groups"])
        self.assertTrue(first["independent_validation"])
        self.assertFalse(set(first["train_groups"]) & set(first["heldout_groups"]))
        self.assertEqual(set(first["train_groups"] + first["heldout_groups"]), {"leaf_a", "leaf_b", "leaf_c", "leaf_d"})
        for head in trainer.HEADS:
            result = first["heads"][head]
            metrics = result["metrics"]
            self.assertEqual(sum(metrics["confusion"].values()), metrics["sample_count"])
            self.assertEqual(metrics["evaluated_target"], "sampled_known_human_pixels_only")
            self.assertLessEqual(result["training_samples"] + metrics["sample_count"], 800)
        self.assertEqual(progress[-1]["progress"], 1)
        self.assertTrue(all(0 <= item["progress"] <= 1 for item in progress))
        self.assertNotEqual(first["output_dir"], second["output_dir"])

    def test_single_class_groups_trial_has_no_reused_validation_metrics(self):
        for index, value in enumerate((1, 2)):
            self.dataset.add(f"class_{index}", f"leaf_{index}", glare=False)
            mask = np.full((36, 48), value, np.uint8)
            Image.fromarray(mask).save(self.dataset.root / f"masks/class_{index}_lesion.png")
        report = self.run_train()
        self.assertFalse(report["independent_validation"])
        self.assertEqual(report["heads"]["lesion"]["status"], "trained")
        self.assertIsNone(report["heads"]["lesion"]["metrics"])

    def test_exact_source_duplicates_cannot_be_independent_groups(self):
        row, annotation = self.dataset.add("duplicate_a", "leaf_a")
        row2, annotation2 = self.dataset.add("duplicate_b", "leaf_b")
        row2["sha256"] = row["sha256"]
        annotation2["source_sha256"] = row["sha256"]
        self.dataset.save_annotation("duplicate_b", annotation2)
        self.dataset.write()
        ready = trainer.readiness(self.dataset.root)
        self.assertEqual(ready["group_count"], 1)
        self.assertEqual(len(ready["duplicate_source_group_merges"]), 1)
        self.assertEqual(self.run_train()["validation_status"], "no_independent_validation")

    def test_unicode_model_paths_load_and_pixels_remain_untouched(self):
        self.dataset.add("unicode", "leaf_a")
        report = self.run_train()
        output = Path(report["output_dir"])
        config = json.loads((output / "feature_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["feature_names"], trainer.FEATURE_NAMES)
        self.assertEqual(config["feature_count"], 20)
        with Image.open(self.dataset.root / "images/unicode.jpg") as image:
            rgb = np.array(image.convert("RGB"))
        before = rgb.copy()
        indices = np.array([0, 100, 500], np.int64)
        features = trainer.extract_features(rgb, indices)
        self.assertEqual(features.shape, (3, 20))
        self.assertTrue(np.isfinite(features).all())
        predictions = trainer.predict_pixels(output, "lesion", rgb, indices)
        self.assertTrue(np.isin(predictions, (0, 1)).all())
        self.assertTrue(np.array_equal(rgb, before))
        self.assertTrue((output / "report.json").exists())

    def test_undefined_classification_ratios_are_null_not_fake_perfect(self):
        metrics = trainer.classification_metrics(np.array([0, 0]), np.array([0, 0]))
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["iou"])
        self.assertEqual(metrics["accuracy"], 1)

    def test_empty_mask_is_unknown_not_negative_training_data(self):
        self.dataset.add("all_unknown", "leaf_a", lesion=False, glare=False)
        summary = trainer.readiness(self.dataset.root)
        self.assertEqual(summary["heads"]["lesion"]["absent"], 0)
        self.assertEqual(summary["heads"]["glare"]["known"], 0)
        with self.assertRaises(trainer.InsufficientLabelsError):
            self.run_train()

    def test_working_image_change_after_annotation_invalidates_identity(self):
        self.dataset.add("changed", "leaf_a")
        Image.new("RGB", (48, 36), "red").save(self.dataset.root / "images/changed.jpg")
        summary = trainer.readiness(self.dataset.root)
        self.assertFalse(summary["ready"])
        self.assertIn("校验失败", summary["skipped"][0]["message"])


if __name__ == "__main__":
    unittest.main()
