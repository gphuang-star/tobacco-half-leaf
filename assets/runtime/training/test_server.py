"""Synthetic-only persistence and HTTP contract checks for local annotation.

Every source image, dataset, server asset and archive is inside a temporary
directory. These checks never open or alter the user's real photo dataset.
"""
from __future__ import annotations

import base64
import contextlib
import copy
import hashlib
import http.client
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

try:
    from . import server, prepare_dataset, trainer
except ImportError:
    import server
    import prepare_dataset
    import trainer


def png_value(array, rgba=False):
    pixels = np.asarray(array, dtype=np.uint8)
    if rgba:
        pixels = np.dstack((pixels, pixels, pixels, np.full_like(pixels, 255)))
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, "PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def labels(height, width):
    lesion = np.zeros((height, width), np.uint8)
    glare = np.zeros_like(lesion)
    lesion[2:6, 3:9] = 2
    lesion[12:16, 3:9] = 1
    glare[4:8, 6:12] = 2
    glare[16:20, 8:14] = 1
    return lesion, glare


def counts(array):
    return {name: int(np.count_nonzero(array == value))
            for value, name in ((0, "unknown"), (1, "absent"), (2, "present"))}


def files_digest(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob("*") if p.is_file()}


class SyntheticStoreCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="annotation_server_SYNTHETIC_")
        self.addCleanup(self.temporary.cleanup)
        self.temp = Path(self.temporary.name)
        self.source = self.temp / "synthetic_originals"
        self.source.mkdir()
        for index in range(2):
            rgb = np.zeros((24, 32, 3), np.uint8)
            rgb[:] = (40 + index * 15, 130, 35)
            rgb[3:9, 6:14] = (180, 165 + index, 140)
            Image.fromarray(rgb).save(self.source / f"synthetic_{index}.png")
        self.root = self.temp / "dataset"
        with contextlib.redirect_stdout(io.StringIO()):
            self.dataset = prepare_dataset.prepare(self.source, self.root, max_side=128)
        self.store = server.AnnotationStore(self.root)
        self.info = self.dataset["images"][0]
        self.image_id = self.info["id"]
        self.lesion, self.glare = labels(self.info["height"], self.info["width"])
        self.source_digest = files_digest(self.source)

    def payload(self, revision=1, lesion=None, glare=None, reviewed=True):
        return dict(revision=revision,
                    metadata=dict(image_id=self.image_id, source_sha256=self.info["sha256"],
                                  width=self.info["width"], height=self.info["height"],
                                  leaf_group_id="SYNTHETIC_LEAF_A", reviewed=reviewed),
                    lesion_png=png_value(self.lesion if lesion is None else lesion, rgba=True),
                    glare_png=png_value(self.glare if glare is None else glare, rgba=True))

    def assert_saved_arrays(self, annotation, lesion, glare):
        for head, expected in (("lesion", lesion), ("glare", glare)):
            actual, _ = server.decode_mask(annotation[head + "_png"], self.info["width"], self.info["height"])
            np.testing.assert_array_equal(actual, expected)


class DecodeMaskTests(unittest.TestCase):
    def test_gray_rgba_preserves_unknown_absent_present_and_rejects_invalid_pixels(self):
        array = np.array([[0, 1, 2], [2, 0, 1]], np.uint8)
        decoded, canonical = server.decode_mask(png_value(array, rgba=True), 3, 2)
        np.testing.assert_array_equal(decoded, array)
        with Image.open(io.BytesIO(canonical)) as image:
            self.assertEqual(image.mode, "L")
            np.testing.assert_array_equal(np.asarray(image), array)
        bad_rgb = np.zeros((2, 3, 3), np.uint8)
        bad_rgb[0, 0] = (2, 0, 0)
        transparent = np.dstack((array, array, array, np.full_like(array, 255)))
        transparent[0, 0, 3] = 0
        for invalid in (png_value(np.full_like(array, 255)), png_value(bad_rgb),
                        png_value(transparent), png_value(np.zeros((3, 3), np.uint8)),
                        "not-base64", None):
            with self.subTest(kind=type(invalid).__name__), self.assertRaises(ValueError):
                server.decode_mask(invalid, 3, 2)


class AnnotationPersistenceTests(SyntheticStoreCase):
    def test_independent_overlapping_masks_and_unknown_values_survive_reload(self):
        saved = self.store.save(self.image_id, self.payload())
        self.assertEqual(saved["revision"], 1)
        self.assertEqual(saved["counts"]["lesion"], counts(self.lesion))
        self.assertEqual(saved["counts"]["glare"], counts(self.glare))
        self.assertTrue(np.any((self.lesion == 2) & (self.glare == 2)))
        self.assertEqual(int(self.lesion[0, 0]), 0)
        self.assertEqual(int(self.glare[0, 0]), 0)
        reloaded = server.AnnotationStore(self.root).annotation(self.image_id)
        self.assertEqual(reloaded["revision"], 1)
        self.assertTrue(reloaded["metadata"]["unpainted_is_unknown"])
        self.assert_saved_arrays(reloaded, self.lesion, self.glare)
        self.assertEqual(files_digest(self.source), self.source_digest)

    def test_invalid_identity_dimensions_and_color_values_do_not_pollute_existing_save(self):
        self.store.save(self.image_id, self.payload())
        baseline = files_digest(self.root)
        invalid = []
        sha = self.payload(2)
        sha["metadata"]["source_sha256"] = "0" * 64
        invalid.append(sha)
        identity = self.payload(2)
        identity["metadata"]["image_id"] = "other_image"
        invalid.append(identity)
        dims = self.payload(2)
        dims["metadata"]["width"] += 1
        invalid.append(dims)
        bad_dimensions = self.payload(2)
        bad_dimensions["glare_png"] = png_value(np.zeros((2, 2), np.uint8))
        invalid.append(bad_dimensions)
        for head in ("lesion", "glare"):
            bad_pixels = self.payload(2)
            bad_pixels[head + "_png"] = png_value(np.full_like(self.lesion, 3))
            invalid.append(bad_pixels)
        for bad in invalid:
            with self.subTest(fields=bad["metadata"]), self.assertRaises(ValueError):
                self.store.save(self.image_id, bad)
            self.assertEqual(files_digest(self.root), baseline)
        self.assert_saved_arrays(self.store.annotation(self.image_id), self.lesion, self.glare)

    def test_committed_revision_wins_over_mutable_aliases_and_failed_metadata_commit(self):
        self.store.save(self.image_id, self.payload())
        new_lesion = np.ones_like(self.lesion)
        new_glare = np.full_like(self.glare, 2)
        actual_write = server.atomic_write
        metadata_path = self.root / "annotations" / f"{self.image_id}.json"

        def interrupt_commit(path, data):
            if Path(path) == metadata_path:
                raise OSError("synthetic interrupted commit")
            return actual_write(path, data)

        with patch.object(server, "atomic_write", side_effect=interrupt_commit), self.assertRaises(OSError):
            self.store.save(self.image_id, self.payload(2, new_lesion, new_glare))
        # Stable convenience copies may have changed; clients and trainer must
        # still follow the immutable r1 files named by committed metadata.
        loaded = server.AnnotationStore(self.root).annotation(self.image_id)
        self.assertEqual(loaded["revision"], 1)
        self.assert_saved_arrays(loaded, self.lesion, self.glare)
        inspected = trainer.inspect_dataset(self.root)
        self.assertEqual(inspected["reviewed_valid_images"], 1)
        self.assertEqual(inspected["heads"]["lesion"]["absent"], counts(self.lesion)["absent"])
        self.assertEqual(inspected["heads"]["glare"]["present"], counts(self.glare)["present"])
        self.store.save(self.image_id, self.payload(2, new_lesion, new_glare))
        committed = server.AnnotationStore(self.root).annotation(self.image_id)
        self.assertEqual(committed["revision"], 2)
        self.assert_saved_arrays(committed, new_lesion, new_glare)

    def test_export_contains_working_images_revision_masks_and_trainer_readable_annotations(self):
        self.store.save(self.image_id, self.payload())
        archive_path = self.store.export()
        self.assertTrue(archive_path.resolve().is_relative_to(self.temp.resolve()))
        unpacked = self.temp / "portable_export"
        with zipfile.ZipFile(archive_path) as archive:
            self.assertIsNone(archive.testzip())
            names = set(archive.namelist())
            self.assertIn("dataset/dataset.json", names)
            self.assertIn(f"dataset/annotations/{self.image_id}.json", names)
            for row in self.dataset["images"]:
                self.assertIn("dataset/" + row["image_path"], names)
            annotation = self.store.annotation(self.image_id)["metadata"]
            for head, relative in annotation["mask_files"].items():
                self.assertIn("dataset/" + relative, names)
                self.assertIn(f"dataset/masks/{self.image_id}_{head}.png", names)
            archive.extractall(unpacked)
        inspected = trainer.inspect_dataset(unpacked / "dataset")
        self.assertEqual(inspected["total_images"], 2)
        self.assertEqual(inspected["reviewed_valid_images"], 1)
        self.assertTrue(inspected["ready"])
        self.assertTrue(inspected["overlap_allowed"])
        for head, array in (("lesion", self.lesion), ("glare", self.glare)):
            self.assertEqual(inspected["heads"][head]["known"], int(np.count_nonzero(array)))
            self.assertEqual(inspected["heads"][head]["present"], counts(array)["present"])
        self.assertEqual(files_digest(self.source), self.source_digest)

    def test_zero_labels_and_unreviewed_pixels_cannot_start_training(self):
        zeros = np.zeros_like(self.lesion)
        self.assertFalse(self.store.readiness()["can_train"])
        with self.assertRaises(ValueError):
            self.store.train()
        self.store.save(self.image_id, self.payload(1, zeros, zeros, reviewed=True))
        self.assertFalse(self.store.readiness()["can_train"])
        with self.assertRaises(ValueError):
            self.store.train()
        self.store.save(self.image_id, self.payload(2, reviewed=False))
        self.assertFalse(self.store.readiness()["can_train"])
        with self.assertRaises(ValueError):
            self.store.train()
        self.assertEqual(self.store.status()["status"], "idle")
        self.assertFalse((self.temp / "training_runs").exists())


class AnnotationHTTPTests(SyntheticStoreCase):
    def setUp(self):
        super().setUp()
        site = self.temp / "synthetic_site"
        (site / "web").mkdir(parents=True)
        (site / "web" / "index.html").write_text("<html>SYNTHETIC LOCAL PAGE</html>", encoding="utf-8")
        (site / "secret.js").write_text("DO_NOT_EXPOSE_OUTSIDE_WEB", encoding="utf-8")
        root_patch = patch.object(server, "ROOT", site)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        log_patch = patch.object(server.Handler, "log_message", lambda *args: None)
        log_patch.start()
        self.addCleanup(log_patch.stop)
        self.http = server.make_server(self.root, port=0)
        self.port = self.http.server_port
        self.thread = threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        self.thread.start()

        def close_server():
            self.http.shutdown()
            self.http.server_close()
            self.thread.join(timeout=2)

        self.addCleanup(close_server)

    def request(self, method, path, payload=None, headers=None, raw_body=None):
        headers = dict(headers or {})
        body = raw_body
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def test_http_save_reload_and_stale_revision_409_never_overwrite_committed_masks(self):
        path = "/api/annotations/" + self.image_id
        status, _, body = self.request("POST", path, self.payload(),
                                       {"Origin": f"http://localhost:{self.port}"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["revision"], 1)
        digest = files_digest(self.root)
        stale = self.payload(1, np.ones_like(self.lesion), np.ones_like(self.glare))
        status, _, body = self.request("POST", path, stale)
        self.assertEqual(status, 409)
        self.assertEqual(json.loads(body)["revision"], 1)
        self.assertEqual(files_digest(self.root), digest)
        status, headers, body = self.request("GET", path)
        self.assertEqual(status, 200)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assert_saved_arrays(json.loads(body), self.lesion, self.glare)
        status, _, body = self.request("GET", "/api/images")
        listing = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(listing["images"][0]["annotation"]["revision"], 1)

    def test_host_origin_and_static_path_boundaries_reject_outside_requests(self):
        path = "/api/annotations/" + self.image_id
        self.assertEqual(self.http.server_address[0], "127.0.0.1")
        for host in ("evil.invalid", "127.0.0.1", f"127.0.0.1:{self.port + 1}"):
            self.assertEqual(self.request("GET", "/api/images", headers={"Host": host})[0], 403)
        for origin in ("http://evil.invalid", "null", f"http://localhost:{self.port + 1}"):
            self.assertEqual(self.request("POST", path, self.payload(), {"Origin": origin})[0], 403)
        self.assertIsNone(self.http.store.annotation(self.image_id))
        for outside in ("/../secret.js", "/%2e%2e/secret.js", "/..%5csecret.js"):
            status, _, body = self.request("GET", outside)
            self.assertEqual(status, 403)
            self.assertNotIn(b"DO_NOT_EXPOSE_OUTSIDE_WEB", body)
        status, _, body = self.request("GET", "/", headers={"Host": f"localhost:{self.port}"})
        self.assertEqual(status, 200)
        self.assertIn(b"SYNTHETIC LOCAL PAGE", body)

    def test_http_bad_payload_and_zero_label_training_refuse_without_creating_labels(self):
        path = "/api/annotations/" + self.image_id
        status, _, _ = self.request("POST", path, raw_body=b"{}", headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        bad = self.payload()
        bad["metadata"]["source_sha256"] = "bad-sha"
        self.assertEqual(self.request("POST", path, bad)[0], 400)
        self.assertIsNone(self.http.store.annotation(self.image_id))
        status, _, body = self.request("POST", "/api/train", {})
        self.assertEqual(status, 400)
        self.assertFalse(json.loads(body)["readiness"]["can_train"])
        self.assertEqual(self.http.store.status()["status"], "idle")
        self.assertFalse((self.temp / "training_runs").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
