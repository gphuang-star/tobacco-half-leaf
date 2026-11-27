"""Synthetic service checks: proposals never become truth by being displayed.

All datasets, cache files, annotations and HTTP servers are temporary. The
proposal algorithm is mocked; no real user images or accuracy claims enter QA.
"""
from __future__ import annotations

import copy
import http.client
import io
import json
from pathlib import Path
import shutil
import subprocess
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

try:
    from . import server, trainer, test_server as fixtures
except ImportError:
    import server
    import trainer
    import test_server as fixtures


class PreannotationServiceTests(fixtures.SyntheticStoreCase):
    def setUp(self):
        super().setUp()
        site = self.temp / "synthetic_proposal_service"
        (site / "web").mkdir(parents=True)
        (site / "web" / "index.html").write_text("SYNTHETIC", encoding="utf-8")
        self.algorithm_file = site / "preannotate.py"
        self.algorithm_file.write_text("# synthetic algorithm version one", encoding="utf-8")
        root_patch = patch.object(server, "ROOT", site)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        log_patch = patch.object(server.Handler, "log_message", lambda *args: None)
        log_patch.start()
        self.addCleanup(log_patch.stop)
        self.http = server.make_server(self.root, port=0)
        self.port, self.store = self.http.server_port, self.http.store
        self.thread = threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        self.thread.start()

        def cleanup():
            self.http.shutdown()
            self.http.server_close()
            self.thread.join(timeout=2)

        self.addCleanup(cleanup)

    def get(self, suffix="?sensitivity=50", image_id=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request("GET", "/api/preannotation/" + (image_id or self.image_id) + suffix)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    @staticmethod
    def fake_proposal(rgb, sensitivity=50):
        h, w = rgb.shape[:2]
        leaf = np.zeros((h, w), bool)
        leaf[1:-1, 1:-1] = True
        lesion = np.zeros_like(leaf)
        lesion[2:6, 3:8] = True
        lesion[0, 0] = True  # service must clip to the working leaf
        glare = np.zeros_like(leaf)
        glare[4:8, 6:10] = True  # independent, overlapping positive heads
        normal = np.zeros_like(leaf)
        normal[8:11, 12:15] = True
        normal[3, 4] = True  # a normal proposal cannot contradict a positive
        return dict(leaf_mask=leaf, lesion_mask=lesion, glare_mask=glare, normal_mask=normal,
                    algorithm_version="synthetic-proposal-service-v1",
                    metadata={"synthetic_only": True, "sensitivity": sensitivity})

    def annotation_state(self):
        return {name: fixtures.files_digest(self.root / name) for name in ("annotations", "masks", "images")}

    def provenance(self):
        return dict(algorithm_version="synthetic-proposal-service-v1", sensitivity=50,
                    accepted_at="2026-11-19T08:00:00+08:00", source_sha256=self.info["sha256"],
                    working_sha256=self.info["working_sha256"])

    def assisted_payload(self, revision=1, reviewed=False):
        payload = self.payload(revision=revision, reviewed=reviewed)
        payload["metadata"].update(annotation_source="human_assisted", preannotation=self.provenance())
        return payload

    def test_get_preserves_identity_and_serves_only_unreviewed_0_or_2_candidates_without_labels(self):
        original = self.annotation_state()
        with patch.object(server, "run_preannotation", side_effect=self.fake_proposal) as propose:
            status, response = self.get()
        self.assertEqual(status, 200)
        self.assertEqual(propose.call_count, 1)
        for key, expected in (("image_id", self.image_id), ("source_sha256", self.info["sha256"]),
                              ("working_sha256", self.info["working_sha256"]),
                              ("width", self.info["width"]), ("height", self.info["height"])):
            self.assertEqual(response[key], expected)
        self.assertTrue(response["candidate_only"])
        self.assertFalse(response["reviewed"])
        decoded = {}
        for head in ("lesion", "glare", "normal", "leaf"):
            mask, _ = server.decode_mask(response[head + "_png"], self.info["width"], self.info["height"])
            self.assertTrue(np.isin(mask, (0, 2)).all())
            decoded[head] = mask == 2
        self.assertTrue(np.any(decoded["lesion"] & decoded["glare"]))
        self.assertFalse(np.any(decoded["normal"] & (decoded["lesion"] | decoded["glare"])))
        self.assertFalse(decoded["lesion"][0, 0])
        self.assertEqual(self.annotation_state(), original)
        self.assertIsNone(self.store.annotation(self.image_id))
        self.assertFalse(self.store.readiness()["can_train"])
        self.assertEqual(self.store.readiness()["reviewed_images"], 0)

    def test_fetching_proposals_never_overwrites_preexisting_manual_labels_or_revision(self):
        self.store.save(self.image_id, self.payload(reviewed=True))
        original = self.annotation_state()
        saved = self.store.annotation(self.image_id)
        with patch.object(server, "run_preannotation", side_effect=self.fake_proposal):
            status, _ = self.get()
        self.assertEqual(status, 200)
        self.assertEqual(self.annotation_state(), original)
        self.assertEqual(self.store.annotation(self.image_id), saved)
        self.assertTrue(saved["metadata"]["reviewed"])
        self.assertEqual(saved["revision"], 1)

    def test_cache_isolated_by_photo_parameter_algorithm_and_verified_working_pixels(self):
        second_id = self.dataset["images"][1]["id"]
        with patch.object(server, "run_preannotation", side_effect=self.fake_proposal) as propose:
            first = self.store.preannotation(self.image_id, 50)
            self.assertEqual(self.store.preannotation(self.image_id, 50), first)
            self.assertEqual(propose.call_count, 1)
            reloaded = server.AnnotationStore(self.root)
            self.assertEqual(reloaded.preannotation(self.image_id, 50), first)
            self.assertEqual(propose.call_count, 1)  # disk cache survives reload
            self.store.preannotation(second_id, 50)
            self.store.preannotation(self.image_id, 51)
            self.assertEqual(propose.call_count, 3)
            self.algorithm_file.write_text("# synthetic algorithm version two", encoding="utf-8")
            self.store.preannotation(self.image_id, 50)
            self.assertEqual(propose.call_count, 4)
            for value in range(60, 70):
                self.store.preannotation(self.image_id, value)
            self.assertLessEqual(len(self.store.preannotation_cache), 8)
            calls = propose.call_count
            changed = self.root / self.info["image_path"]
            Image.fromarray(np.zeros((self.info["height"], self.info["width"], 3), np.uint8)).save(changed)
            with self.assertRaises(ValueError):
                self.store.preannotation(self.image_id, 50)
            self.assertEqual(propose.call_count, calls)
        self.assertIsNone(self.store.annotation(self.image_id))

    def test_parameter_boundaries_are_checked_before_running_the_algorithm(self):
        with patch.object(server, "run_preannotation", side_effect=self.fake_proposal) as propose:
            for suffix in ("?sensitivity=-1", "?sensitivity=100.01", "?sensitivity=NaN", "?sensitivity=Inf",
                           "?sensitivity=", "?sensitivity=oops", "?sensitivity=20&sensitivity=30"):
                with self.subTest(query=suffix):
                    self.assertEqual(self.get(suffix)[0], 400)
            self.assertEqual(propose.call_count, 0)
            for suffix, expected in (("?sensitivity=0", 0), ("?sensitivity=100", 100), ("", 50)):
                status, response = self.get(suffix)
                self.assertEqual(status, 200)
                self.assertEqual(response["sensitivity"], expected)

    def test_bad_algorithm_shape_or_values_are_not_saved_as_labels_or_cached(self):
        for invalid in ("shape", "values"):
            with self.subTest(invalid=invalid):
                def bad(rgb, sensitivity=50):
                    proposal = self.fake_proposal(rgb, sensitivity)
                    proposal["lesion_mask"] = (np.zeros((2, 2), bool) if invalid == "shape"
                                                else np.full(rgb.shape[:2], 2, np.uint8))
                    return proposal
                before = self.annotation_state()
                with patch.object(server, "run_preannotation", side_effect=bad):
                    self.assertEqual(self.get()[0], 400)
                self.assertFalse(self.store.preannotation_cache)
                self.assertFalse(list((self.root / "preannotations").glob("*.json")))
                self.assertEqual(self.annotation_state(), before)
        with patch.object(server, "run_preannotation", side_effect=self.fake_proposal) as propose:
            self.assertEqual(self.get()[0], 200)
            self.assertEqual(propose.call_count, 1)

    def test_explicit_assisted_save_keeps_provenance_and_aux_masks_but_requires_later_review(self):
        payload = self.assisted_payload(reviewed=False)
        origin = np.zeros_like(self.lesion)
        origin[2:6, 3:9] = 2
        for field in ("proposal_adopted_png", "proposal_rejected_png", "glare_adopted_png",
                      "glare_rejected_png", "normal_adopted_png"):
            payload["metadata"][field] = fixtures.png_value(origin)
        self.store.save(self.image_id, payload)
        saved = self.store.annotation(self.image_id)["metadata"]
        self.assertEqual(saved["label_source"], "human_assisted")
        self.assertEqual(saved["preannotation"], self.provenance())
        self.assertFalse(saved["reviewed"])
        self.assertFalse(self.store.readiness()["can_train"])
        self.assertEqual(trainer.inspect_dataset(self.root)["reviewed_valid_images"], 0)
        for field in ("proposal_adopted_png", "proposal_rejected_png", "glare_adopted_png",
                      "glare_rejected_png", "normal_adopted_png"):
            restored, _ = server.decode_mask(saved[field], self.info["width"], self.info["height"])
            np.testing.assert_array_equal(restored, origin)
        payload["revision"] = 2
        payload["metadata"]["reviewed"] = True
        self.store.save(self.image_id, payload)
        self.assertEqual(trainer.inspect_dataset(self.root)["reviewed_valid_images"], 1)

    def test_raw_automatic_origin_or_incomplete_assisted_provenance_cannot_be_laundered_into_human_labels(self):
        variants = []
        for source in ("auto", "automatic_preannotation"):
            for field in ("annotation_source", "label_source"):
                item = self.payload()
                item["metadata"][field] = source
                variants.append(item)
        for flag in ("auto_generated", "automatic_labels"):
            item = self.payload()
            item["metadata"][flag] = True
            variants.append(item)
        for missing in ("sensitivity", "accepted_at"):
            item = self.assisted_payload(reviewed=True)
            item["metadata"]["preannotation"].pop(missing)
            variants.append(item)
        baseline = self.annotation_state()
        for item in variants:
            with self.subTest(metadata=item["metadata"]), self.assertRaises(ValueError):
                self.store.save(self.image_id, item)
            self.assertEqual(self.annotation_state(), baseline)
        self.assertIsNone(self.store.annotation(self.image_id))

    def test_auxiliary_origin_masks_reject_negative_class_values_or_wrong_dimensions_without_commit(self):
        self.store.save(self.image_id, self.payload())
        baseline = self.annotation_state()
        for invalid in (np.ones_like(self.lesion), np.zeros((2, 2), np.uint8)):
            payload = self.assisted_payload(revision=2)
            payload["metadata"]["proposal_adopted_png"] = fixtures.png_value(invalid)
            with self.assertRaises(ValueError):
                self.store.save(self.image_id, payload)
            self.assertEqual(self.annotation_state(), baseline)


class FrontendAdoptionCoreTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node is used only to exercise the existing pure JS adoption core")
    def test_adoption_preserves_manual_heads_and_rejection_only_removes_proposal_owned_positives(self):
        source = (Path(__file__).resolve().parent / "web" / "app.js").read_text(encoding="utf-8")
        script = r'''
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const context = {};
vm.runInNewContext(fs.readFileSync(0, 'utf8'), context);
const core = context.annotationCore;
const r = {width:8,height:1,lesion:Uint8Array.from([1,2,0,0,0,0,0,0]),glare:Uint8Array.from([0,0,2,1,0,0,0,0]),
 proposal:{lesion:Uint8Array.from([2,2,2,2,2,0,0,0]),glare:Uint8Array.from([0,2,2,2,0,2,0,0]),normal:Uint8Array.from([0,0,0,0,0,0,2,0])}};
core.adoptProposal(r);
assert.deepStrictEqual(Array.from(r.lesion),[1,2,2,2,2,0,1,0]);
assert.deepStrictEqual(Array.from(r.glare),[0,2,2,1,0,2,1,0]);
assert.strictEqual(r.proposalAdopted[1],0); // pre-existing manual positive is not machine-owned
assert.strictEqual(r.normalAdopted[6],2);
const rejected = core.rejectProposalComponent(r,Uint32Array.from([1,2,3,4]),'lesion');
assert.deepStrictEqual(Array.from(r.lesion),[1,2,0,0,0,0,1,0]);
assert.deepStrictEqual(Array.from(r.glare),[0,2,2,1,0,2,1,0]);
const diff = core.strokeDiff(r,rejected.changes,rejected.auxChanges);
core.applyDiff(r,diff,'before');
assert.deepStrictEqual(Array.from(r.lesion),[1,2,2,2,2,0,1,0]);
// Repainting an adopted positive marks it as manual even if its label stays 2.
core.paintSegment(r,[4.5,.5],[4.5,.5],1,'lesion');
assert.strictEqual(r.proposalAdopted[4],0);
core.rejectProposalComponent(r,Uint32Array.from([4]),'lesion');
assert.strictEqual(r.lesion[4],2);
// A normal proposal cannot fill an unknown head beneath another manual positive.
const partial = {width:3,height:1,lesion:Uint8Array.from([0,2,1]),glare:Uint8Array.from([2,0,0]),
 proposal:{lesion:new Uint8Array(3),glare:new Uint8Array(3),normal:Uint8Array.from([2,2,2])}};
core.adoptProposal(partial);
assert.deepStrictEqual(Array.from(partial.lesion),[0,2,1]);
assert.deepStrictEqual(Array.from(partial.glare),[2,0,1]);
assert.deepStrictEqual(Array.from(partial.normalAdopted),[0,0,2]);
process.stdout.write(JSON.stringify({ok:true}));
'''
        completed = subprocess.run([shutil.which("node"), "-e", script], input=source,
                                   text=True, encoding="utf-8", capture_output=True, timeout=15)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(json.loads(completed.stdout)["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
