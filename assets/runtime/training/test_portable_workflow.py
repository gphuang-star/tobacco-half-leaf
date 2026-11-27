"""Synthetic verification of public entry points; no user photos/labels used."""
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

import cli
from import_project import restore
from test_trainer import SyntheticDataset
import trainer
from merge_datasets import merge


def data_url(path, mime):
    return 'data:' + mime + ';base64,' + base64.b64encode(Path(path).read_bytes()).decode('ascii')


class PortableWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic_portable_')
        self.root = Path(self.temp.name)
        self.ds = SyntheticDataset(self.root)
        self.ds.data.update(schema='tobacco-training-dataset-v1', source_directory='synthetic-only', dataset_name='synthetic-only')
        self.ds.add('leaf_a', 'physical_leaf_A')
        self.ds.add('leaf_b', 'physical_leaf_B')

    def tearDown(self):
        self.temp.cleanup()

    def test_reviewed_all_unknown_is_skipped_before_group_split(self):
        self.ds.add('unknown', 'unknown_leaf', lesion=False, glare=False)
        readiness = trainer.inspect_dataset(self.ds.root)
        self.assertEqual(readiness['reviewed_valid_images'], 2)
        self.assertEqual(readiness['group_count'], 2)
        self.assertIn({'image_id': 'unknown', 'reason': 'all_unknown'}, readiness['skipped'])

    def test_merge_old_and_new_without_changing_sources(self):
        other = SyntheticDataset(self.root / 'new-project')
        other.data.update(schema='tobacco-training-dataset-v1', source_directory='synthetic-only', dataset_name='synthetic-only')
        other.add('leaf_c', 'physical_leaf_C')
        before = (self.ds.root / 'dataset.json').read_bytes()
        output = self.root / 'merged'
        self.assertEqual(merge([self.ds.root, other.root], output)['image_count'], 3)
        self.assertEqual(trainer.inspect_dataset(output)['group_count'], 3)
        self.assertEqual((self.ds.root / 'dataset.json').read_bytes(), before)
        dedup = self.root / 'deduplicated'
        self.assertEqual(merge([self.ds.root, self.ds.root], dedup)['identical_duplicates_skipped'], 2)

    def test_merge_rejects_conflicting_labels_for_same_original(self):
        import shutil
        other = self.root / 'conflicting-project'
        shutil.copytree(self.ds.root, other)
        Image.new('L', (48, 36), 1).save(other / 'masks/leaf_a_lesion.png')
        output = self.root / 'should-not-exist'
        with self.assertRaises(ValueError):
            merge([self.ds.root, other], output)
        self.assertFalse(output.exists())

    def test_zip_restore_regenerates_missing_thumbnails_and_keeps_labels(self):
        project = self.root / 'project.zip'
        with zipfile.ZipFile(project, 'w') as archive:
            for file in self.ds.root.rglob('*'):
                if file.is_file():
                    archive.write(file, 'dataset/' + file.relative_to(self.ds.root).as_posix())
        before = hashlib.sha256(project.read_bytes()).hexdigest()
        output = self.root / 'restored'
        result = restore(project, output)
        self.assertEqual(result['image_count'], 2)
        self.assertTrue((output / 'thumbnails/leaf_a.jpg').is_file())
        self.assertEqual(trainer.inspect_dataset(output)['reviewed_valid_images'], 2)
        from server import AnnotationStore
        self.assertEqual(len(AnnotationStore(output).image_list()['images']), 2)
        self.assertEqual(hashlib.sha256(project.read_bytes()).hexdigest(), before)
        with self.assertRaises(ValueError):
            restore(project, output)

    def test_zip_cannot_escape_new_dataset(self):
        project = self.root / 'bad.zip'
        with zipfile.ZipFile(project, 'w') as archive:
            archive.writestr('dataset/dataset.json', '{}')
            archive.writestr('../escape.txt', 'invalid')
        with self.assertRaises(ValueError):
            restore(project, self.root / 'bad-restored')
        self.assertFalse((self.root / 'escape.txt').exists())

    def test_offline_json_restore_preserves_overlap_and_unknown(self):
        row = self.ds.data['images'][0]
        image_id = row['id']
        ann = json.loads((self.ds.root / 'annotations' / (image_id + '.json')).read_text())
        image = self.ds.root / 'images' / (image_id + '.jpg')
        item = dict(image_id=image_id, name='synthetic.jpg', source_sha256=row['sha256'], width=row['width'], height=row['height'],
                    metadata=ann, revision=1, image_data_url=data_url(image, 'image/jpeg'))
        for head in ('lesion', 'glare'):
            item[head + '_png'] = data_url(self.ds.root / 'masks' / (image_id + '_' + head + '.png'), 'image/png')
        project = self.root / 'offline.json'
        project.write_text(json.dumps(dict(schema='leaf-annotation-project-v1', images=[item])), encoding='utf-8')
        output = self.root / 'json-restored'
        restore(project, output)
        for head in ('lesion', 'glare'):
            expected = np.asarray(Image.open(self.ds.root / 'masks' / (image_id + '_' + head + '.png')))
            actual = np.asarray(Image.open(output / 'masks' / (image_id + '_' + head + '.png')))
            np.testing.assert_array_equal(expected, actual)
        self.assertEqual(trainer.inspect_dataset(output)['reviewed_valid_images'], 1)
        from server import AnnotationStore
        self.assertEqual(len(AnnotationStore(output).image_list()['images']), 1)

    def test_train_predict_and_openable_gui_review_export(self):
        output = self.root / 'models'
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(['train', str(self.ds.root), str(output), '--trees', '4', '--max-depth', '4',
                             '--samples-per-image', '100', '--samples-per-head', '400'])
        self.assertEqual(code, 0)
        model = next(output.iterdir())
        report = json.loads((model / 'report.json').read_text(encoding='utf-8'))
        self.assertFalse(set(report['train_groups']) & set(report['heldout_groups']))
        self.assertTrue(report['independent_validation'])
        source = self.ds.root / 'images/leaf_a.jpg'
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        predictions = self.root / 'predictions'
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(['predict', '--model-dir', str(model), '--image', str(source), '--out', str(predictions),
                             '--quiet', '--export-efficacy'])
        self.assertEqual(code, 0)
        batch = json.loads(next(predictions.glob('*/batch_report.json')).read_text(encoding='utf-8'))
        self.assertEqual(batch['completed'], 1)
        session = Path(batch['results'][0]['review_session'])
        data = json.loads(session.read_text(encoding='utf-8'))
        self.assertFalse(data['images'][0]['reviewed'])
        self.assertEqual(data['trained_model_provenance']['model_sha256'], batch['model_sha256'])
        metrics = data['images'][0]['metrics']
        ck, tx = metrics['ck_lesion_px'], metrics['treatment_lesion_px']
        if ck:
            self.assertAlmostEqual(metrics['efficacy_percent'], (ck - tx) / ck * 100)
        else:
            self.assertIsNone(metrics['efficacy_percent'])
        from export_results import load_session
        restored = load_session(session)
        self.assertEqual(len(restored), 1)
        self.assertFalse(restored[0]['reviewed'])
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), source_hash)


if __name__ == '__main__':
    unittest.main()
