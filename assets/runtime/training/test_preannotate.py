"""Synthetic API/measurement guards, not an estimate of real-photo accuracy."""
import unittest
import cv2
import numpy as np

try:
    from .preannotate import propose, ALGORITHM_VERSION
except ImportError:
    from preannotate import propose, ALGORITHM_VERSION


def synthetic_leaf():
    rgb = np.zeros((900, 760, 3), np.uint8)
    cv2.ellipse(rgb, (380, 450), (285, 375), 0, 0, 360, (125, 145, 105), -1)
    cv2.circle(rgb, (300, 350), 38, (235, 230, 216), -1)
    cv2.circle(rgb, (470, 570), 48, (140, 105, 74), -1)
    return rgb


class PreannotationTests(unittest.TestCase):
    def test_boolean_same_shape_and_no_input_mutation(self):
        rgb = synthetic_leaf()
        original = rgb.copy()
        result = propose(rgb)
        np.testing.assert_array_equal(rgb, original)
        for name in ('lesion_mask', 'glare_mask', 'leaf_mask', 'normal_mask'):
            self.assertEqual(result[name].shape, rgb.shape[:2])
            self.assertEqual(result[name].dtype, np.bool_)
        self.assertEqual(result['algorithm_version'], ALGORITHM_VERSION)
        self.assertFalse(result['metadata']['trained'])
        self.assertTrue(result['metadata']['requires_human_review'])

    def test_muted_green_leaf_is_not_whole_leaf_positive(self):
        result = propose(synthetic_leaf())
        ratio = result['lesion_mask'].sum() / result['leaf_mask'].sum()
        self.assertGreater(ratio, .005)
        self.assertLess(ratio, .4)
        self.assertTrue(result['lesion_mask'][350, 300])
        self.assertTrue(result['lesion_mask'][570, 470])

    def test_glare_does_not_delete_a_pale_lesion(self):
        rgb = synthetic_leaf()
        cv2.circle(rgb, (300, 350), 38, (250, 249, 245), -1)
        result = propose(rgb)
        self.assertTrue(result['lesion_mask'][350, 300])
        self.assertTrue(result['glare_mask'][350, 300])
        self.assertTrue((result['lesion_mask'] & result['glare_mask']).any())

    def test_normal_suggestions_are_sparse_and_do_not_label_the_complement(self):
        result = propose(synthetic_leaf())
        normal = result['normal_mask']
        self.assertFalse((normal & ~result['leaf_mask']).any())
        self.assertFalse((normal & result['lesion_mask']).any())
        self.assertFalse((normal & result['glare_mask']).any())
        self.assertLessEqual(normal.sum(), result['leaf_mask'].sum() * .021)
        self.assertGreater((result['leaf_mask'] & ~normal & ~result['lesion_mask']).sum(), normal.sum())
        self.assertNotIn('labels', result)

    def test_uniform_frame_does_not_invent_a_leaf_or_healthy_labels(self):
        for colour in (0, 40, 180):
            result = propose(np.full((100, 120, 3), colour, np.uint8))
            self.assertFalse(any(result[name].any() for name in ('leaf_mask', 'lesion_mask', 'glare_mask', 'normal_mask')))

    def test_large_working_image_returns_original_coordinate_masks(self):
        rgb = cv2.resize(synthetic_leaf(), (1520, 1800), interpolation=cv2.INTER_NEAREST)
        result = propose(rgb)
        self.assertEqual(result['lesion_mask'].shape, (1800, 1520))
        self.assertTrue(result['lesion_mask'][700, 600])
        self.assertLess(result['metadata']['analysis_scale'], 1)

    def test_black_background_is_not_a_positive_or_normal_sample(self):
        result = propose(synthetic_leaf())
        for name in ('leaf_mask', 'lesion_mask', 'glare_mask', 'normal_mask'):
            self.assertFalse(result[name][:30].any())

    def test_invalid_inputs_fail_clearly(self):
        with self.assertRaises(ValueError):
            propose(np.zeros((50, 50), np.uint8))
        with self.assertRaises(ValueError):
            propose(np.zeros((50, 50, 3), np.float32))
        for sensitivity in (-1, 101, float('nan')):
            with self.assertRaises(ValueError):
                propose(synthetic_leaf(), sensitivity)


if __name__ == '__main__':
    unittest.main()
