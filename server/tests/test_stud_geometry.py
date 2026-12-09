import unittest
import cv2
import numpy as np
from perception.stud_geometry import detect_studs, contact_geometry, annotate
from agent.stud_selection import StudSelection


def studs(points):
    return [dict(id=i, center=p, axes=[10, 14], angle=0, instance=0, residual=0)
            for i, p in enumerate(points)]


class StudGeometryTests(unittest.TestCase):
    def setUp(self):
        self.points = studs([[40, 40], [60, 40], [60, 60], [40, 60]])

    def test_valid_cell_extrapolates_half_pitch(self):
        result = contact_geometry(self.points, [0, 1, 2, 3], (100, 100))
        self.assertTrue(result['valid'])
        self.assertFalse(result['physicalCompletion'])
        self.assertFalse(result['calibrated'])
        np.testing.assert_allclose(np.min(result['polygon'], axis=0), [30, 30])
        np.testing.assert_allclose(np.max(result['polygon'], axis=0), [70, 70])

    def test_duplicate_and_unknown_ids_rejected(self):
        for ids in ([0, 1, 2, 2], [0, 1, 2, 10], [], [0, 1, 2]):
            self.assertFalse(contact_geometry(self.points, ids, (100, 100))['valid'])

    def test_collinear_rejected(self):
        points = studs([[20, 20], [40, 20], [60, 20], [80, 20]])
        self.assertFalse(contact_geometry(points, [0, 1, 2, 3], (100, 100))['valid'])

    def test_no_jump_over_observed_stud(self):
        points = studs([[40, 40], [80, 40], [80, 80], [40, 80], [60, 60]])
        result = contact_geometry(points, [0, 1, 2, 3], (120, 120))
        self.assertEqual(result['reason'], 'selection_spans_other_studs')

    def test_out_of_frame_footprint_rejected(self):
        points = studs([[5, 5], [35, 5], [35, 35], [5, 35]])
        self.assertFalse(contact_geometry(points, [0, 1, 2, 3], (100, 100))['valid'])

    def test_detector_requires_mask(self):
        image = np.zeros((200, 200, 3), np.uint8)
        cv2.ellipse(image, (70, 70), (10, 7), 0, 0, 360, (255, 255, 255), 2)
        self.assertEqual(detect_studs(image, []), [])
        mask = np.ones((200, 200), bool)
        found = detect_studs(image, [mask])
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0]['center'], [70, 70], atol=2)

    def test_overlay_preserves_source(self):
        image = np.zeros((100, 100, 3), np.uint8)
        result = annotate(image, self.points, [0, 1, 2, 3])
        self.assertTrue(result.any())
        self.assertFalse(image.any())

    def test_open_rim_needs_broad_angular_pixel_support(self):
        image=np.zeros((240,240,3),np.uint8)
        mask=np.ones((1,240,240),bool)
        cv2.ellipse(image,(100,100),(12,9),0,0,335,(160,160,160),2)
        found=detect_studs(image,mask,multi_contrast=True)
        self.assertTrue(any(np.linalg.norm(np.array(s['center'])-[100,100])<2 for s in found))
        image[:]=0
        cv2.ellipse(image,(100,100),(12,9),0,0,90,(160,160,160),2)
        found=detect_studs(image,mask,multi_contrast=True)
        self.assertFalse(any(np.linalg.norm(np.array(s['center'])-[100,100])<2 for s in found))
        self.assertEqual(detect_studs(np.zeros_like(image),mask,multi_contrast=True),[])

    def test_selection_ids_not_coordinates(self):
        parsed = StudSelection(mode='adjacent_placement', stud_ids=[],
                               instruction='Place beside support.', evidence='No receiving studs.')
        self.assertEqual(parsed.stud_ids, [])


if __name__ == '__main__':
    unittest.main()
