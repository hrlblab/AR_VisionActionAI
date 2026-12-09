import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from perception.contact_cells import enumerate_cells,mask_roi,cell_gallery
from perception.stud_geometry import annotate
from agent.contact_cell_selection import CellSelection
from agent.contact_cell_audit import CellAudit


def studs(points):
    return [dict(id=i,center=p,axes=[10,14],angle=0,instance=0,residual=0)
            for i,p in enumerate(points)]


class ContactCellTests(unittest.TestCase):
    def test_regular_grid_enumerates_adjacent_cells_only(self):
        points=studs([[40+20*x,40+20*y] for x in range(4) for y in range(2)])
        cells=enumerate_cells(points,(140,160))
        self.assertEqual(len(cells),3)
        self.assertTrue(all(len(c['studIds'])==4 for c in cells))

    def test_scrambled_stud_order_preserves_geometry(self):
        points=studs([[40,40],[60,40],[60,60],[40,60]])
        a=enumerate_cells(points,(100,100))
        b=enumerate_cells(points[::-1],(100,100))
        self.assertEqual(len(a),len(b))
        np.testing.assert_allclose(a[0]['center'],b[0]['center'])

    def test_tiny_or_highly_skewed_group_rejected(self):
        for points in ([[40,40],[60,41],[80,45],[60,44]],
                       [[40,40],[44,40],[44,44],[40,44]]):
            self.assertEqual(enumerate_cells(studs(points),(120,120)),[])

    def test_clutter_is_bounded(self):
        self.assertEqual(enumerate_cells(studs([[40,40]]*65),(100,100)),[])

    def test_mask_roi_and_empty_masks(self):
        mask=np.zeros((100,120),bool)
        mask[40:60,40:60]=True
        self.assertEqual(mask_roi([mask],mask.shape),[28,28,72,72])
        self.assertEqual(mask_roi([],mask.shape),[0,0,120,100])

    def test_gallery_does_not_modify_input(self):
        image=np.zeros((100,100,3),np.uint8)
        points=studs([[40,40],[60,40],[60,60],[40,60]])
        cells=enumerate_cells(points,image.shape)
        gallery=cell_gallery(image,cells,[10,10,90,90])
        self.assertEqual(gallery.shape[1],400)
        self.assertFalse(image.any())

    def test_contract_supports_abstention_and_different_relations(self):
        choice=CellSelection(mode='adjacent_placement',cell_id=-1,reason='Same level, no contact studs.')
        self.assertEqual(choice.cell_id,-1)
        for relation in ['on_one_support','across_supports','same_level_adjacent','unknown']:
            result=CellAudit(relation=relation,receiving_supports='Unknown',verdict='uncertain',reason='Occluded')
            self.assertEqual(result.verdict,'uncertain')


if __name__=='__main__': unittest.main()
