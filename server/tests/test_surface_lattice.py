import unittest
from unittest.mock import patch
import cv2
import numpy as np
from perception.surface_lattice import fit_lattice,contact_candidates
from perception.stud_geometry import contact_geometry


def grid(cols=4,rows=2):
    mask=np.zeros((300,400),bool);mask[75:75+rows*30,75:75+cols*30]=True
    studs=[dict(id=i,center=[90+x*30,90+y*30],axes=[12,16],instance=0)
        for i,(x,y) in enumerate(( (x,y) for y in range(rows) for x in range(cols) ))]
    return studs,mask


class LatticeTests(unittest.TestCase):
    def test_dimensions_are_inferred_not_fixed_to_test_base(self):
        for cols,rows in ((3,2),(4,2),(5,2),(3,3)):
            studs,mask=grid(cols,rows);result=fit_lattice(studs,mask)
            self.assertTrue(result['valid'],result)
            self.assertEqual(sorted([result['cols'],result['rows']]),sorted([cols,rows]))
            self.assertFalse(result['orientationResolved'])
    def test_rotation_and_scale_do_not_define_physical_orientation(self):
        studs,mask=grid();matrix=cv2.getRotationMatrix2D((200,150),38,.85)
        transformed=cv2.warpAffine(mask.astype('uint8'),matrix,(400,300)).astype(bool)
        for s in studs:
            s['center']=cv2.transform(np.float32([[s['center']]]),matrix)[0,0].tolist()
            s['axes']=(np.array(s['axes'])*.85).tolist()
        result=fit_lattice(studs,transformed)
        self.assertTrue(result['valid'],result);self.assertFalse(result['orientationResolved'])
    def test_missing_clutter_and_wrong_mask_do_not_invent_studs(self):
        studs,mask=grid()
        self.assertFalse(fit_lattice(studs[:4],mask)['valid'])
        self.assertFalse(fit_lattice(studs,np.zeros_like(mask))['valid'])
        self.assertFalse(fit_lattice(studs*3,mask)['valid'])
    def test_all_symmetries_are_offered_without_an_automatic_winner(self):
        for cols,rows,expected in ((4,2,2),(5,2,2),(3,3,4)):
            studs,mask=grid(cols,rows);lattice=fit_lattice(studs,mask)
            cell=contact_geometry(studs,[0,1,cols,cols+1],mask.shape)
            image=np.zeros((*mask.shape,3),np.uint8);empty=np.zeros(mask.shape,bool)
            # Permuting detector IDs must not pick a different physical target.
            changed=[dict(s,id=90-s['id']) for s in reversed(studs)]
            with patch('perception.surface_lattice._reference',return_value=(studs,lattice)),patch('perception.surface_lattice.detect_studs',return_value=changed):
                result=contact_candidates(image,mask,image,mask,empty,empty,cell)
                blocked=contact_candidates(image,mask,image,mask,np.ones(mask.shape,bool),empty,cell)
            self.assertTrue(result['valid'],result)
            self.assertEqual(len(result['candidates']),expected)
            self.assertFalse(result['orientationResolved']);self.assertNotIn('selected',result)
            self.assertFalse(blocked['valid'])


if __name__=='__main__':unittest.main()
