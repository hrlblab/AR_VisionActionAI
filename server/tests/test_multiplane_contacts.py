import copy
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from agent.protocol_rotation import RotationPlan
from perception.multiplane_contacts import locate,resolve_equivalence,surface_state,_rectangle
from test_protocol_rotation import recipe_and_geometry


def scene(stage,shift=(0,0)):
    recipe,data=recipe_and_geometry();plan=RotationPlan(data,recipe)
    image=np.zeros((400,520,3),np.uint8);masks=np.zeros((4,400,520),bool)
    mapping={p.id:i for i,p in enumerate(recipe.parts)}
    matrix=np.array([[30,0,120+shift[0]],[0,30,150+shift[1]],[0,0,1]],float)
    st=surface_state(plan,recipe,stage)
    for role in st['present']:
        poly=cv2.perspectiveTransform(_rectangle(plan.parts[role])[None],matrix)[0]
        r=np.zeros((400,520),np.uint8);cv2.fillConvexPoly(r,np.rint(poly).astype(int),1)
        for i in range(4):masks[i]&=~r.astype(bool)
        masks[mapping[role]]=r.astype(bool)
    for role,i in mapping.items():
        if role not in st['present']:masks[i,280:320,50+90*i:95+90*i]=True
    studs=[]
    for role,(x,y,z) in st['exposed']:
        p=cv2.perspectiveTransform(np.float32([[[x,y]]]),matrix)[0,0]
        studs.append(dict(id=len(studs),center=p.tolist(),axes=[12,16],instance=mapping[role],residual=0))
    return plan,recipe,image,masks,mapping,matrix,studs


class MultiplaneTests(unittest.TestCase):
    def test_each_height_uses_its_current_rims_not_base_transform(self):
        for stage,shift in ((0,(0,0)),(1,(21,14)),(2,(80,-55))):
            plan,recipe,im,masks,mapping,h,studs=scene(stage,shift)
            result=locate(plan,recipe,stage,im,masks,[],mapping,observed_studs=studs)
            decision=resolve_equivalence(plan,result.get('candidates',[]),stage)
            self.assertTrue(decision['valid'],(stage,result,decision))
            contacts=np.float32([c[:2] for r,c in surface_state(plan,recipe,stage)['contacts']])
            expected=cv2.perspectiveTransform(contacts[None],h)[0]
            actual=np.asarray(decision['selected']['studCenters'])
            if stage>0:self.assertLess(np.linalg.norm(expected[:,None]-actual[None,:],axis=2).min(axis=1).max(),.01)
            self.assertEqual(decision['selected']['height'],surface_state(plan,recipe,stage)['height'])

    def test_missing_rim_does_not_invent_fourth_contact(self):
        plan,recipe,im,masks,mapping,h,studs=scene(1)
        self.assertFalse(locate(plan,recipe,1,im,masks,[],mapping,observed_studs=studs[:3])['valid'])

    def test_wrong_owner_does_not_form_a_bridge(self):
        plan,recipe,im,masks,mapping,h,studs=scene(2)
        for s in studs:s['instance']=mapping['a']
        self.assertFalse(locate(plan,recipe,2,im,masks,[],mapping,observed_studs=studs)['valid'])

    def test_visible_studs_contradict_a_claimed_installed_prefix(self):
        plan,recipe,im,masks,mapping,h,studs=scene(0)
        self.assertFalse(locate(plan,recipe,1,im,masks,[],mapping,observed_studs=studs)['valid'])

    def test_occlusion_never_creates_orientation_evidence(self):
        plan,recipe,im,masks,mapping,h,studs=scene(0)
        result=locate(plan,recipe,0,im,masks,np.ones((1,*im.shape[:2]),bool),mapping,observed_studs=studs)
        self.assertTrue(result['valid'])
        self.assertTrue(all(not c['available'] for c in result['candidates']))
        self.assertEqual(resolve_equivalence(plan,result['candidates'],0)['reason'],'plane_destination_obstructed')

    def test_mirror_cannot_be_selected_when_other_pose_is_hidden(self):
        plan,recipe,im,masks,mapping,h,studs=scene(0)
        result=locate(plan,recipe,0,im,masks,[],mapping,observed_studs=studs)
        cells=result['candidates'][:1];mirror=copy.deepcopy(cells[0]);mirror['available']=False
        mirror['planeToImage']=(np.asarray(mirror['planeToImage'])@np.diag([-1,1,1])).tolist()
        self.assertFalse(resolve_equivalence(plan,cells+[mirror],0)['valid'])

    def test_fixed_world_direction_needs_external_anchor(self):
        plan,recipe,im,masks,mapping,h,studs=scene(0)
        result=locate(plan,recipe,0,im,masks,[],mapping,observed_studs=studs);plan.policy='fixed'
        self.assertEqual(resolve_equivalence(plan,result['candidates'],0)['reason'],'plane_external_anchor_required')


if __name__=='__main__':unittest.main()
