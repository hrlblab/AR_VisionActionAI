import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np
from agent.rotation_guidance import prepare_plane,CameraPlanBinding
from agent.protocol_rotation import RotationPlan
from agent.next_piece_proposal import CandidateRecipe
from test_protocol_rotation import recipe_and_geometry
from test_surface_lattice import grid
from perception.surface_lattice import fit_lattice
from perception.stud_geometry import contact_geometry


def fixture():
    recipe,data=recipe_and_geometry()
    rd=recipe.model_dump();rd['parts']=rd['parts'][:3];rd['steps']=rd['steps'][:2]
    recipe=CandidateRecipe.model_validate(rd)
    data['parts'].pop('cap');data['steps']=data['steps'][:2]
    plan=RotationPlan(data,recipe)
    studs,mask=grid(4,2);image=np.zeros((*mask.shape,3),np.uint8)
    for s in studs:cv2.circle(image,tuple(map(int,s['center'])),8,(200,200,200),2)
    masks=np.array([mask,np.zeros_like(mask),np.zeros_like(mask)])
    cells=[contact_geometry(studs,ids,image.shape) for ids in ([0,1,4,5],[2,3,6,7])]
    surfaces={k:(image,masks,dict(cell=cell,receiverInstances={'root':0})) for k,cell in zip(('a','b'),cells)}
    anchors=[dict(cell=[i%4,i//4,1],pixel=s['center']) for i,s in enumerate(studs)]
    frame=dict(receiverId='root',anchors=anchors)
    with patch('agent.rotation_guidance._reference',return_value=(studs,fit_lattice(studs,mask))):
        plane,audit=prepare_plane(plan,surfaces,recipe,frame)
    protocol=SimpleNamespace(id='protocol',surfaces=surfaces,recipe=recipe)
    projected=dict(stage=0,targetId='a',candidate=1,candidates=[dict(mapping={'root':0,'a':1,'b':2})])
    lattice=dict(valid=True,candidates=[dict(cells[0]),dict(cells[1])],symmetryHypotheses=[
        dict(studIds=cells[0]['studIds'],referenceToCurrent=np.eye(3).tolist()),
        dict(studIds=cells[1]['studIds'],referenceToCurrent=[[-1,0,270],[0,-1,210],[0,0,1]]),
        dict(studIds=cells[1]['studIds'],referenceToCurrent=[[-1,0,270],[0,1,0],[0,0,1]])])
    return protocol,plan,plane,audit,image,masks,projected,lattice,frame,studs


class RotationGuidanceTests(unittest.TestCase):
    def test_all_steps_bound_only_after_fresh_gate_commit(self):
        p,plan,plane,audit,im,masks,projected,lattice,_,_=fixture()
        self.assertEqual(audit['reason'],'rotation_camera_plane_ready')
        binding=CameraPlanBinding()
        with patch('agent.rotation_guidance.contact_candidates',return_value=lattice):
            r=binding.resolve(p,im,masks,np.zeros(im.shape[:2],bool),projected,plan,plane)
        self.assertEqual(r['status'],'equivalent',r)
        self.assertIsNone(binding.orientation.binding)
        self.assertEqual(set(binding.pending[3]),{'a','b'})
        binding.commit()
        self.assertEqual(set(binding.overrides),{'a','b'})
        projected['stage']=1;projected['targetId']='b'
        with patch('agent.rotation_guidance.contact_candidates',side_effect=AssertionError('Must not reselect')):
            self.assertEqual(binding.resolve(p,im,masks,None,projected,plan,plane)['status'],'bound')

    def test_visibility_can_choose_equivalent_branch_but_not_mirror(self):
        p,plan,plane,_,im,masks,projected,lattice,_,_=fixture()
        lattice['candidates']=lattice['candidates'][1:]
        binding=CameraPlanBinding()
        with patch('agent.rotation_guidance.contact_candidates',return_value=lattice):
            r=binding.resolve(p,im,masks,None,projected,plan,plane)
        self.assertEqual(r['turn'],2,r)
        binding.commit()
        a=binding.overrides['a'][2]['cell']['centers']
        b=binding.overrides['b'][2]['cell']['centers']
        self.assertGreater(np.mean(a,axis=0)[0],np.mean(b,axis=0)[0])

    def test_stale_pending_does_not_commit_a_direction(self):
        p,plan,plane,_,im,masks,projected,lattice,_,_=fixture()
        binding=CameraPlanBinding()
        with patch('agent.rotation_guidance.contact_candidates',return_value=lattice):
            binding.resolve(p,im,masks,None,projected,plan,plane)
        binding.discard_pending();binding.commit()
        self.assertIsNone(binding.protocol_id);self.assertFalse(binding.overrides)

    def test_external_constraint_does_not_choose_from_only_visible_region(self):
        p,plan,plane,_,im,masks,projected,lattice,_,_=fixture()
        plan.policy='fixed';lattice['candidates']=lattice['candidates'][:1]
        binding=CameraPlanBinding()
        with patch('agent.rotation_guidance.contact_candidates',return_value=lattice):
            r=binding.resolve(p,im,masks,None,projected,plan,plane)
        self.assertEqual(r['status'],'different');self.assertTrue(r['requiresTaskConfirmation'])
        self.assertIsNone(binding.pending)

    def test_later_state_cannot_start_a_new_branch(self):
        p,plan,plane,_,im,masks,projected,_,_,_=fixture();projected['stage']=1
        r=CameraPlanBinding().resolve(p,im,masks,None,projected,plan,plane)
        self.assertEqual(r['reason'],'rotation_requires_initial_binding')

    def test_missing_surface_and_multilevel_plan_are_not_guessed(self):
        p,plan,_,_,_,_,_,_,frame,_=fixture()
        missing=copy.copy(p.surfaces);missing.pop('b')
        self.assertEqual(prepare_plane(plan,missing,p.recipe,frame)[1]['missingTargets'],['b'])
        recipe,data=recipe_and_geometry();stack=RotationPlan(data,recipe)
        surfaces=dict(p.surfaces,cap=p.surfaces['a'])
        self.assertEqual(prepare_plane(stack,surfaces,recipe,frame)[1]['reason'],'rotation_multiplane_registration_required')

    def test_frame_cannot_invent_or_omit_reference_studs(self):
        p,plan,_,_,_,masks,_,_,frame,studs=fixture()
        moved=copy.deepcopy(frame);moved['anchors'][0]['pixel'][0]+=20
        missing=copy.deepcopy(frame);missing['anchors'].pop()
        for changed in (moved,missing):
            with patch('agent.rotation_guidance._reference',return_value=(studs,fit_lattice(studs,masks[0]))):
                with self.assertRaises(ValueError):prepare_plane(plan,p.surfaces,p.recipe,changed)

    def test_wrong_side_prefix_holds_instead_of_switching_direction(self):
        p,plan,plane,_,im,masks,projected,lattice,_,_=fixture()
        binding=CameraPlanBinding()
        with patch('agent.rotation_guidance.contact_candidates',return_value=lattice):
            binding.resolve(p,im,masks,None,projected,plan,plane)
        binding.commit();projected['stage']=1
        projection=dict(referenceToCurrent=np.eye(3).tolist())
        for role,expected in (('a',True),('b',False)):
            current=masks.copy();current[1]=False
            poly=np.rint(binding.overrides[role][2]['cell']['polygon']).astype(np.int32)
            region=np.zeros(current.shape[1:],np.uint8);cv2.fillConvexPoly(region,poly,1)
            current[1]=region.astype(bool)
            result=binding.validate_prefix(p.recipe,projected,projection,current)
            self.assertEqual(result['valid'],expected,result)
        self.assertFalse(binding.validate_prefix(p.recipe,projected,{},masks)['valid'])


if __name__=='__main__':unittest.main()
