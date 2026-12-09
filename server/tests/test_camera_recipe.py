import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from agent.camera_recipe import CameraRecipeProtocol
from agent.camera_guidance import attach_guidance
from test_projected_recipe_state import fixture,plan


class CameraRecipeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        image,masks=fixture()
        cv2.imwrite(str(self.root/'reference.jpg'),image)
        np.savez_compressed(self.root/'reference.npz',masks=masks)
        (self.root/'recipe.json').write_text(plan().model_dump_json())
        self.manifest=dict(schema='camera-recipe-v1',mode='assemble',files={name:hashlib.sha256((self.root/name).read_bytes()).hexdigest() for name in ('reference.jpg','reference.npz','recipe.json')})
        self.write_manifest()
    def write_manifest(self):
        (self.root/'protocol.json').write_text(json.dumps(self.manifest))
    def surface(self):
        cell=dict(id=7,polygon=[[20,20],[70,20],[70,70],[20,70]],centers=[[30,30],[60,30],[60,60],[30,60]])
        evidence=dict(accepted=True,selection=dict(parsed=dict(mode='contact_cell',cell_id=7)),
            audit=dict(parsed=dict(verdict='supported')),cell=cell)
        self.manifest['placementSurfaces']={'p1':dict(image='reference.jpg',masks='reference.npz',
            evidence='selection.json',cell=cell,receiverInstances={'p0':0})}
        return evidence
    def save_evidence(self,evidence):
        f=self.root/'selection.json';f.write_text(json.dumps(evidence))
        self.manifest['files'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        self.write_manifest()
    def test_surface_selection_must_be_audited_and_bound(self):
        e=self.surface();self.save_evidence(e)
        self.assertIn('p1',CameraRecipeProtocol(self.root).surfaces)
        e['audit']['parsed']['verdict']='uncertain';self.save_evidence(e)
        with self.assertRaisesRegex(ValueError,'accepted'):CameraRecipeProtocol(self.root)
        e['audit']['parsed']['verdict']='supported';e['selection']['parsed']['cell_id']=9;self.save_evidence(e)
        with self.assertRaisesRegex(ValueError,'identity differs'):CameraRecipeProtocol(self.root)
    def test_surface_evidence_cannot_be_unbound_or_edited(self):
        e=self.surface();self.save_evidence(e)
        (self.root/'selection.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'changed'):CameraRecipeProtocol(self.root)
        self.save_evidence(e);del self.manifest['files']['selection.json'];self.write_manifest()
        with self.assertRaisesRegex(ValueError,'Unbound'):CameraRecipeProtocol(self.root)
    def test_explicit_human_review_binds_target_cell_and_job(self):
        e=self.surface();e.update(accepted=False,jobHash='job-binding');e['audit']['parsed']['verdict']='different'
        self.manifest['placementSurfaces']['p1']['approval']='user-review.json'
        review=dict(schema='surface-target-review-v1',jobsSha256='job-binding',jobs=[dict(targetId='p1',cellId=7,decision='approve')])
        def write_review():
            f=self.root/'user-review.json';f.write_text(json.dumps(review))
            self.manifest['files'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
            self.save_evidence(e)
        write_review();self.assertIn('p1',CameraRecipeProtocol(self.root).surfaces)
        review['jobs'][0]['cellId']=6;write_review()
        with self.assertRaisesRegex(ValueError,'accepted'):CameraRecipeProtocol(self.root)
        review['jobs'][0]['cellId']=7;review['jobsSha256']='other';write_review()
        with self.assertRaisesRegex(ValueError,'mismatch'):CameraRecipeProtocol(self.root)
    def test_surface_uses_preplacement_receiver_and_serializes_current_studs(self):
        e=self.surface();self.save_evidence(e)
        p=CameraRecipeProtocol(self.root);im,masks=fixture(0)
        projection=dict(valid=True,reason='current_stud_surface_target',projectionType='observed_stud_contact',
            polygon=e['cell']['polygon'],studCenters=e['cell']['centers'])
        with patch('agent.camera_recipe.project_destination',return_value=projection) as call:
            analysis,contact=p.analyze_with_contact(im,masks,np.zeros((0,*im.shape[:2]),bool))
        self.assertEqual(call.call_args.kwargs['surface'],e['cell'])
        self.assertEqual(call.call_args.args[-3],-1)
        result=attach_guidance(dict(sessionId='s',sourceFrameId=1,sourceSha256='h',width=380,height=240,
            state=0,contact=contact,indicator=contact['geometry'],gate=dict(eligible=True,fresh=True)),p)
        self.assertEqual(result['guidance']['projectionType'],'observed_stud_contact')
        self.assertAlmostEqual(result['guidance']['studCenters'][0]['x'],30/380)
        self.assertFalse(result['guidance']['canAdvanceStep'])
    def test_installation_uses_registered_destination_not_loose_piece(self):
        p=CameraRecipeProtocol(self.root);image,masks=fixture(0)
        destination=[[80,120],[130,120],[130,150],[80,150]]
        with patch('agent.camera_recipe.project_destination',return_value=dict(valid=True,reason='receiver_registered_2d_goal',
                projectionType='reference_silhouette_2d',polygon=destination)) as registration:
            analysis,contact=p.analyze_with_contact(image,masks,np.zeros((0,*image.shape[:2]),bool))
        self.assertEqual(registration.call_args.args[-2],[(0,0)])
        self.assertEqual(contact['geometry']['polygon'],destination)
        self.assertEqual(analysis['state'],0)
        self.assertTrue(contact['allowed']);self.assertEqual(contact['target'],'p1')
        result=attach_guidance(dict(sessionId='s',sourceFrameId=1,sourceSha256='h',width=380,height=240,
            state=0,contact=contact,indicator=contact['geometry'],gate=dict(eligible=True,fresh=True)),p)
        self.assertEqual(result['guidance']['purpose'],'proposal')
        self.assertEqual(result['guidance']['kind'],'propose_place')
        self.assertEqual(result['guidance']['projectionType'],'reference_silhouette_2d')
        self.assertTrue(result['guidance']['visible'])
        self.assertFalse(result['guidance']['canAdvanceStep'])
    def test_unique_topology_uses_current_studs_without_view_selection(self):
        e=self.surface();self.save_evidence(e)
        p=CameraRecipeProtocol(self.root);image,masks=fixture(0)
        cell=dict(e['cell'],studIds=[0,1,2,3])
        with patch('agent.camera_recipe.project_destination',return_value=dict(valid=False,reason='placement_receiver_matches_missing')), \
                patch('perception.surface_lattice.contact_candidates',return_value=dict(valid=True,candidates=[cell])), \
                patch('perception.lattice_context.resolve_context',return_value=dict(resolved=True,reason='current_stud_topology_target',selected=cell)):
            analysis,contact=p.analyze_with_contact(image,masks,np.zeros((0,*image.shape[:2]),bool))
        self.assertTrue(contact['allowed']);self.assertNotIn('viewCalibration',analysis)
        self.assertEqual(contact['geometry']['studCenters'],cell['centers'])
        result=attach_guidance(dict(sessionId='s',sourceFrameId=1,sourceSha256='h',width=380,height=240,
            state=0,contact=contact,indicator=contact['geometry'],gate=dict(eligible=True,fresh=True)),p)
        self.assertTrue(result['guidance']['visible']);self.assertFalse(result['guidance']['canAdvanceStep'])
        self.assertIn('2D proposal',result['userHint'])

    def test_inconsistent_context_requests_reobservation_not_confirmation(self):
        e=self.surface();self.save_evidence(e)
        p=CameraRecipeProtocol(self.root);image,masks=fixture(0)
        for reason in ('placement_context_incomplete','placement_context_conflict','placement_context_target_blocked'):
            with patch('agent.camera_recipe.project_destination',return_value=dict(valid=False,reason='placement_receiver_matches_missing')), \
                    patch('perception.surface_lattice.contact_candidates',return_value=dict(valid=True,candidates=[e['cell']])), \
                    patch('perception.lattice_context.resolve_context',return_value=dict(resolved=False,reason=reason)):
                analysis,contact=p.analyze_with_contact(image,masks,np.zeros((0,*image.shape[:2]),bool))
            self.assertFalse(contact['allowed']);self.assertNotIn('viewCalibration',analysis)
            self.assertEqual(contact['reason'],reason)
    def test_failed_destination_does_not_fall_back_to_pickup_box(self):
        p=CameraRecipeProtocol(self.root);image,masks=fixture(0)
        analysis,contact=p.analyze_with_contact(image,masks,np.zeros((0,*image.shape[:2]),bool))
        self.assertEqual(analysis['state'],0)
        self.assertFalse(contact['allowed']);self.assertNotIn('geometry',contact)
        self.assertTrue(contact['reason'].startswith('placement_'))

    def test_whole_plan_binding_never_falls_back_to_canonical_end(self):
        from types import SimpleNamespace
        from agent.rotation_guidance import CameraPlanBinding
        e=self.surface();self.save_evidence(e)
        p=CameraRecipeProtocol(self.root);image,masks=fixture(0)
        p.rotation_plan=SimpleNamespace(id='plan');p.rotation_plane={}
        binding=CameraPlanBinding();binding.protocol_id=p.id;binding.overrides=p.surfaces
        with patch('agent.camera_recipe.project_destination',return_value=dict(valid=False,reason='placement_receiver_matches_missing')), \
                patch('perception.surface_lattice.contact_candidates',side_effect=AssertionError('Must not reselect')):
            analysis,contact=p.analyze_with_contact(image,masks,np.zeros((0,*image.shape[:2]),bool),plan_binding=binding)
        self.assertFalse(contact['allowed'])
        self.assertEqual(contact['reason'],'rotation_bound_target_relocalization_failed')
        self.assertNotIn('viewCalibration',analysis)

    def test_missing_plan_is_not_relabelled_as_user_orientation_ambiguity(self):
        e=self.surface();self.save_evidence(e)
        p=CameraRecipeProtocol(self.root);image,masks=fixture(0)
        with patch('agent.camera_recipe.project_destination',return_value=dict(valid=False,reason='placement_receiver_matches_missing')), \
                patch('perception.surface_lattice.contact_candidates',return_value=dict(valid=True,candidates=[e['cell']])), \
                patch('perception.lattice_context.resolve_context',return_value=dict(resolved=False,reason='placement_context_unavailable')):
            analysis,contact=p.analyze_with_contact(image,masks,np.zeros((0,*image.shape[:2]),bool))
        self.assertFalse(contact['allowed']);self.assertNotIn('viewCalibration',analysis)
        self.assertEqual(contact['reason'],'rotation_protocol_incomplete')
    def test_failed_receiver_matching_reports_the_actual_stage(self):
        p=CameraRecipeProtocol(self.root)
        result=attach_guidance(dict(sessionId='s',sourceFrameId=3,sourceSha256='h',width=380,height=240,
            state=0,contact=dict(allowed=False,reason='placement_receiver_matches_missing'),
            analysis=dict(placement=dict(receiverRegistration=[dict(current=2,matches=0)])),
            gate=dict(eligible=True,fresh=True)),p)
        self.assertFalse(result['guidance']['visible'])
        self.assertIn('Step recognized',result['userHint'])
        self.assertIn('0/8 feature matches',result['userHint'])
    def test_inverse_recipe_has_distinct_binding(self):
        assembly=CameraRecipeProtocol(self.root);removal=CameraRecipeProtocol(self.root,mode='remove')
        self.assertNotEqual(assembly.id,removal.id)
        self.assertEqual(removal.mode,'remove')
    def test_occluded_final_state_is_not_admitted(self):
        p=CameraRecipeProtocol(self.root);image,masks=fixture()
        analysis,contact=p.analyze_with_contact(image,masks,masks[:1])
        self.assertEqual(analysis['state'],-1);self.assertFalse(contact['allowed'])
    def test_missing_inventory_abstains(self):
        p=CameraRecipeProtocol(self.root);image,masks=fixture(0)
        analysis,contact=p.analyze_with_contact(image,masks[:3],np.zeros((0,*image.shape[:2]),bool))
        self.assertEqual(analysis['state'],-1);self.assertFalse(contact['allowed'])
    def test_changed_recipe_binding_is_rejected(self):
        (self.root/'recipe.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'changed'):CameraRecipeProtocol(self.root)
    def test_remove_reverses_visual_state_and_proposal(self):
        self.manifest['mode']='remove';self.write_manifest()
        p=CameraRecipeProtocol(self.root);image,masks=fixture()
        analysis,contact=p.analyze_with_contact(image,masks,np.zeros((0,*image.shape[:2]),bool))
        self.assertEqual(analysis['state'],0);self.assertEqual(contact['target'],'p4')
        self.assertEqual(contact['geometry']['kind'],'propose_remove')


if __name__=='__main__':unittest.main()
