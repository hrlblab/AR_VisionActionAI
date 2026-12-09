import unittest
import cv2
import numpy as np

from agent.next_piece_proposal import CandidateRecipe
from perception.projected_recipe_state import infer_projected_stage
from perception.role_signature import audit_role


def fixture(stage=4):
    image=np.full((240,380,3),55,np.uint8)
    boxes=[(80,150,180,180),(80,120,180,150),(80,90,130,120),(130,90,180,120),(80,60,130,90)]
    colors=[(30,30,220),(20,140,235),(170,50,180),(220,100,30),(220,100,30)]
    masks=np.zeros((5,240,380),bool)
    for i,(x0,y0,x1,y1) in enumerate(boxes):
        if i>stage:
            x0,y0,x1,y1=260,10+(i-1)*45,260+(x1-x0),10+(i-1)*45+(y1-y0)
        masks[i,y0:y1,x0:x1]=True
        image[masks[i]]=colors[i]
    return image,masks


def plan():
    return CandidateRecipe(usable=True,uncertainty='',
        parts=[dict(id=f'p{i}',finalCandidate=i,description='synthetic part',role='reference role') for i in range(5)],
        initialParts=['p0'],steps=[dict(targetId=f'p{i}',receiverIds=['p0'],beforeView=i-1,afterView=i,
                                      instruction='Synthetic addition') for i in range(1,5)])


class ProjectedRecipeTests(unittest.TestCase):
    def test_assembly_selects_loose_next_piece_not_last_attached(self):
        reference,rm=fixture()
        for stage in (0,1,3,4):
            image,masks=fixture(stage)
            result=infer_projected_stage(plan(),reference,rm,image,masks,mode='assemble')
            self.assertTrue(result['valid'],result)
            self.assertEqual(result['stage'],stage)
            self.assertEqual(result['candidate'],stage+1 if stage<4 else -1)
            self.assertFalse(result['physicalCompletion'])

    def test_assembly_same_color_loose_twins_abstain(self):
        reference,rm=fixture();image,masks=fixture(2)
        result=infer_projected_stage(plan(),reference,rm,image,masks,mode='assemble')
        self.assertFalse(result['valid'])
        self.assertEqual(result['reason'],'ambiguous_projected_target')

    def test_all_prefixes_and_same_color_roles(self):
        reference,rm=fixture()
        for stage in range(5):
            image,masks=fixture(stage)
            result=infer_projected_stage(plan(),reference,rm,image,masks)
            self.assertTrue(result['valid'],result)
            self.assertEqual(result['stage'],stage)
            if stage:self.assertEqual(result['candidate'],stage)
            self.assertFalse(result['identityVerified'])
            self.assertFalse(result['physicalCompletion'])

    def test_sam_id_reordering_not_a_recipe_change(self):
        reference,rm=fixture()
        image,masks=fixture(3)
        result=infer_projected_stage(plan(),reference,rm,image,masks[::-1].copy())
        self.assertTrue(result['valid'],result)
        self.assertEqual(result['candidate'],1)

    def test_wrong_same_color_removal_is_not_forced_into_expected_prefix(self):
        reference,rm=fixture()
        image,masks=fixture()
        image[masks[3]]=55
        masks[3]=np.roll(masks[3],130,axis=1)
        image[masks[3]]=[220,100,30]
        result=infer_projected_stage(plan(),reference,rm,image,masks)
        self.assertFalse(result['valid'])

    def test_missing_piece_is_not_removal_confirmation(self):
        reference,rm=fixture()
        image,masks=fixture(3)
        result=infer_projected_stage(plan(),reference,rm,image,masks[:4])
        self.assertFalse(result['valid'])
        self.assertEqual(result['reason'],'incomplete_or_extra_inventory')

    def test_extra_unexplained_piece_is_not_discarded(self):
        reference,rm=fixture()
        image,masks=fixture(3)
        extra=np.zeros((1,240,380),bool);extra[0,205:225,20:50]=True
        image[extra[0]]=[100,220,20]
        result=infer_projected_stage(plan(),reference,rm,image,np.concatenate([masks,extra]))
        self.assertFalse(result['valid'])

    def test_search_exhaustion_abstains(self):
        reference,rm=fixture()
        result=infer_projected_stage(plan(),reference,rm,reference,rm,max_search=1)
        self.assertEqual(result['reason'],'identity_search_exhausted')

    def test_wrong_color_candidate_rejected_without_language_model(self):
        image,masks=fixture()
        result=audit_role(image,masks,image,masks,4,1,list(range(5)))
        self.assertFalse(result['valid'])
        self.assertEqual(result['reason'],'target_appearance_mismatch')

    def test_loose_target_fails_retained_neighbor_check(self):
        ref,rm=fixture()
        image,masks=fixture(2)
        result=audit_role(ref,rm,image,masks,3,3,[0,1,2,3])
        self.assertFalse(result['valid'])


if __name__=='__main__':unittest.main()
