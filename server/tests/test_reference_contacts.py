import unittest
import json
import cv2
import numpy as np
from perception.reference_contacts import (appearance,appearance_masks,primitive_ids,added_instance,
                                           projected_receivers,match_receivers,match_support_chain,filter_cells)
from agent.identified_contact_audit import unique_approved


def mask(y0,y1,x0,x1):
    result=np.zeros((100,100),bool)
    result[y0:y1,x0:x1]=True
    return result


class ReferenceContactTests(unittest.TestCase):
    def test_two_direct_receivers_not_single_support(self):
        masks=[mask(20,40,30,70),mask(40,60,20,50),mask(40,60,50,80)]
        result=projected_receivers(masks,0)
        self.assertTrue(result['valid'])
        self.assertEqual([r['instance'] for r in result['receivers']],[1,2])
        self.assertEqual(result['totalCoverage'],1)

    def test_single_receiver_ignores_lower_noncontacting_block(self):
        masks=[mask(20,40,30,70),mask(40,60,20,80),mask(60,80,20,80)]
        result=projected_receivers(masks,0)
        self.assertTrue(result['valid'])
        self.assertEqual([r['instance'] for r in result['receivers']],[1])

    def test_adjacent_table_placement_abstains(self):
        masks=[mask(20,40,30,50),mask(20,40,50,70)]
        self.assertFalse(projected_receivers(masks,0)['valid'])

    def test_floating_or_tiny_boundary_contact_abstains(self):
        for other in (mask(50,70,30,70),mask(40,60,30,34)):
            self.assertFalse(projected_receivers([mask(20,40,30,70),other],0)['valid'])

    def test_repeated_appearance_new_part_is_ambiguous(self):
        im=np.full((100,100,3),(30,30,180),np.uint8)
        result=added_instance(im,[mask(10,30,10,30)],im,[mask(10,30,10,30),mask(30,50,30,50)])
        self.assertFalse(result['valid'])

    def test_new_distinct_appearance_detected_without_color_names(self):
        before=np.full((100,100,3),(20,180,30),np.uint8)
        after=before.copy(); after[30:50,30:50]=(180,30,20)
        result=added_instance(before,[mask(10,30,10,30)],after,[mask(10,30,10,30),mask(30,50,30,50)])
        self.assertTrue(result['valid']); self.assertEqual(result['instance'],1)

    def test_circular_hue_handles_red_wrap(self):
        hsv=np.zeros((100,100,3),np.uint8)
        hsv[:,:50]=(1,200,180); hsv[:,50:] = (179,200,180)
        feature=appearance(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),np.ones((100,100),bool))
        self.assertGreater(feature[0],190)
        self.assertLess(abs(feature[1]),5)

    def test_composite_mask_is_not_extra_support(self):
        a,b=mask(20,40,20,40),mask(20,40,40,60)
        self.assertEqual(primitive_ids([a,b,a|b]),[0,1])

    def test_same_color_identity_duplicates_abstain(self):
        image=np.full((100,100,3),(20,180,30),np.uint8)
        result=match_receivers(image,[mask(10,30,10,30)],[0],image,
                              [mask(10,30,10,30),mask(40,60,40,60)])
        self.assertFalse(result['valid'])

    def test_candidate_must_cover_all_required_supports(self):
        masks=[mask(20,60,20,50),mask(20,60,50,80)]
        cells=[dict(id=0,centers=[[40,30],[60,30],[40,50],[60,50]]),
               dict(id=1,centers=[[55,30],[70,30],[55,50],[70,50]])]
        result=filter_cells(cells,masks,[0,1])
        self.assertTrue(result['unique']); self.assertEqual(result['cell'],0)
        self.assertFalse(filter_cells(cells+[dict(cells[0],id=2)],masks,[0,1])['unique'])

    def test_nested_mask_does_not_contaminate_parent_color(self):
        child=mask(20,50,30,60)
        parent=mask(20,70,20,70)
        image=np.full((100,100,3),220,np.uint8)
        image[child]=(0,100,240)
        residual=appearance_masks([child,parent])
        self.assertFalse((residual[0]&residual[1]).any())
        self.assertTrue(residual[1].any())
        result=match_receivers(image,[child],[0],image,[child,parent])
        self.assertTrue(result['valid'])
        self.assertEqual(result['matches'][0]['current'],0)

    def test_duplicate_masks_do_not_create_second_identity(self):
        a=mask(20,50,30,60)
        self.assertEqual(primitive_ids([a,a.copy()]),[0])

    def test_centered_overhang_uses_receiver_span(self):
        result=projected_receivers([mask(20,40,10,90),mask(40,65,35,65)],0)
        self.assertTrue(result['valid'])
        self.assertLess(result['totalCoverage'],.65)
        self.assertEqual(result['supportMode'],'local_centered_span')
        json.dumps(result)

    def test_offcenter_edge_touch_does_not_authorize_overhang(self):
        result=projected_receivers([mask(20,40,10,90),mask(40,65,10,30)],0)
        self.assertFalse(result['valid'])

    def test_chain_identity_ignores_mask_id_order(self):
        top=mask(20,40,35,65); bottom=mask(40,65,25,75); added=mask(5,20,10,90)
        result=match_support_chain([bottom,added,top],[2],1,[top,bottom],[bottom,top])
        self.assertTrue(result['valid'])
        self.assertEqual(result['matches'],[dict(reference=2,before=0,current=1)])

    def test_chain_identity_rejects_side_by_side_or_missing_parts(self):
        a=mask(20,40,10,30); b=mask(20,40,50,70); added=mask(5,20,10,70)
        self.assertFalse(match_support_chain([a,b,added],[0],2,[a,b],[a,b])['valid'])
        top=mask(20,40,35,65); bottom=mask(40,65,25,75)
        self.assertFalse(match_support_chain([top,bottom,added],[0],2,[top,bottom],[top])['valid'])

    def test_model_audit_requires_alternative_rejection(self):
        selected={'parsed':dict(verdict='supported',receiver_count=1)}
        for verdict in ['supported','uncertain']:
            self.assertFalse(unique_approved({0:selected,1:{'parsed':dict(verdict=verdict)}},{0:1},0))
        self.assertTrue(unique_approved({0:selected,1:{'parsed':dict(verdict='different')}},{0:1},0))
        self.assertFalse(unique_approved({0:selected},{0:2},0))


if __name__=='__main__': unittest.main()
