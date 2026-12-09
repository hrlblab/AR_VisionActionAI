import copy
import unittest
from agent.next_piece_proposal import CandidateRecipe
from agent.protocol_rotation import RotationPlan,ProtocolOrientation


def recipe_and_geometry():
    recipe=CandidateRecipe.model_validate(dict(usable=True,uncertainty='',
        parts=[dict(id=k,finalCandidate=i,description=k,role=k) for i,k in enumerate(('root','a','b','cap'))],
        initialParts=['root'],steps=[dict(targetId=k,receiverIds=r,beforeView=i,afterView=i+1,instruction=k)
            for i,(k,r) in enumerate((('a',['root']),('b',['root']),('cap',['a','b'])))]))
    box=lambda xs,z:[[x,y,z] for x in xs for y in range(2)]
    parts=dict(root=box(range(4),0),a=box(range(2),1),b=box(range(2,4),1),cap=box(range(1,3),2))
    data=dict(schema='assembly-rotation-v1',center2=[3,1],orientationPolicy='object_relative',fixedParts=[],
        parts=parts,steps=[dict(targetId='a',contacts={'root':parts['a']}),
                          dict(targetId='b',contacts={'root':parts['b']}),
                          dict(targetId='cap',contacts={'a':box([1],2),'b':box([2],2)})])
    return recipe,data


class ProtocolRotationTests(unittest.TestCase):
    def setUp(self):
        self.recipe,self.data=recipe_and_geometry()
        self.plan=RotationPlan(self.data,self.recipe)

    def test_whole_stack_180_equivalent_but_rectangle_90_not(self):
        self.assertEqual(self.plan.equivalent_turns(),[0,2])
        variant=self.plan.variant(2)
        self.assertEqual(self.plan.compare(**variant)['status'],'equivalent')
        self.assertEqual(variant['steps'][2]['contacts']['a'],[(2,0,2),(2,1,2)])

    def test_executed_prefix_cannot_be_rotated_independently(self):
        self.assertEqual(self.plan.equivalent_turns(1),[0])
        result=self.plan.compare(**self.plan.variant(2),stage=1)
        self.assertEqual(result['status'],'different')

    def test_rotating_only_one_step_is_not_whole_plan_equivalence(self):
        variant=copy.deepcopy(self.plan.variant(0))
        variant['steps'][2]=self.plan.variant(2)['steps'][2]
        self.assertEqual(self.plan.compare(**variant)['status'],'different')

    def test_external_constraints_not_silently_dropped(self):
        self.data['orientationPolicy']='fixed'
        self.assertEqual(RotationPlan(self.data,self.recipe).equivalent_turns(),[0])
        self.data['orientationPolicy']='object_relative';self.data['fixedParts']=['a']
        self.assertEqual(RotationPlan(self.data,self.recipe).equivalent_turns(),[0])

    def test_reflections_are_not_supported_transform_ids(self):
        for turn in (-1,4,'mirror',True):
            with self.assertRaises(ValueError):self.plan.variant(turn)

    def test_missing_geometry_contacts_and_changed_roles_rejected(self):
        for mutation in (lambda d:d['parts'].pop('cap'),lambda d:d['steps'].pop(),
                         lambda d:d['steps'][2]['contacts'].pop('a'),
                         lambda d:d['steps'][0]['contacts']['root'].pop(),
                         lambda d:d.update(orientationPolicy='unknown')):
            d=copy.deepcopy(self.data);mutation(d)
            with self.assertRaises(ValueError):RotationPlan(d,self.recipe)

    def test_overlapping_volumes_and_invented_joints_rejected(self):
        d=copy.deepcopy(self.data);d['parts']['cap'][0]=d['parts']['a'][0]
        with self.assertRaises(ValueError):RotationPlan(d,self.recipe)
        d=copy.deepcopy(self.data);d['steps'][0]['contacts']['root'][0]=[9,9,1]
        with self.assertRaises(ValueError):RotationPlan(d,self.recipe)

    def test_binding_is_session_local_and_immutable(self):
        binding=ProtocolOrientation();binding.bind('p',self.plan,2)
        for stage in range(3):
            self.assertEqual(binding.step('p',self.plan.id,stage),self.plan.variant(2)['steps'][stage])
        self.assertEqual(binding.step('p',self.plan.id,3,'remove'),self.plan.variant(2)['steps'][2])
        for args in (('p',self.plan,0),('other',self.plan,2)):
            with self.assertRaises(ValueError):binding.bind(*args)
        self.assertIsNone(ProtocolOrientation().binding)
        with self.assertRaises(ValueError):binding.step('p','changed',0)

    def test_returned_data_cannot_mutate_binding(self):
        b=ProtocolOrientation();out=b.bind('p',self.plan,2);out['turn']=0
        step=b.step('p',self.plan.id,0);step['contacts'].clear()
        self.assertEqual(b.binding['turn'],2)
        self.assertTrue(b.step('p',self.plan.id,0)['contacts'])

    def test_role_renaming_is_generic(self):
        d=copy.deepcopy(self.data);rd=self.recipe.model_dump()
        rename={k:'other_'+str(i) for i,k in enumerate(d['parts'])}
        for p in rd['parts']:p['id']=rename[p['id']]
        rd['initialParts']=[rename[k] for k in rd['initialParts']]
        for s in rd['steps']:
            s['targetId']=rename[s['targetId']];s['receiverIds']=[rename[k] for k in s['receiverIds']]
        d['parts']={rename[k]:v for k,v in d['parts'].items()}
        for s in d['steps']:
            s['targetId']=rename[s['targetId']];s['contacts']={rename[k]:v for k,v in s['contacts'].items()}
        self.assertEqual(RotationPlan(d,CandidateRecipe.model_validate(rd)).equivalent_turns(),[0,2])

    def test_square_base_supports_90_but_chiral_layout_cannot_be_mirrored(self):
        rd=self.recipe.model_dump()
        for step in rd['steps']:step['receiverIds']=['root']
        d=copy.deepcopy(self.data);d['center2']=[3,3]
        d['parts']=dict(root=[[x,y,0] for x in range(4) for y in range(4)],
                        a=[[0,0,1]],b=[[1,0,1]],cap=[[1,1,1]])
        d['steps']=[dict(targetId=k,contacts={'root':d['parts'][k]}) for k in ('a','b','cap')]
        plan=RotationPlan(d,CandidateRecipe.model_validate(rd))
        self.assertEqual(plan.equivalent_turns(),[0,1,2,3])
        reflected=plan.variant(0)
        for key,cells in reflected['parts'].items():
            reflected['parts'][key]=[(3-x,y,z) for x,y,z in cells]
        for step in reflected['steps']:
            step['contacts']['root']=[(3-x,y,z) for x,y,z in step['contacts']['root']]
        self.assertEqual(plan.compare(**reflected)['status'],'different')


if __name__=='__main__':unittest.main()
