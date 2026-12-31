"""A nearby supported carry can seed repair; hops and drops cannot."""
import copy
import pytest
from cluster.motion_pipeline.refinement_evidence import carry_input


def test_near_miss_can_seed_refinement_without_becoming_qualified():
    a=dict(complete=True,task_motion_screen_passed=False,metrics=dict(maximum_object_lift_m=.718,reference_lift_m=.717,
        carry_contact_fraction=.991,actual_unsupported_fraction_during_reference_carry=.981,
        carry_max_object_error_m=.021,actual_supported_finish_fraction=1.,endpoint_stable=True,final_position_error_m=.053))
    r=carry_input(a)
    assert r['source_is_near_miss'] and not r['qualification_inherited'] and not a['task_motion_screen_passed']
    for key,value in [('maximum_object_lift_m',.02),('carry_contact_fraction',.3),('actual_unsupported_fraction_during_reference_carry',.2),('endpoint_stable',False),('carry_max_object_error_m',.3)]:
        bad=copy.deepcopy(a);bad['metrics'][key]=value
        with pytest.raises(ValueError):carry_input(bad)
