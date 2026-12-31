"""Reuse an attributed motor schedule after a geometry-only support correction.

Require identical clocks, physical fingers, joint names, acquisition prefix and
native scene/object assets. Replace motor/feedforward/load-offset data only;
preserve the corrected object and fitted body. No controller or physics changes.
This separates a motor-schedule hypothesis from the independent scene correction.
Fresh native and synchronized visual evidence remain mandatory.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['candidate','recipe','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);a=p.parse_args();b=json.loads((a.candidate/'bundle.json').read_text());r=json.loads((a.recipe/'bundle.json').read_text());refs=Path(b['reference_dir']);rr=Path(r['reference_dir']);m=json.loads((refs/'manifest.json').read_text());rm=json.loads((rr/'manifest.json').read_text());c=next(v for v in m['clips'] if v['clip']==a.clip);rc=next(v for v in rm['clips'] if v['clip']==a.clip)
for field in ['room','object']:
    assert digest(next(v for v in b['clips'] if v['clip']==a.clip)[field])==digest(next(v for v in r['clips'] if v['clip']==a.clip)[field])
assert digest(refs/c['reference'])==c['reference_sha256'] and digest(rr/rc['reference'])==rc['reference_sha256']
with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
with np.load(rr/rc['reference']) as z:recipe={k:z[k].copy() for k in z.files}
assert c['contact_interval']==rc['contact_interval'] and c['contact_release_evidence']['finger_opening_interval_frames']==rc['contact_release_evidence']['finger_opening_interval_frames']
common_parent=None
carry=c.get('supported_carry_revision');motor=rc.get('materialized_contact_preload')
if carry and motor:
    source=Path(carry['source_original_motor_reference'])
    assert digest(source)==carry['source_original_motor_reference_sha256']==motor['source_reference_sha256']
    assert carry['original_native_motor_commands_bitwise_preserved'] and carry['scene_and_object_fixed']
    with np.load(source) as z:parent={k:z[k].copy() for k in z.files}
    from .refinement_evidence import validate_carry_motor_composition
    validate_carry_motor_composition(data,recipe,parent,carry['safe_anchor_time_s'])
    common_parent=dict(reference=str(source),sha256=digest(source),safe_anchor_time_s=carry['safe_anchor_time_s'],body_branch_preserves_original_motors=True,motor_branch_preserves_original_body=True,candidate_physical_targets_retained=True)
else:
    for field in ['time','root_pose_wxyz','finger_physical_joint_positions','body_joint_names','finger_joint_names','source_video_time_s']:np.testing.assert_array_equal(data[field],recipe[field])
    start=c['support_orientation_refinement']['transition_frames'][0];np.testing.assert_array_equal(data['body_joint_positions'][:start+1],recipe['body_joint_positions'][:start+1]);np.testing.assert_array_equal(data['object_pose_wxyz'][:start+1],recipe['object_pose_wxyz'][:start+1])
changed=[]
for field in ['finger_joint_positions','finger_velocity_feedforward_rad','finger_loaded_motor_offset_fraction']:
    if field in recipe:data[field]=recipe[field].copy();changed.append(field)
a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();new=copy.deepcopy(m)
evidence=dict(method=__doc__,source_candidate_sha256=digest(a.candidate/'bundle.json'),source_recipe_sha256=digest(a.recipe/'bundle.json'),recipe_reference_sha256=rc['reference_sha256'],changed_fields=changed,physical_body_object_root_legs_fingers_and_clock_unchanged=True,requires_native_and_visual_validation=True)
evidence['common_parent_composition']=common_parent
for v in new['clips']:
    dst=outrefs/v['reference']
    if v['clip']!=a.clip:dst.symlink_to((refs/v['reference']).resolve());continue
    np.savez(dst,**data);v.update(reference_sha256=digest(dst),finger_motor_reference=copy.deepcopy(rc['finger_motor_reference']),motor_recipe_reuse=evidence)
    if 'materialized_contact_preload' in v:v['superseded_materialized_contact_preload']=v.pop('materialized_contact_preload')
(outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b['pickup_probe']=dict(profiles=[dict(label='recipe_zero_residual_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)])
(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2));print('MOTOR_RECIPE_REUSED',a.clip,changed,flush=True)
