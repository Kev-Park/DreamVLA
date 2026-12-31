"""Export the tested hand motor reference separately from its physical pose.

The existing motion schema supplies 14 reference PD targets plus six residual
closure controls. A settled finger position is not its motor target: replacing
one with the other discards the contact preload. Reproduce the tested reference
posture, preserve the fitted physical pose as an explicit audit channel, and
require a new complete native replay. No policy, gains or reward is changed.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

def smooth(x):
 x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
source=p.add_mutually_exclusive_group(required=True);source.add_argument('--search',type=Path);source.add_argument('--geometric-grip',type=Path)
p.add_argument('--clip',required=True);a=p.parse_args()
assets=json.loads(a.assets.read_text());src=Path(assets['reference_dir']);manifest=json.loads((src/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.clip)
if a.geometric_grip:
 from .grip_initialization import read
 with np.load(src/c['reference']) as z:names=z['body_joint_names'].tolist()+z['finger_joint_names'].tolist()
 raw,case,_,_,physical,screened_command=read(a.geometric_grip,names,a.clip)
 file=Path(case['data']);source_report=a.geometric_grip;fixture_file=None
else:
 source_report=a.search/'report.json';raw=json.loads(source_report.read_text());assert raw['complete'] and raw['search_complete'];case=next(c for c in raw['cases'] if c['clip']==a.clip)
 assert not raw.get('prescribed_body_constraint_diagnostic'),'Constrained-body diagnostics are not screened native motor references'
 assert case['retained_fraction']>=.95 and case['hand_geometry_screen_passed']
 file=a.search/case['data'];assert digest(file)==case['data_sha256']
 fixture_assets=Path(raw['assets_path']);assert digest(fixture_assets)==raw['assets_sha256'];fixture=json.loads(fixture_assets.read_text());assert fixture['static_fixture_provenance']['screen_clip']==a.clip
 fixture_refs=Path(fixture['reference_dir']);fc=next(c for c in json.loads((fixture_refs/'manifest.json').read_text())['clips'] if c['clip']==a.clip);fixture_file=fixture_refs/fc['reference'];assert digest(fixture_file)==fc['reference_sha256']
 with np.load(fixture_file) as z:
  baseline=z['finger_joint_positions'][0].copy();np.testing.assert_array_equal(z['finger_joint_positions'],np.tile(baseline,(len(z['time']),1)))
 with np.load(file) as z:physical=np.median(z['qpos'][-10:,36:],axis=0);screened_command=z['finger_target'].copy()
plan_spec=c['grasp_motion_targets'];assert digest(plan_spec['path'])==plan_spec['sha256'];meta=json.loads(Path(plan_spec['metadata']).read_text())
assert meta['native_case']['data_sha256']==case['data_sha256'],'The fitted physical grip must come from this exact tested case'
a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';refs.mkdir();new=copy.deepcopy(manifest)
for v in new['clips']:
 target=refs/v['reference']
 if v['clip']!=a.clip:target.symlink_to((src/v['reference']).resolve());continue
 with np.load(src/v['reference']) as z:data={k:z[k].copy() for k in z.files}
 physical_source=None
 if a.geometric_grip and 'finger_physical_joint_positions' in data:
  from .grip_initialization import motor_export_physical_source
  desired,physical_source=motor_export_physical_source(data,v,plan_spec['sha256'])
  data['finger_joint_positions']=desired.copy()
 else:assert 'finger_physical_joint_positions' not in data,'Motor-reference conversion may not be applied twice'
 t=data['time'];begin=meta['wrist_arrival_frame']/30;duration=meta['closure_duration_s'];strength=smooth((t-begin)/duration)
 release=v.get('contact_release_evidence')
 if release:
  first,last=np.array(release['finger_opening_interval_frames'])/30;strength*=1-smooth((t-first)/(last-first))
 mask=np.array([any(n.startswith(s+'_') for s in v['active_hands']) for n in data['finger_joint_names'].tolist()]);bias=(screened_command-physical)*mask
 desired=data['finger_joint_positions'].copy();data['finger_physical_joint_positions']=desired;data['finger_joint_positions']=desired+strength[:,None]*bias
 observed=None
 if a.geometric_grip and raw.get('observed_acquisition_path'):
  from .observed_acquisition_path import compose_motor
  from .native_hand_bounds import planning_bounds
  from .reference_diagnostics import RegisteredModel
  with np.load(plan_spec['path']) as z:
   np.testing.assert_array_equal(t,z['time']);physical_proposal=z['finger_physical_target'].copy();motor_proposal=z['finger_command_proposal'].copy()
  model=RegisteredModel(src,v);limits=planning_bounds(model,data['finger_joint_names'].tolist())
  command,observed=compose_motor(physical_proposal,motor_proposal,desired,limits)
  data['finger_joint_positions'][:,mask]=command[:,mask]
  data['finger_velocity_feedforward_rad']=np.zeros_like(desired)
 np.testing.assert_array_equal(data['finger_joint_positions'][:,~mask],desired[:,~mask]);np.savez(target,**data)
 evidence=dict(method=__doc__,source_physical_reference_sha256=v['reference_sha256'],source_physical_manifest_sha256=digest(src/'manifest.json'),source_search_report_sha256=None if a.geometric_grip else digest(source_report),source_geometric_initialization_sha256=digest(source_report) if a.geometric_grip else None,source_static_data_sha256=digest(file),source_fixture_reference_sha256=digest(fixture_file) if fixture_file else None,reference_minus_settled_finger_rad=bias.tolist(),physical_audit_channel='finger_physical_joint_positions',controller_channel='finger_joint_positions',screened_fourteen_motor_commands_baked=not bool(a.geometric_grip),unqualified_geometric_motor_proposal_baked=bool(a.geometric_grip),six_axis_residual_not_baked=[0.]*6,controller_law_unchanged=True,requires_fresh_native_full_motion_test=True)
 if observed:evidence.update(observed_acquisition_motor_export=observed,source_full_acquisition_screen_failed=raw['source_full_acquisition_screen_failed'],source_dense_targets_sha256=digest(plan_spec['path']))
 if physical_source:
  evidence['physical_export_source']=physical_source
  if 'materialized_contact_preload' in v:v['superseded_materialized_contact_preload']=v.pop('materialized_contact_preload')
 v.update(reference_sha256=digest(target),finger_motor_reference=evidence)
 if 'native_tracking_clearance' in v:v.setdefault('superseded_tracking_scenarios',[]).append(v.pop('native_tracking_clearance'))
(refs/'manifest.json').write_text(json.dumps(new,indent=2));assets['reference_dir']=str(refs.resolve());profiles=[]
for label,scale,offset,span in [('tested_reference',1.,0.,1.),('weaker',.8,0.,1.),('stronger',1.2,0.,1.),('reference_only',0.,0.,1.),('earlier',1.,-.1,1.),('later',1.,.15,1.),('slower',1.,0.,1.25),('tested_repeat',1.,0.,1.)]:
 controls=[0.]*8
 profiles.append(dict(label='motor_'+label,per_clip={v['clip']:controls if v['clip']==a.clip else [0.]*8 for v in new['clips']},ramp=True,time_offset_s=offset,ramp_duration_s=meta['closure_duration_s']*span))
if a.geometric_grip:profiles=[dict(label='unqualified_geometric_motor_proposal',parameters=[0.]*8,ramp=False)]
assets['pickup_probe']=dict(profiles=profiles,motor_reference_export=evidence,production_action_law_changed=False)
(a.output/'bundle.json').write_text(json.dumps(assets,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,evidence=evidence),indent=2));print('TESTED_MOTOR_REFERENCE_EXPORTED',a.clip,bias.tolist())
