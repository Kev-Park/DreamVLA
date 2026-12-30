"""Correct unreachable free-hand poses without changing native command limits.

Project physical finger references into the commandable range measured in the
same native embodiment. Require loaded poses to be unchanged. Body, object,
clock and native physics remain fixed. Any new collision needs the existing
local window repair before motor-reference regeneration and fresh native tests.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .native_hand_bounds import planning_bounds
from .stance_lock import audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','native-probe','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);a=p.parse_args();bundle=json.loads(a.assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());clip,=[c for c in manifest['clips'] if c['clip']==a.clip]
    path=a.native_probe/'report.json';raw=json.loads(path.read_text());assert raw['complete'];source_assets=Path(raw['assets_path']);assert digest(source_assets)==raw['assets_sha256'];source_refs=Path(json.loads(source_assets.read_text())['reference_dir']);source_clip=next(c for c in json.loads((source_refs/'manifest.json').read_text())['clips'] if c['clip']==a.clip)
    assert source_clip['kinematic_calibration']==clip['kinematic_calibration'],'Native bounds need the same calibrated embodiment'
    spec=dict(path=str(path.resolve()),sha256=digest(path),scope='Position-command soft bounds measured from the unchanged native controller, not a hardware or physics change')
    meta=copy.deepcopy(clip);meta['native_hand_target_limits']=spec;model=RegisteredModel(refs,meta);clock,Q,O,names=model.load();np.testing.assert_array_equal(raw['finger_target_limits_rad']['names'],names[29:]);bounds=planning_bounds(model,names[29:]);result=Q.copy();result[:,36:]=np.clip(Q[:,36:],bounds[:,0],bounds[:,1])
    first=clip['contact_interval'][0];last=clip.get('contact_release_evidence',{}).get('finger_opening_interval_frames',[len(Q)])[0]
    np.testing.assert_array_equal(result[first:last],Q[first:last]);np.testing.assert_array_equal(result[:,:36],Q[:,:36])
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest);metrics={};paired=dict(complete=True,cases=[],policy_evaluated=False)
    for label,values in [('parent',Q),('candidate',result)]:
        metrics[label]=audit(model,clock,values,O,names,True);file=states/(a.clip+'_'+label+'.npz');np.savez(file,time=clock,qpos=values,object_pose_wxyz=O,joint_names=np.array(names));paired['cases'].append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=file.name,data_sha256=digest(file),frames=len(clock),duration_s=float(clock[-1]),termination=['Physical-pose command-bound correction; unpromoted kinematic candidate'],kinematic_calibration=clip['kinematic_calibration']))
    evidence=dict(method=__doc__,source_reference_sha256=clip['reference_sha256'],native_limits=spec,maximum_free_pose_change_rad=float(abs(result-Q).max()),loaded_interval_frames=[first,last-1],loaded_poses_bitwise_preserved=True,root_body_object_clock_unchanged=True)
    for c in new['clips']:
        target=outrefs/c['reference']
        if c['clip']!=a.clip:target.symlink_to((refs/c['reference']).resolve());continue
        with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
        assert 'finger_physical_joint_positions' not in data,'Use a physical planning export, then regenerate the motor references'
        data['finger_joint_positions']=result[:,36:];np.savez(target,**data);c.update(reference_sha256=digest(target),native_hand_target_limits=spec,native_hand_bound_projection=evidence,motion_revision_interval_frames=[0,len(Q)-1])
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    for item in paired['cases']:
        attributed=refs if item['label']=='parent' else outrefs;item.update(reference_dir=str(attributed.resolve()),reference_manifest_sha256=digest(attributed/'manifest.json'))
    (states/'report.json').write_text(json.dumps(paired,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,calibration=clip['kinematic_calibration'],initialization=dict(path=str((states/(a.clip+'_parent.npz')).resolve()),sha256=digest(states/(a.clip+'_parent.npz'))),method=__doc__,clips=[dict(clip=a.clip,metrics=metrics)],native_hand_bound_projection=evidence),indent=2));print('NATIVE_HAND_BOUNDS_BOUND',a.clip,evidence['maximum_free_pose_change_rad'],metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)


if __name__=='__main__':main()
