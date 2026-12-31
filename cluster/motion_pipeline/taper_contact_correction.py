"""Taper an attributed local correction through the preserved acquisition.

Body, desired physical digits and motor-reference corrections share one smooth
onset. The original approach stays bitwise unchanged. This is an unqualified
proposal with fresh full-trajectory geometry/continuity evidence; only a new
free-object native replay can establish whether the grasp survives.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from .reference_diagnostics import RegisteredModel, digest
from .stance_lock import audit


def envelope(clock,onset,duration):
    u=np.clip((clock-onset)/duration,0.,1.)
    return u**3*(10+u*(-15+6*u))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['candidate','baseline','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--clip',required=True)
    a=p.parse_args()
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    baseline=json.loads((a.baseline/'bundle.json').read_text());base_refs=Path(baseline['reference_dir'])
    old=next(v for v in json.loads((base_refs/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
    c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    assert digest(refs/c['reference'])==c['reference_sha256'] and digest(base_refs/old['reference'])==old['reference_sha256']
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    with np.load(base_refs/old['reference']) as z:base={k:z[k].copy() for k in z.files}
    for key in ['time','root_pose_wxyz','object_pose_wxyz','joint_names']:
        if key in data:np.testing.assert_array_equal(data[key],base[key])
    first=c['measured_task_contact_refinement']['acquisition_prefix_fixed_until_frame']
    clock=data['time'];onset=float(clock[first])
    body_delta=data['body_joint_positions']-base['body_joint_positions']
    motor_delta=data['finger_joint_positions']-base['finger_joint_positions']
    # Quintic smoothstep has a peak derivative of 1.875. Budget correction
    # velocity separately from the original motion, without changing native
    # joint limits. Bound the minimum transition to half a second.
    duration=max(.5,1.875*float(abs(body_delta).max())/.5,
                 1.875*float(abs(motor_delta).max())/1.)
    weight=envelope(clock,onset,duration)[:,None]
    parent=np.c_[data['root_pose_wxyz'],data['body_joint_positions'],data['finger_physical_joint_positions']]
    for key in ['body_joint_positions','finger_joint_positions','finger_physical_joint_positions']:
        data[key]=base[key]+weight*(data[key]-base[key])
        np.testing.assert_array_equal(data[key][clock<=onset],base[key][clock<=onset])
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir()
    new=copy.deepcopy(manifest);evidence=dict(method=__doc__,source_candidate_sha256=digest(a.candidate/'bundle.json'),baseline_sha256=digest(a.baseline/'bundle.json'),
        onset_s=onset,duration_s=duration,body_correction_velocity_budget_rad_s=.5,motor_correction_velocity_budget_rad_s=1.,
        initial_approach_body_and_motor_commands_bitwise_preserved=True,scene_root_legs_object_and_clock_unchanged=True,fresh_native_required=True)
    for v in new['clips']:
        dst=outrefs/v['reference']
        if v['clip']!=a.clip:dst.symlink_to((refs/v['reference']).resolve());continue
        np.savez(dst,**data);v.update(reference_sha256=digest(dst),contact_correction_taper=evidence)
    candidate=np.c_[data['root_pose_wxyz'],data['body_joint_positions'],data['finger_physical_joint_positions']]
    model=RegisteredModel(refs,c);_,_,O,names=model.load();metrics={};cases=[]
    for label,Q in [('parent',parent),('candidate',candidate)]:
        f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=clock,qpos=Q,object_pose_wxyz=O,joint_names=np.array(names))
        metrics[label]=audit(model,clock,Q,O,names,True)
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),kinematic_calibration=c['kinematic_calibration'],termination=['Tapered correction hypothesis; native pickup pending']))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve())
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2))
    print('CONTACT_CORRECTION_TAPER',a.clip,onset,duration,metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)


if __name__=='__main__':main()
