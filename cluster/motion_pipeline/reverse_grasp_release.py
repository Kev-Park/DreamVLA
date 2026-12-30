"""Reverse a verified insertion before following the observed withdrawal.

Rework only supported release targets of an attributed physical candidate.
Scene, independent object trajectory, fingers, initial placement, approach and
carry remain fixed. This target export is not a successful pickup claim.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .grasp_approach import project_release


def smooth(x):
    x=np.clip(x,0,1);return x*x*x*(10+x*(-15+6*x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);a=p.parse_args()
    bundle=json.loads((a.candidate/'bundle.json').read_text());refs=Path(bundle['reference_dir'])
    manifest=json.loads((refs/'manifest.json').read_text());clip=next(c for c in manifest['clips'] if c['clip']==a.clip)
    assert not clip.get('finger_motor_reference'),'Refine physical motion before virtual motor export'
    spec=clip['grasp_motion_targets'];assert digest(spec['path'])==spec['sha256']
    plan=json.loads(Path(spec['metadata']).read_text());case=plan['native_case'];assert digest(case['data'])==case['data_sha256']
    with np.load(case['data']) as z:held=z['qpos'][-1].copy();held_object=z['object_pose_wxyz'][-1].copy()
    with np.load(spec['path']) as z:targets={k:z[k].copy() for k in z.files}
    model=RegisteredModel(refs,clip);clock,Q,O,names=model.load()
    opening,departure=clip['contact_release_evidence']['finger_opening_interval_frames'];returned=clip['contact_release_evidence']['neutral_return_frame']
    assert plan['contact_release_evidence']['finger_opening_interval_frames']==[opening,departure]
    R=Rotation.from_quat(O[:,[4,5,6,3]]).as_matrix();heldR=Rotation.from_quat(held_object[[4,5,6,3]]).as_matrix()
    u=smooth((clock-clock[opening])/(clock[departure]-clock[opening]))
    release_checks={}
    for side in clip['active_hands']:
        key=side+'_position_world';before=targets[key].copy()
        offset=np.einsum('nij,j->ni',R,heldR.T@np.array(plan['native_grip_wrist_offset_world_m'][side]))
        targets[key][opening:departure]+=u[opening:departure,None]*offset[opening:departure]
        # Continue from the verified open aperture without jumping back to the
        # closed wrist location at the beginning of the source withdrawal arc.
        fade=1-smooth((clock[departure:]-clock[departure])/(clock[returned]-clock[departure]))
        targets[key][departure:]+=fade[:,None]*offset[departure:]
        targets[key],release_checks[side]=project_release(model,held,held_object,names,side,targets[key],targets[side+'_rotation_world'],Q[:,36:],O,opening,departure)
        np.testing.assert_array_equal(targets[key][:opening+1],before[:opening+1])
    a.output.mkdir(parents=True,exist_ok=False);newrefs=a.output/'references';newrefs.mkdir()
    file=a.output/'targets.npz';np.savez(file,**targets)
    evidence=dict(method=__doc__,parent_targets=str(Path(spec['path']).resolve()),parent_targets_sha256=digest(spec['path']),source_candidate_report_sha256=digest(a.candidate/'report.json'),reverse_verified_pregrasp_offset=True,withdrawal_checks=release_checks,physical_reference_unchanged_at_target_export=True,training_gate_passed=False)
    plan.update(release_refinement=evidence,wrist_offset_application='Reverse verified insertion while opening, then follow the source withdrawal with minimal radial hand/object clearance projection. Loaded prefix unchanged.')
    metadata=a.output/'targets.json';metadata.write_text(json.dumps(plan,indent=2))
    new=copy.deepcopy(manifest)
    for c in new['clips']:
        (newrefs/c['reference']).symlink_to((refs/c['reference']).resolve())
        if c['clip']==a.clip:
            c['grasp_motion_targets']=dict(path=str(file.resolve()),sha256=digest(file),metadata=str(metadata.resolve()))
            c['motion_revision_interval_frames']=[max(1,opening-3),len(Q)-1]
            c['release_refinement']=evidence
    (newrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(newrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    report=json.loads((a.candidate/'report.json').read_text());report.update(complete=True,accepted=False,executable=False,training_gate_passed=False,release_refinement=evidence)
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print('REVERSE_GRASP_RELEASE',a.clip,release_checks,flush=True)


if __name__=='__main__':main()
