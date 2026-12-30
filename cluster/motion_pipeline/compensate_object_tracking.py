"""Propose bounded wrist-reference compensation from an attributed full carry.

Iterative learning on reconstruction references, not a feedback policy: use a
complete near-reference native carry to propose a small smooth rigid correction
to the active wrists. Keep scene, object reference, root, legs and finger motor
commands fixed. Every proposal still needs collision review and a new open-loop
native replay; the measured object is never installed as the reference.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit


def smooth(u):
    u=np.clip(u,0.,1.);return u*u*u*(10+u*(-15+6*u))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','probe','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
    a=p.parse_args();bundle=json.loads(a.assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    probe=json.loads((a.probe/'report.json').read_text());assert probe['complete'] and not probe['policy_evaluated']
    assert probe['object_pose_writes_after_initialization']==0 and not probe['artificial_support'] and not probe['disabled_colliders']
    case,=[v for v in probe['cases'] if v['clip']==a.clip and v['data']==a.case_data]
    assert case['reference_sha256']==c['reference_sha256']==digest(refs/c['reference'])
    assert max(abs(v) for v in case['profile']['parameters'])==0.,'Materialize and retest hand controls before compensating their reference'
    assert case['close_to_reference_during_lift_fraction']>=.8 and case['final_object_error_m']<.05,'Do not fit a dropped or failed transport path'
    raw=a.probe/a.case_data;assert digest(raw)==case['data_sha256']
    model=RegisteredModel(refs,c);clock,Q,O,names=model.load()
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    assert 'finger_physical_joint_positions' in data
    Q[:,36:]=data['finger_physical_joint_positions'];source=Q.copy()
    with np.load(raw) as z:
        t=z['time'].copy();actual=z['object_pose_wxyz'].copy()
    pos=np.stack([np.interp(clock,t,actual[:,j]) for j in range(3)],-1)
    measured=Slerp(t,Rotation.from_quat(actual[:,[4,5,6,3]]))(clock)
    desired=Rotation.from_quat(O[:,[4,5,6,3]])
    delta=gaussian_filter1d(.5*(O[:,:3]-pos),3.,axis=0)
    angle=gaussian_filter1d(.5*(desired*measured.inv()).as_rotvec(),3.,axis=0)
    delta*=np.minimum(1.,.01/np.maximum(np.linalg.norm(delta,axis=1),1e-12))[:,None]
    angle*=np.minimum(1.,np.deg2rad(3)/np.maximum(np.linalg.norm(angle,axis=1),1e-12))[:,None]
    moving=np.flatnonzero(O[:,2]-O[0,2]>.01);assert len(moving)>3
    onset=clock[moving[0]];strength=smooth((clock-onset)/.3)
    release=c.get('contact_release_evidence');assert release,'This proposal requires an attributed supported release'
    begin,end=np.array(release['finger_opening_interval_frames'])/30
    strength*=1-smooth((clock-begin)/max(end-begin,1/30))
    delta*=strength[:,None];angle*=strength[:,None];turn=Rotation.from_rotvec(angle).as_matrix()
    cols=np.array([7+j for j,n in enumerate(names) if (any(n.startswith(s+'_') for s in c['active_hands']) and any(k in n for k in ['shoulder','elbow','wrist'])) or (n.startswith('waist_') and n in c.get('local_repair_dofs',[]))])
    joints=np.array([model.m.joint(names[j-7]).id for j in cols]);dofs=model.m.jnt_dofadr[joints];bounds=model.m.jnt_range[joints]
    max_position=max_angle=0.;goals={}
    for i,q in enumerate(source):
        if strength[i]==0.:continue
        model.pose(q,O[i],names,collisions=False);target={}
        for side in c['active_hands']:
            b=model.m.body(side+'_wrist_yaw_link').id;pw=model.R@model.d.xpos[b]+model.t;Bw=model.R@model.d.xmat[b].reshape(3,3)
            position=O[i,:3]+turn[i]@(pw-O[i,:3])+delta[i];basis=turn[i]@Bw
            target[b]=(model.R.T@(position-model.t),model.R.T@basis)
        goals[i]=target
        def value(v,jac=False):
            row=q.copy();row[cols]=v;model.pose(row,O[i],names,collisions=False);out=[]
            for b,(position,basis) in target.items():
                if jac:
                    P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,b);out.extend([1000*P[:,dofs],-100*A[:,dofs]])
                else:out.extend([1000*(model.d.xpos[b]-position),100*Rotation.from_matrix(basis@model.d.xmat[b].reshape(3,3).T).as_rotvec()])
            out.append(.005*np.eye(len(v)) if jac else .005*(v-q[cols]));return np.vstack(out) if jac else np.concatenate(out)
        prev=Q[i-1,cols] if i else q[cols];lo=np.maximum(bounds[:,0]+1e-8,prev-7.2/30);hi=np.minimum(bounds[:,1]-1e-8,prev+7.2/30);assert (lo<hi).all()
        fit=least_squares(value,np.clip(q[cols],lo+1e-9,hi-1e-9),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=80,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        Q[i,cols]=fit.x;value(fit.x)
        for b,(position,basis) in target.items():
            max_position=max(max_position,float(np.linalg.norm(model.d.xpos[b]-position)));max_angle=max(max_angle,float(Rotation.from_matrix(basis@model.d.xmat[b].reshape(3,3).T).magnitude()))
    fixed=[i for i in range(Q.shape[1]) if i not in cols];np.testing.assert_array_equal(Q[:,fixed],source[:,fixed])
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest)
    metrics={};reviews=[]
    for label,V in [('parent',source),('candidate',Q)]:
        metrics[label]=audit(model,clock,V,O,names,True);file=states/(a.clip+'_'+label+'.npz');np.savez(file,time=clock,qpos=V,object_pose_wxyz=O,joint_names=np.array(names))
        reviews.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=file.name,data_sha256=digest(file),kinematic_calibration=c['kinematic_calibration'],termination=['Object-error compensation proposal; not a physical pickup']))
    evidence=dict(method=__doc__,source_report=str((a.probe/'report.json').resolve()),source_report_sha256=digest(a.probe/'report.json'),source_case_data=str(raw.resolve()),source_case_sha256=digest(raw),source_reference_sha256=c['reference_sha256'],position_gain=.5,rotation_gain=.5,maximum_translation_proposal_m=float(np.linalg.norm(delta,axis=1).max()),maximum_rotation_proposal_rad=float(np.linalg.norm(angle,axis=1).max()),maximum_ik_position_error_m=max_position,maximum_ik_orientation_error_rad=max_angle,scene_object_root_legs_and_motor_commands_fixed=True,requires_fresh_open_loop_native_replay=True)
    for v in new['clips']:
        target=outrefs/v['reference']
        if v['clip']!=a.clip:target.symlink_to((refs/v['reference']).resolve());continue
        updated={**data,'body_joint_positions':Q[:,7:36]};np.savez(target,**updated)
        v.update(reference_sha256=digest(target),object_tracking_compensation_history=[*v.get('object_tracking_compensation_history',[]),evidence])
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=reviews,protocol='kinematic_reference_refinement',policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,executable=False,training_gate_passed=False,method=__doc__,finished=time.time(),compensation=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2));print('OBJECT_TRACKING_COMPENSATION',a.clip,evidence,flush=True)


if __name__=='__main__':main()
