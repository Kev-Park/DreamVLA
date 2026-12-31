"""Remove loaded wrist/object drift with bounded exact arm IK.

Use a measured native grip's relative wrist frames only during video-attributed
transport. Preserve root/legs, physical/motor fingers, object, source clock and
later withdrawal. A smooth onset/exit preserves the observed acquisition and
release ordering. This produces a hypothesis, not native pickup acceptance.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest


def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['probe','audit','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'];case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];assert digest(a.probe/case['data'])==case['data_sha256']
    bundle=json.loads(Path(raw['assets_path']).read_text());assert digest(Path(raw['assets_path']))==raw['assets_sha256'];refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());assert digest(refs/'manifest.json')==raw['reference_manifest_sha256'];c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    audit=json.loads(a.audit.read_text());assert audit['raw_data_sha256']==case['data_sha256'] and audit['task_motion_screen_passed']
    with np.load(a.audit.parent/'support_contact_masks.npz') as z:begin=float(z['time'][z['unsupported_carry']][0])
    donor=Path(c['finger_motor_reference']['source_static_data']);assert digest(donor)==c['finger_motor_reference']['source_static_data_sha256']
    model=RegisteredModel(refs,c);t,Q,O,names=model.load();prior=Q.copy()
    with np.load(donor) as z:held=z['qpos'][-1].copy();obj=z['object_pose_wxyz'][-1].copy();np.testing.assert_array_equal(z['joint_names'],np.array(names))
    model.pose(held,obj,names,collisions=False);A=Rotation.from_quat(obj[[4,5,6,3]]).as_matrix();relative={}
    for side in c['active_hands']:
        b=model.m.body(side+'_wrist_yaw_link').id;relative[side]=(A.T@(model.R@model.d.xpos[b]+model.t-obj[:3]),A.T@model.R@model.d.xmat[b].reshape(3,3))
    weight=smooth((t-(begin-.45))/.45);release=c.get('contact_release_evidence')
    if release:
        first,last=np.array(release['finger_opening_interval_frames'])/30;weight*=1-smooth((t-first)/(last-first))
    errors=[]
    for side,(offset,orientation) in relative.items():
        b=model.m.body(side+'_wrist_yaw_link').id;selected=[j for j,n in enumerate(names[:29]) if n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])];cols=7+np.array(selected);joints=np.array([model.m.joint(names[j]).id for j in selected]);dofs=model.m.jnt_dofadr[joints];limits=model.m.jnt_range[joints];previous=None
        for i in range(len(t)):
            if weight[i]<=1e-12:previous=Q[i,cols].copy();continue
            model.pose(prior[i],O[i],names,collisions=False);P=model.R@model.d.xpos[b]+model.t;B=model.R@model.d.xmat[b].reshape(3,3);R=Rotation.from_quat(O[i,[4,5,6,3]]).as_matrix();target=(1-weight[i])*P+weight[i]*(O[i,:3]+R@offset);delta=Rotation.from_matrix(B.T@R@orientation).as_rotvec();basis=B@Rotation.from_rotvec(weight[i]*delta).as_matrix()
            low=np.maximum(limits[:,0],prior[i,cols]-.18);high=np.minimum(limits[:,1],prior[i,cols]+.18)
            seed=prior[i,cols] if previous is None else previous+prior[i,cols]-prior[max(0,i-1),cols]
            def residual(value,jac=False):
                q=Q[i].copy();q[cols]=value;model.pose(q,O[i],names,collisions=False);p=model.R@model.d.xpos[b]+model.t;C=model.R@model.d.xmat[b].reshape(3,3)
                if jac:
                    J,K=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,J,K,b);return np.vstack([1000*model.R@J[:,dofs],100*basis.T@model.R@K[:,dofs],.0001*np.eye(len(value))])
                return np.r_[1000*(p-target),100*Rotation.from_matrix(basis.T@C).as_rotvec(),.0001*(value-prior[i,cols])]
            fit=least_squares(residual,np.clip(seed,low+1e-8,high-1e-8),jac=lambda v:residual(v,True),bounds=(low,high),max_nfev=45,ftol=1e-10,xtol=1e-10,gtol=1e-10);Q[i,cols]=fit.x;previous=fit.x.copy();r=residual(fit.x);errors.append(dict(side=side,time_s=float(t[i]),position_m=float(np.linalg.norm(r[:3])/1000),angle_rad=float(np.linalg.norm(r[3:6])/100),arm_delta_rad=float(abs(fit.x-prior[i,cols]).max())))
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    data['body_joint_positions']=Q[:,7:36];np.testing.assert_array_equal(Q[:,:7],prior[:,:7]);np.testing.assert_array_equal(Q[:,36:],prior[:,36:])
    evidence=dict(method=__doc__,source_reference_sha256=c['reference_sha256'],source_case_sha256=case['data_sha256'],source_audit_sha256=digest(a.audit),native_grip_sha256=digest(donor),unsupported_begin_s=begin,maximum_position_fit_error_m=max(v['position_m'] for v in errors),maximum_orientation_fit_error_rad=max(v['angle_rad'] for v in errors),maximum_arm_correction_rad=max(v['arm_delta_rad'] for v in errors),root_legs_fingers_object_clock_unchanged=True,requires_fresh_native_replay=True)
    a.output.mkdir(parents=True,exist_ok=False);out=a.output/'references';out.mkdir();m=copy.deepcopy(manifest)
    for v in m['clips']:
        dest=out/v['reference']
        if v['clip']!=a.clip:dest.symlink_to((refs/v['reference']).resolve());continue
        np.savez(dest,**data);v.update(reference_sha256=digest(dest),loaded_wrist_projection=evidence)
    (out/'manifest.json').write_text(json.dumps(m,indent=2));bundle['reference_dir']=str(out.resolve());profiles=[]
    for i in range(32):
        profile=copy.deepcopy(case['profile']);profile.update(label='loaded_wrist_projection_repeat'+str(i),parameters=[0.]*8,per_clip={v['clip']:(case['profile']['parameters'] if v['clip']==a.clip else [0.]*8) for v in m['clips']});profiles.append(profile)
    bundle['pickup_probe']=dict(profiles=profiles,search_rounds=1);(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,fit=errors),indent=2));print('LOADED_WRIST_PROJECTION',a.clip,evidence,flush=True)


if __name__=='__main__':main()
