"""Propose minimal object-path clearance for a measured successful carry.

Keep source orientation, acquisition prefix, supported endpoint and scene fixed.
Bound position corrections to 3 cm, correction speed to 0.1 m/s and correction
acceleration to 0.75 m/s^2. Source video remains the fidelity prior. This is an
unqualified data proposal requiring grasp retargeting, visual review and fresh
native free-object replay; query margins never change simulation physics.
"""
import argparse,json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import osqp
import mujoco as mj
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());checked=json.loads(a.audit.read_text())
    assert raw['complete'] and checked['task_motion_screen_passed']
    case,=[c for c in raw['cases'] if c['clip']==a.clip and c['data']==a.case_data]
    assert digest(a.probe/case['data'])==case['data_sha256']==checked['raw_data_sha256']
    bundle=json.loads(Path(raw['assets_path']).read_text());refs=Path(bundle['reference_dir'])
    c=next(c for c in json.loads((refs/'manifest.json').read_text())['clips'] if c['clip']==a.clip)
    model=RegisteredModel(refs,c);clock,Q,O,names=model.load();n=len(clock);size=3*n
    anchor=c['retained_native_grasp']['anchor_frame']
    base_margin=min(.02,float(checked['metrics']['carry_max_object_error_m'])+.002)
    extent=next(v['extent'] for v in bundle['clips'] if v['clip']==a.clip)
    radius=.5*np.linalg.norm(extent)
    angles=(Rotation.from_quat(O[-1,[4,5,6,3]]).inv()*Rotation.from_quat(O[:,[4,5,6,3]])).magnitude()
    remaining=np.sqrt(np.linalg.norm(O[:,:3]-O[-1,:3],axis=1)**2+(radius*angles)**2)
    u=np.clip(remaining/.03,0.,1.);margin=base_margin*u**3*(10+u*(-15+6*u));margin[:anchor+1]=0.
    fixed=(np.arange(n)<=anchor)|(remaining<1e-7)
    lower=np.full((n,3),-.03);upper=np.full((n,3),.03);lower[fixed]=0.;upper[fixed]=0.
    I=sp.eye(size,format='csc');D=sp.kron(sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n)),sp.eye(3),format='csc')
    D2=sp.kron(sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n)),sp.eye(3),format='csc')
    H=(I+2*D.T@D+100*D2.T@D2).tocsc()
    linear=sp.vstack([I,D,D2],format='csc');lo=np.r_[lower.ravel(),np.full(3*(n-1),-.1/30),np.full(3*(n-2),-.75/900)];hi=np.r_[upper.ravel(),np.full(3*(n-1),.1/30),np.full(3*(n-2),.75/900)]
    original_margin=model.m.geom_margin.copy()
    # Inflate only the planner's broad-phase query distance. mj_geomDistance
    # still returns actual surface distance; no native stage or asset is edited.
    model.m.geom_margin[model.object_geoms]=.06
    def query(delta,jac=False):
        rows=[];values=[];worst=0.;smallest=1.;pairs=0
        for i in range(anchor+1,n):
            pose=O[i].copy();pose[:3]+=delta[i];model.pose(Q[i],pose,names)
            found=set()
            for hit in model.d.contact:
                ga,gb=int(hit.geom1),int(hit.geom2)
                if {model.kinds[ga],model.kinds[gb]}!={'object','room'}:continue
                if model.kinds[ga]=='room':ga,gb=gb,ga
                if (ga,gb) in found:continue
                found.add((ga,gb));points=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,ga,gb,1.,points)
                smallest=min(smallest,float(gap));worst=max(worst,float(margin[i]-gap));pairs+=1
                if not jac:continue
                if abs(gap)>1e-9:gradient=-model.R@((points[3:]-points[:3])/gap)
                else:
                    normal=np.array(hit.frame[:3]);gradient=model.R@normal*(1. if int(hit.geom2)==ga else -1.)
                row=sp.csc_matrix((gradient,(np.zeros(3,dtype=int),3*i+np.arange(3))),shape=(1,size))
                rows.append(row);values.append(float(margin[i]-gap+gradient@delta[i]))
        A=sp.vstack(rows,format='csc') if rows else sp.csc_matrix((0,size))
        return A,np.array(values),dict(maximum_clearance_violation_m=max(0.,worst),minimum_queried_gap_m=smallest,nearby_object_room_pairs=pairs)
    delta=np.zeros((n,3));history=[];before=query(delta)[2]
    for iteration in range(12):
        A,b,prior=query(delta,True)
        solver=osqp.OSQP();solver.setup(P=H,q=np.zeros(size),A=sp.vstack([linear,A],format='csc'),l=np.r_[lo,b],u=np.r_[hi,np.full(len(b),np.inf)],verbose=False,eps_abs=1e-8,eps_rel=1e-8,max_iter=30000,polishing=True)
        fit=solver.solve();assert fit.x is not None and fit.info.status_val in (1,2),('Object clearance QP failed',fit.info.status)
        proposed=fit.x.reshape(n,3);proposed[fixed]=0.;after=query(proposed)[2]
        history.append(dict(iteration=iteration,status=fit.info.status,before=prior,after=after));delta=proposed
        print('OBJECT_CLEARANCE',iteration,after,flush=True)
        if after['maximum_clearance_violation_m']<2e-5:break
    model.m.geom_margin[:]=original_margin
    result=O.copy();result[:,:3]+=delta;np.testing.assert_array_equal(result[fixed],O[fixed]);np.testing.assert_array_equal(result[:,3:],O[:,3:])
    a.output.mkdir(parents=True,exist_ok=False);file=a.output/'object_path.npz';np.savez(file,time=clock,object_pose_wxyz=result,original_object_pose_wxyz=O,position_correction_world_m=delta)
    report=dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,clip=a.clip,source_reference_sha256=c['reference_sha256'],source_native_sha256=case['data_sha256'],source_audit_sha256=digest(a.audit),object_path_sha256=digest(file),anchor_frame=anchor,maximum_position_change_m=float(np.linalg.norm(delta,axis=1).max()),maximum_correction_speed_m_s=float(abs(np.diff(delta,axis=0)*30).max()),clearance_margin_m=base_margin,position_bound_per_axis_m=.03,source_orientation_prefix_endpoint_and_scene_unchanged=True,before=before,after=after,history=history,requires_retargeted_grasp_and_fresh_native_replay=True)
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print('OBJECT_PATH_PROPOSAL',a.clip,report['maximum_position_change_m'],flush=True)


if __name__=='__main__':main()
