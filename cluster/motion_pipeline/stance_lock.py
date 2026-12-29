"""Candidate-only stance locking with frozen root, upper body and object tracks.

Designed for the six stationary manipulation clips, not general walking. Does
not promote its output or claim dynamics feasibility. All original inputs remain
unchanged. The task author must review visible steps before using fixed anchors.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.optimize import least_squares

from .reference_diagnostics import RegisteredModel, digest, summarize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from locality_ik import increment, temporal_cost


def solve(model,clock,parent,objects,names,anchors_override=None,root_height_bounds=None,clearance_pairs=None):
    m,d=model.m,model.d
    legs=[i for i,n in enumerate(names) if any(k in n for k in ('hip_','knee_','ankle_'))]
    assert len(legs)==12
    joints=np.array([m.joint(names[i]).id for i in legs])
    dofs=m.jnt_dofadr[joints];cols=7+np.array(legs)
    low,high=m.jnt_range[joints].T
    free_height=root_height_bounds is not None
    if free_height:
        cols=np.r_[0,1,2,cols]
        low=np.c_[parent[:,:2]-.02,root_height_bounds[0],np.tile(low,(len(clock),1))]
        high=np.c_[parent[:,:2]+.02,root_height_bounds[1],np.tile(high,(len(clock),1))]
    else:
        low=np.tile(low,(len(clock),1));high=np.tile(high,(len(clock),1))
    count=len(cols)
    model.pose(parent[0],objects[0],names)
    anchors=anchors_override or {s:(d.xpos[b].copy(),d.xmat[b].reshape(3,3).copy()) for s,b in model.ankles.items()}
    n=len(clock);metric,jerk=temporal_cost(n)
    smooth=metric+jerk
    x=parent.copy();history=[]
    # First solve bounded nonlinear IK, avoiding the knee-branch oscillations
    # that a fixed-step Gauss-Newton initialization can produce near extension.
    for i in range(n):
        def residual(v):
            row=parent[i].copy();row[cols]=v;model.pose(row,objects[i],names,collisions=False)
            error=[]
            for s,b in model.ankles.items():
                p,B=anchors[s]
                error.extend([p-d.xpos[b],.10*Rotation.from_matrix(B@d.xmat[b].reshape(3,3).T).as_rotvec()])
            reg=np.r_[.01,.01,.003,np.full(12,1e-4)] if free_height else np.full(12,1e-5)
            gaps=[]
            for a,b in clearance_pairs or []:
                distance=mj.mj_geomDistance(m,d,a,b,.03,None)
                gaps.append(8*min(0.,distance-.00015))
            return np.r_[np.concatenate(error),reg*(v-parent[i,cols]),gaps]
        fit=least_squares(residual,np.clip(parent[i,cols],low[i]+1e-10,high[i]-1e-10),bounds=(low[i],high[i]),
                          max_nfev=60,ftol=1e-11,xtol=1e-11,gtol=1e-11)
        x[i,cols]=fit.x
    for iteration in range(0 if clearance_pairs else 8):
        blocks=np.zeros((n,count,count));rhs=np.zeros((n,count));worst=0.
        for i in range(n):
            model.pose(x[i],objects[i],names,collisions=False)
            jac=[];err=[]
            for s,b in model.ankles.items():
                P,A=np.zeros((2,3,m.nv));mj.mj_jacBody(m,d,P,A,b)
                p,B=anchors[s]
                delta=p-d.xpos[b];worst=max(worst,float(np.linalg.norm(delta)))
                jp,ja=P[:,dofs],.10*A[:,dofs]
                if free_height:
                    jp=np.column_stack([model.R.T,jp]);ja=np.column_stack([np.zeros((3,3)),ja])
                jac.extend([jp,ja])
                err.extend([delta,.10*Rotation.from_matrix(B@d.xmat[b].reshape(3,3).T).as_rotvec()])
            J=np.vstack(jac);e=np.concatenate(err)
            blocks[i]=J.T@J+np.eye(count)*1e-7
            rhs[i]=J.T@e+1e-7*(parent[i,cols]-x[i,cols])
        weight=np.r_[2e-7,2e-7,2e-8,np.full(12,2e-10)] if free_height else np.full(12,2e-10)
        rhs-=smooth@x[:,cols]*weight
        step=increment(blocks,rhs,smooth,weight,np.maximum(low-x[:,cols],-.15),np.minimum(high-x[:,cols],.15))
        # The window update must also improve the nonlinear foot residual.
        before=0.
        for i in range(n):
            model.pose(x[i],objects[i],names,collisions=False)
            before+=sum(np.linalg.norm(anchors[s][0]-d.xpos[b])**2 for s,b in model.ankles.items())
        accepted=0.
        for factor in (1.,.5,.25,.125,.0625):
            after=0.
            for i in range(n):
                row=x[i].copy();row[cols]+=factor*step[i];model.pose(row,objects[i],names,collisions=False)
                after+=sum(np.linalg.norm(anchors[s][0]-d.xpos[b])**2 for s,b in model.ankles.items())
            if after<=before+1e-12:accepted=factor;break
        x[:,cols]+=accepted*step
        history.append(dict(iteration=iteration,max_ankle_position_error_m=worst,max_joint_increment_rad=float(abs(step).max())))
        if not accepted or (worst<2e-5 and abs(step).max()<2e-5):break
    unchanged=[i for i in range(parent.shape[1]) if i not in cols]
    np.testing.assert_array_equal(x[:,unchanged],parent[:,unchanged])
    return x,history,{s:dict(position_world=(model.R@p+model.t).tolist(),rotation_world=(model.R@B).tolist()) for s,(p,B) in anchors.items()}


def audit(model,clock,q,objects,names,dense):
    rows=[]
    for i,stamp in enumerate(clock):
        model.pose(q[i],objects[i],names)
        rows.append(dict(time_s=float(stamp),feet=model.feet_state(),penetrations=model.collisions()))
    summary=summarize(rows,clock,q)
    events=[]
    if dense:
        # Include original timestamps and seven intervening poses per 30-Hz interval.
        rootrot=Slerp(clock,Rotation.from_quat(q[:,[4,5,6,3]]))
        objrot=Slerp(clock,Rotation.from_quat(objects[:,[4,5,6,3]]))
        stamps=np.arange((len(clock)-1)*8+1)/240.
        assert stamps[-1]<=clock[-1]+1e-5
        xyz=np.stack([np.interp(stamps,clock,q[:,j]) for j in range(3)],axis=-1)
        joints=np.stack([np.interp(stamps,clock,q[:,j]) for j in range(7,q.shape[1])],axis=-1)
        objectxyz=np.stack([np.interp(stamps,clock,objects[:,j]) for j in range(3)],axis=-1)
        Q=np.c_[xyz,rootrot(stamps).as_quat()[:,[3,0,1,2]],joints]
        O=np.c_[objectxyz,objrot(stamps).as_quat()[:,[3,0,1,2]]]
        for i,stamp in enumerate(stamps):
            model.pose(Q[i],O[i],names)
            for c in model.collisions():events.append(dict(time_s=float(stamp),**c))
        summary['collision_240hz']=dict(samples=len(stamps),events=len(events),maximum_depth_m=max([0.]+[r['depth_m'] for r in events]),
            worst=sorted(events,key=lambda r:r['depth_m'],reverse=True)[:20],scope='All enabled MuJoCo contact pairs except room-room, 1 micrometer penetration threshold. No swept certificate.')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--references',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((a.references/'manifest.json').read_text());candidate=copy.deepcopy(manifest)
    refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
    report=dict(complete=False,started=time.time(),accepted=False,executable=False,clips=[],
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_manifest_sha256=digest(a.references/'manifest.json'),
        method='World-fixed initial ankle pose targets; twelve leg DOFs optimized with banded temporal regularization. Root, waist, arms, fingers and independent object untouched.',
        limitations=['Assumes stationary support: visible steps require a different support schedule.',
                     'Reference kinematics only; no torque, balance or closed-loop execution certificate.'])
    rendering=dict(complete=False,cases=[],success_assessed=False)
    def save():(a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    for k,clip in enumerate(manifest['clips']):
        model=RegisteredModel(a.references,clip);clock,parent,objects,names=model.load()
        result,history,anchors=solve(model,clock,parent,objects,names)
        metrics={}
        for label,q in [('parent',parent),('candidate',result)]:
            metrics[label]=audit(model,clock,q,objects,names,True)
            path=states/(clip['clip']+'_'+label+'.npz')
            np.savez(path,time=clock,qpos=q,object_pose_wxyz=objects,joint_names=np.array(names))
            rendering['cases'].append(dict(clip=clip['clip'],label=label,motion=k+1,data=path.name,data_sha256=digest(path),
                frames=len(clock),duration_s=float(clock[-1]),termination=['reference_end']))
        with np.load(a.references/clip['reference']) as z:data={n:z[n].copy() for n in z.files}
        data['body_joint_positions']=result[:,7:36]
        np.testing.assert_array_equal(data['finger_joint_positions'],result[:,36:])
        path=refs/clip['reference'];np.savez(path,**data)
        candidate['clips'][k].update(reference_sha256=digest(path),stance_lock_parent_sha256=clip['reference_sha256'])
        report['clips'].append(dict(clip=clip['clip'],history=history,anchors=anchors,metrics=metrics,
                                   max_leg_change_rad=float(abs(result[:,7:36]-parent[:,7:36]).max())))
        save();print('STANCE_CANDIDATE',clip['clip'],json.dumps(metrics['candidate']['feet']),flush=True)
    candidate.update(status='stance_lock_candidate_pending_visual_and_dynamic_review',training_started=False,
        parent_manifest_sha256=report['source_manifest_sha256'],stance_lock_method=report['method'])
    (refs/'manifest.json').write_text(json.dumps(candidate,indent=2,allow_nan=False))
    rendering['complete']=True;(states/'report.json').write_text(json.dumps(rendering,indent=2))
    report.update(complete=True,finished=time.time());save()


if __name__=='__main__':main()
