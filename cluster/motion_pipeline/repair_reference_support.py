"""Native-model-calibrated support repair, separate from training inputs."""
import argparse,copy,json,subprocess,time
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import solve,audit
from .stance_lock import temporal_cost
from locality_ik import LocalityIK


def support_height(model,footprint,sole_height):
    """Use every support under the complete sole footprint, including seams."""
    from scipy.spatial import ConvexHull
    import cv2
    cv2.setNumThreads(1)
    fh=ConvexHull(footprint)
    foot=np.asarray(footprint[fh.vertices],np.float32)
    options=[]
    for g,kind in enumerate(model.kinds):
        if kind!='room' or not model.enabled(g):continue
        try:points=model.vertices(g)
        except ValueError:continue
        top=float(points[:,2].max())
        if top>sole_height+.001:continue
        face=points[points[:,2]>top-1e-7,:2]
        if len(face)<3 or np.linalg.matrix_rank(face-face[0])<2:continue
        hull=ConvexHull(face)
        area,_=cv2.intersectConvexConvex(foot,np.asarray(face[hull.vertices],np.float32))
        if area>1e-8:options.append((top,model.m.geom(g).name))
    if not options:raise ValueError('No modeled horizontal support under foot')
    return max(options)


def wrists(model,q,objects,names):
    result={s:[] for s in ['left','right']}
    for i,row in enumerate(q):
        model.pose(row,objects[i],names)
        for s in result:
            b=model.m.body(s+'_wrist_yaw_link').id
            result[s].append((model.d.xpos[b].copy(),model.d.xmat[b].reshape(3,3).copy()))
    return result


def restore_wrists(model,q,objects,names,targets):
    x=q.copy()
    for s in targets:
        cols=np.array([7+i for i,n in enumerate(names) if n.startswith(s+'_') and any(k in n for k in ['shoulder','elbow','wrist'])])
        ids=[model.m.joint(names[c-7]).id for c in cols];low,high=model.m.jnt_range[ids].T
        b=model.m.body(s+'_wrist_yaw_link').id
        for i in range(len(x)):
            prior=x[i,cols].copy();p,B=targets[s][i]
            def fun(v):
                row=x[i].copy();row[cols]=v;model.pose(row,objects[i],names,collisions=False)
                return np.r_[p-model.d.xpos[b],.1*Rotation.from_matrix(B@model.d.xmat[b].reshape(3,3).T).as_rotvec(),1e-5*(v-prior)]
            fit=least_squares(fun,np.clip(prior,low+1e-10,high-1e-10),bounds=(low,high),max_nfev=45,gtol=1e-10,ftol=1e-10,xtol=1e-10)
            x[i,cols]=fit.x
    return x


def clear_arms(model,q,objects,names):
    # Adapt the existing hierarchical window solver to the canonical joint map.
    native=[model.m.joint(j).name for j in range(1,model.m.njnt)]
    order=[names.index(n) for n in native];x=np.c_[q[:,:7],q[:,7:][:,order]]
    track=objects.copy();track[:,:3]=(objects[:,:3]-model.t)@model.R
    track[:,3:]=(Rotation.from_matrix(model.R.T)*Rotation.from_quat(objects[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
    def setter(row,i):model.pose(row,objects[i],native,collisions=False)
    solver=LocalityIK(model.m,model.d,setter,model.kinds,model.R,track,x.copy(),['floating']+native)
    D,J=temporal_cost(len(q));solver.kernel=np.linalg.inv(D+J)
    solver.active=model.clip['active_hands'];solver.geometry()
    frozen=[j for j in range(x.shape[1]) if j<7 or any(k in native[j-7] for k in ['hip','knee','ankle','waist'])]
    fixed=x[:,frozen].copy();history=[]
    for iteration in range(18):
        hits=solver.scan(x,8);history.append(solver.stats(hits))
        if not hits:break
        if not any(solver.arm(a) or solver.arm(b) for _,_,a,b in hits):break
        changed=solver.separate(x,8,100+iteration);x[:,frozen]=fixed
        if not changed:break
    result=q.copy()
    for j,k in enumerate(order):result[:,7+k]=x[:,7+j]
    return result,history


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True)
    p.add_argument('--native-audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--clip',choices=[f'clip{i:02}' for i in range(1,7)],help='Independent clip shard for bounded parallel fitting')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((a.references/'manifest.json').read_text());candidate=copy.deepcopy(manifest)
    refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
    calibration=dict(path=str(a.native_audit.resolve()),sha256=digest(a.native_audit))
    report=dict(complete=False,accepted=False,executable=False,started=time.time(),clips=[],calibration=calibration,
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        parent_manifest_sha256=digest(a.references/'manifest.json'),
        method='Flatten/plant both feet at initial world XY; coherent constant vertical root adaptation. Bounded leg IK, wrist restoration, then existing dense arm clearance windows. No scene or object edits.')
    rendering=dict(complete=False,cases=[],success_assessed=False)
    def save():(a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    for k,clip in enumerate(manifest['clips']):
        if a.clip and clip['clip']!=a.clip:continue
        print('REPAIR_STAGE',clip['clip'],'load',flush=True)
        original=RegisteredModel(a.references,clip);clock,parent,objects,names=original.load()
        targets=wrists(original,parent,objects,names)
        amended=copy.deepcopy(clip);amended['kinematic_calibration']=calibration;model=RegisteredModel(a.references,amended)
        model.pose(parent[0],objects[0],names);feet=model.feet_state();anchors={};supports={}
        for s,b in model.ankles.items():
            B=model.R@model.d.xmat[b].reshape(3,3);forward=B[:,0].copy();forward[2]=0;forward/=np.linalg.norm(forward)
            W=np.column_stack([forward,np.cross([0,0,1.],forward),[0,0,1.]])
            pos=model.R@model.d.xpos[b]+model.t
            vertices=np.concatenate([model.vertices(g) for g in model.feet[s]])
            flat=(vertices-pos)@B@W.T+pos
            height,geom=support_height(model,flat[:,:2],feet[s]['min_z_m'])
            supports[s]=dict(height_m=height,geom=geom)
            pos[2]+=height+.0005-float(flat[:,2].min())
            anchors[s]=(model.R.T@(pos-model.t),model.R.T@W)
        dz=-max(feet[s]['min_z_m']-supports[s]['height_m'] for s in feet)-.010
        grounded=parent.copy();grounded[:,2]+=dz
        print('REPAIR_STAGE',clip['clip'],'bounded leg IK',flush=True)
        result,history,_=solve(model,clock,grounded,objects,names,anchors)
        print('REPAIR_STAGE',clip['clip'],'restore wrists',flush=True)
        result=restore_wrists(model,result,objects,names,targets)
        print('REPAIR_STAGE',clip['clip'],'dense arm clearance',flush=True)
        result,clearance=clear_arms(model,result,objects,names)
        print('REPAIR_STAGE',clip['clip'],'independent audit',flush=True)
        metrics={}
        for label,q,which in [('parent',parent,original),('candidate',result,model)]:
            metrics[label]=audit(which,clock,q,objects,names,True)
            path=states/(clip['clip']+'_'+label+'.npz');np.savez(path,time=clock,qpos=q,object_pose_wxyz=objects,joint_names=np.array(names))
            entry=dict(clip=clip['clip'],label=label,motion=k+1,data=path.name,data_sha256=digest(path),frames=len(clock),duration_s=float(clock[-1]),termination=['reference_end'])
            if label=='candidate':entry['kinematic_calibration']=calibration
            rendering['cases'].append(entry)
        with np.load(a.references/clip['reference']) as z:data={n:z[n].copy() for n in z.files}
        data.update(root_pose_wxyz=result[:,:7],body_joint_positions=result[:,7:36],finger_joint_positions=result[:,36:])
        path=refs/clip['reference'];np.savez(path,**data)
        candidate['clips'][k].update(reference_sha256=digest(path),kinematic_calibration=calibration,
            repair_parent_sha256=clip['reference_sha256'],coherent_root_translation_world_m=[0.,0.,float(dz)])
        after=wrists(model,result,objects,names)
        deviations={s:float(max(np.linalg.norm(p-q) for (p,_),(q,_) in zip(targets[s],after[s]))) for s in targets}
        first,last=clip['contact_interval']
        grasp_deviations={s:float(max(np.linalg.norm(targets[s][i][0]-after[s][i][0]) for i in range(first,last+1))) for s in clip['active_hands']}
        report['clips'].append(dict(clip=clip['clip'],root_translation_world_m=[0.,0.,float(dz)],
             original_initial_sole_height_m={s:v['min_z_m'] for s,v in feet.items()},
             supports=supports,maximum_grasp_interval_wrist_deviation_m=grasp_deviations,
             kinematic_calibration_changes=model.calibration_changes,leg_ik_history=history,arm_clearance_history=clearance,
             maximum_world_wrist_deviation_m=deviations,metrics=metrics))
        save();print('SUPPORT_REPAIR',clip['clip'],json.dumps(report['clips'][-1]),flush=True)
    candidate.update(status='support_repair_candidate_pending_review',training_started=False,
                     parent_manifest_sha256=report['parent_manifest_sha256'])
    if a.clip:candidate['clips']=[c for c in candidate['clips'] if c['clip']==a.clip]
    (refs/'manifest.json').write_text(json.dumps(candidate,indent=2,allow_nan=False))
    rendering['complete']=True;(states/'report.json').write_text(json.dumps(rendering,indent=2))
    report.update(complete=True,finished=time.time());save()


if __name__=='__main__':main()
