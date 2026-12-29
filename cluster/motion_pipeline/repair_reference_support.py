"""Native-model-calibrated support repair, separate from training inputs."""
import argparse,copy,json,subprocess,time
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares,minimize
from scipy.spatial.transform import Rotation,Slerp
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


def pelvis_height_bounds(model,q,objects,names):
    """Protect source torso/head clearances while allowing foot-support adaptation."""
    lower=q[:,2]-.06;upper=q[:,2]+.01
    rigid=[g for g,k in enumerate(model.kinds) if k=='robot' and model.enabled(g)
           and model.m.body(model.m.geom_bodyid[g]).name in ['pelvis','torso_link']]
    scene=np.array([g for g,k in enumerate(model.kinds) if k in ['room','object'] and model.enabled(g)])
    for i,row in enumerate(q):
        model.pose(row,objects[i],names,collisions=False)
        for g in rigid:
            bounds=np.linalg.norm(model.d.geom_xpos[scene]-model.d.geom_xpos[g],axis=1)-model.m.geom_rbound[scene]-model.m.geom_rbound[g]
            for other in scene[bounds<.06]:
                points=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,int(g),int(other),.06,points)
                if gap<=1e-7 or gap>=.06:continue
                normal=model.R@((points[3:]-points[:3])/gap)
                margin=min(.0002,gap*.5)
                if normal[2]<-.2:lower[i]=max(lower[i],row[2]+(margin-gap)/(-normal[2]))
                elif normal[2]>.2:upper[i]=min(upper[i],row[2]+(gap-margin)/normal[2])
    assert (upper-lower>1e-8).all()
    return lower,upper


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
    grip_targets=wrists(model,q,objects,names);baseline=x.copy()
    first,last=model.clip['contact_interval']
    for iteration in range(18):
        hits=solver.scan(x,8);history.append(solver.stats(hits))
        if not hits:break
        if not any(solver.arm(a) or solver.arm(b) for _,_,a,b in hits):break
        changed=solver.separate(x,8,100+iteration);x[:,frozen]=fixed
        # Project clearance updates back onto the grasp wrist-pose manifold.
        # Keep intended pad articulation; avoid trading a grasp for clearance.
        for side in solver.active:
            arm=solver.arm_ids(side);cols=model.m.jnt_qposadr[arm];dofs=model.m.jnt_dofadr[arm]
            hand=[j for j in range(1,model.m.njnt) if model.m.joint(j).name.startswith(side+'_hand_')]
            fc=model.m.jnt_qposadr[hand];b=model.m.body(side+'_wrist_yaw_link').id
            low,high=model.m.jnt_range[arm].T
            for i in range(first,last+1):
                x[i,fc]=baseline[i,fc];target,B=grip_targets[side][i]
                for _ in range(10):
                    solver.pose(x,i,0);mj.mj_comPos(model.m,model.d)
                    error=np.r_[target-model.d.xpos[b],.1*Rotation.from_matrix(B@model.d.xmat[b].reshape(3,3).T).as_rotvec()]
                    if np.linalg.norm(error)<1e-6:break
                    P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,b)
                    J=np.vstack([P[:,dofs],.1*A[:,dofs]])
                    delta=J.T@np.linalg.solve(J@J.T+np.eye(6)*1e-8,error)
                    delta*=min(1.,.15/max(abs(delta).max(),1e-12))
                    x[i,cols]=np.clip(x[i,cols]+delta,low,high)
        if not changed:break
    result=q.copy()
    for j,k in enumerate(order):result[:,7+k]=x[:,7+j]
    return result,history


def upper_body_clearance(model,q,objects,names):
    """Unlock waist only after arm-only repair, preserving both wrist poses."""
    targets=wrists(model,q,objects,names);x=q.copy();m,d=model.m,model.d
    cols=np.array([7+i for i,n in enumerate(names) if any(w in n for w in ['waist','shoulder','elbow','wrist'])])
    ids=np.array([m.joint(names[c-7]).id for c in cols]);dofs=m.jnt_dofadr[ids];k=len(cols)
    low,high=m.jnt_range[ids].T;lo=np.tile(low,(len(q),1));hi=np.tile(high,(len(q),1))
    waist=np.array(['waist' in names[c-7] for c in cols]);lo[:,waist]=np.maximum(lo[:,waist],q[:,cols[waist]]-.18);hi[:,waist]=np.minimum(hi[:,waist],q[:,cols[waist]]+.18)
    D,J=temporal_cost(len(q));smooth=D+J;weight=np.where(waist,2e-8,2e-9);history=[]
    from locality_ik import increment
    for iteration in range(30):
        blocks=np.zeros((len(q),k,k));rhs=np.zeros((len(q),k));peak=0.;wrist_error=0.
        for i in range(len(q)):
            model.pose(x[i],objects[i],names);rows=[];errors=[]
            for side in targets:
                b=m.body(side+'_wrist_yaw_link').id;pos,B=targets[side][i]
                P,A=np.zeros((2,3,m.nv));mj.mj_jacBody(m,d,P,A,b)
                rows.extend([P[:,dofs],.1*A[:,dofs]])
                delta=pos-d.xpos[b];wrist_error=max(wrist_error,float(np.linalg.norm(delta)))
                errors.extend([delta,.1*Rotation.from_matrix(B@d.xmat[b].reshape(3,3).T).as_rotvec()])
            for c in d.contact:
                if c.dist>=-1e-6:continue
                a,b=int(c.geom1),int(c.geom2)
                bodies=[m.body(m.geom_bodyid[g]).name for g in [a,b]]
                if not any(any(w in n for w in ['torso','head','shoulder','elbow','wrist','hand']) for n in bodies):continue
                Pa,Pb=np.zeros((2,3,m.nv));mj.mj_jac(m,d,Pa,None,c.pos,int(m.geom_bodyid[a]));mj.mj_jac(m,d,Pb,None,c.pos,int(m.geom_bodyid[b]))
                grad=c.frame[:3]@(Pb[:,dofs]-Pa[:,dofs])
                if np.linalg.norm(grad)<1e-8:continue
                rows.append(8*grad[None,:]);errors.append(np.array([8*(-c.dist+.00015)]));peak=max(peak,float(-c.dist))
            A=np.vstack(rows);e=np.concatenate(errors);reg=np.where(waist,1e-4,1e-6)
            blocks[i]=A.T@A+np.diag(reg);rhs[i]=A.T@e+reg*(q[i,cols]-x[i,cols])
        history.append(dict(iteration=iteration,maximum_penetration_m=peak,maximum_wrist_error_m=wrist_error))
        if peak<1e-6 and wrist_error<.0002:break
        rhs-=smooth@x[:,cols]*weight
        step=increment(blocks,rhs,smooth,weight,np.maximum(lo-x[:,cols],-.05),np.minimum(hi-x[:,cols],.05))
        x[:,cols]+=.7*step
    return x,history


def rigid_placement(model,q,objects,names,clock):
    """Minimum coherent XY correction after arm-only clearance failed.

    Uses actual remaining separating planes. Unsupported vertical escapes or
    mutually incompatible constraints remain explicit failures, not guesses.
    """
    planes={};samples=(len(clock)-1)*8+1
    qr=Slerp(clock,Rotation.from_quat(q[:,[4,5,6,3]]));objr=Slerp(clock,Rotation.from_quat(objects[:,[4,5,6,3]]))
    stamps=np.arange(samples)/240.
    for step,t in enumerate(stamps):
        i=min(int(t*30),len(clock)-2);u=(t-clock[i])/(clock[i+1]-clock[i])
        row=(1-u)*q[i]+u*q[i+1];row[3:7]=qr(t).as_quat()[[3,0,1,2]]
        obj=(1-u)*objects[i]+u*objects[i+1];obj[3:]=objr(t).as_quat()[[3,0,1,2]]
        model.pose(row,obj,names)
        for c in model.d.contact:
            if c.dist>=-1e-6:continue
            a,b=int(c.geom1),int(c.geom2);ka,kb=model.kinds[a],model.kinds[b]
            if ka==kb=='robot':
                na,nb=[model.m.body(model.m.geom_bodyid[g]).name for g in (a,b)]
                protected=lambda n:any(n.startswith(s+'_') and ('hand' in n or 'wrist' in n) for s in model.clip['active_hands'])
                start,end=model.clip['contact_interval']
                if not start/30<=t<=end/30 or protected(na)==protected(nb):continue
                robot=b if protected(na) else a
            else:
                if not ('robot' in (ka,kb) and ('room' in (ka,kb) or 'object' in (ka,kb))):continue
                robot=a if ka=='robot' else b
            body=model.m.body(model.m.geom_bodyid[robot]).name
            if any(w in body for w in ('shoulder','elbow','wrist','hand')):continue
            # A nearest vertical normal cannot offer a horizontal escape from
            # a tabletop, and opposite crate rails can yield contradictory
            # local normals. Select a consistent conservative XY separation
            # branch from the actual convex projections, preferring retreat.
            from scipy.spatial import ConvexHull
            def points(g):
                try:return model.vertices(g)[:,:2]
                except ValueError:
                    from itertools import product
                    local=np.array(list(product((-1.,1.),repeat=3)))*model.m.geom_aabb[g,3:]+model.m.geom_aabb[g,:3]
                    return ((local@model.d.geom_xmat[g].reshape(3,3).T+model.d.geom_xpos[g])@model.R.T+model.t)[:,:2]
            fixed_geom=b if robot==a else a
            moving=points(robot)
            fixed=np.concatenate([points(g) for g in model.object_geoms]) if model.kinds[fixed_geom]=='object' else points(fixed_geom)
            hulls=[ConvexHull(v) for v in [moving,fixed]]
            axes=np.r_[hulls[0].equations[:,:2],hulls[1].equations[:,:2]]
            center=(model.R@model.d.xpos[model.root]+model.t)[:2]
            retreat=center-fixed.mean(0);retreat/=max(np.linalg.norm(retreat),1e-12)
            options=[]
            for axis in axes:
                ma,mb=moving@axis,fixed@axis
                for direction,depth in [(axis,float(mb.max()-ma.min()+.001)),(-axis,float(ma.max()-mb.min()+.001))]:
                    if depth>0 and direction@retreat>.2:options.append((depth/(.5+.5*float(direction@retreat)),depth,direction))
            if not options:continue
            _,depth,direction=min(options,key=lambda v:v[0])
            key=int(round(np.arctan2(direction[1],direction[0])*24/np.pi))
            if key not in planes or depth>planes[key][1]:planes[key]=(direction,depth,body)
    if not planes:return np.zeros(2),dict(status='no_eligible_horizontal_rigid_planes')
    A=np.array([v[0] for v in planes.values()]);b=np.array([v[1] for v in planes.values()])
    fit=minimize(lambda x:(.5*x@x,x),np.zeros(2),jac=True,method='SLSQP',bounds=[(-.12,.12)]*2,
        constraints=[dict(type='ineq',fun=lambda x:A@x-b,jac=lambda x:A)],options=dict(maxiter=100,ftol=1e-13))
    info=dict(status=str(fit.message),success=bool(fit.success),planes=[dict(direction=v[0].tolist(),minimum_translation_m=v[1],body=v[2]) for v in planes.values()])
    if not fit.success or (A@fit.x-b).min() < -1e-6:return np.zeros(2),info
    info['translation_world_xy_m']=fit.x.tolist();return fit.x,info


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
        method='Fixed world foot-support targets; bounded temporally regularized pelvis height and leg IK. Native joint origins, source wrist restoration and grasp-preserving clearance windows. Conditional coherent XY placement after failed arm trials. Scene and independent object unchanged.')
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
        # A uniform downward shift can push the head under a tabletop during
        # a floor reach. Adapt pelvis height locally, with temporal regularity
        # and explicit original torso/head clearance bounds instead.
        bounds=pelvis_height_bounds(model,parent,objects,names)
        print('REPAIR_STAGE',clip['clip'],'bounded leg IK',flush=True)
        result,history,_=solve(model,clock,parent,objects,names,anchors,bounds)
        # When planted stance exposes a joint-housing overlap, use the remaining
        # pelvis-height freedom before changing the manipulation trajectory.
        leg_pairs=set()
        for i,row in enumerate(result):
            model.pose(row,objects[i],names)
            for contact in model.d.contact:
                if contact.dist>=-1e-6:continue
                ga,gb=int(contact.geom1),int(contact.geom2)
                bodies=[model.m.body(model.m.geom_bodyid[g]).name for g in [ga,gb]]
                kinds={model.kinds[ga],model.kinds[gb]}
                if ('robot' in kinds and ('room' not in kinds) and not any(any(w in n for w in ['shoulder','elbow','wrist','hand']) for n in bodies)):leg_pairs.add((ga,gb))
        if leg_pairs:
            result,_,_=solve(model,clock,result,objects,names,anchors,bounds,sorted(leg_pairs))
        print('REPAIR_STAGE',clip['clip'],'restore wrists',flush=True)
        result=restore_wrists(model,result,objects,names,targets)
        print('REPAIR_STAGE',clip['clip'],'dense arm clearance',flush=True)
        result,clearance=clear_arms(model,result,objects,names)
        result,upper_history=upper_body_clearance(model,result,objects,names)
        placement=[]
        for trial in range(3):
            delta,receipt=rigid_placement(model,result,objects,names,clock)
            placement.append(receipt)
            if np.linalg.norm(delta)<1e-8:break
            result[:,:2]+=delta
            # Relock the supported feet after the common placement, including
            # floor seams under their new full footprints.
            model.pose(result[0],objects[0],names);newanchors={}
            for s,b in model.ankles.items():
                v=np.concatenate([model.vertices(g) for g in model.feet[s]])
                height,geom=support_height(model,v[:,:2],float(v[:,2].min())+.01)
                pos=model.R@model.d.xpos[b]+model.t;pos[2]+=height+.0005-float(v[:,2].min())
                newanchors[s]=(model.R.T@(pos-model.t),model.d.xmat[b].reshape(3,3).copy())
            bounds=pelvis_height_bounds(model,result,objects,names)
            result,_,_=solve(model,clock,result,objects,names,newanchors,bounds)
            result=restore_wrists(model,result,objects,names,targets)
            result,extra=clear_arms(model,result,objects,names);clearance.extend(extra)
            result,extra=upper_body_clearance(model,result,objects,names);upper_history.extend(extra)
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
            repair_parent_sha256=clip['reference_sha256'],root_initial_displacement_world_m=(result[0,:3]-parent[0,:3]).tolist(),
            root_adjustment_provenance='Coherent optional XY placement and bounded support/clearance-constrained pelvis Z. Full parent/candidate root arrays preserved in states.')
        after=wrists(model,result,objects,names)
        deviations={s:float(max(np.linalg.norm(p-q) for (p,_),(q,_) in zip(targets[s],after[s]))) for s in targets}
        first,last=clip['contact_interval']
        grasp_deviations={s:float(max(np.linalg.norm(targets[s][i][0]-after[s][i][0]) for i in range(first,last+1))) for s in clip['active_hands']}
        report['clips'].append(dict(clip=clip['clip'],root_translation_world_m=(result[0,:3]-parent[0,:3]).tolist(),rigid_placement_trials=placement,
             root_vertical_delta_range_m=[float((result[:,2]-parent[:,2]).min()),float((result[:,2]-parent[:,2]).max())],
             maximum_local_root_xy_correction_m=float(np.linalg.norm(result[:,:2]-parent[:,:2],axis=1).max()),
             original_initial_sole_height_m={s:v['min_z_m'] for s,v in feet.items()},
             supports=supports,maximum_grasp_interval_wrist_deviation_m=grasp_deviations,
             kinematic_calibration_changes=model.calibration_changes,leg_ik_history=history,arm_clearance_history=clearance,
             upper_body_clearance_history=upper_history,
             maximum_world_wrist_deviation_m=deviations,metrics=metrics))
        save();print('SUPPORT_REPAIR',clip['clip'],json.dumps(report['clips'][-1]),flush=True)
    candidate.update(status='support_repair_candidate_pending_review',training_started=False,
                     parent_manifest_sha256=report['parent_manifest_sha256'])
    if a.clip:candidate['clips']=[c for c in candidate['clips'] if c['clip']==a.clip]
    (refs/'manifest.json').write_text(json.dumps(candidate,indent=2,allow_nan=False))
    rendering['complete']=True;(states/'report.json').write_text(json.dumps(rendering,indent=2))
    report.update(complete=True,finished=time.time());save()


if __name__=='__main__':main()
