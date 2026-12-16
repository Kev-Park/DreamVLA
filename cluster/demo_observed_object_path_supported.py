"""Fit an internal object-translation guide from source boxes and fixed geometry.

Source-box anchored support-height priors and quarter-frame collision penalties. No phase labels, geometry edits, or standalone candidate is
written. A caller must couple the guide to robot motion and audit that candidate.
"""
import itertools
import json
import time
import mujoco
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin,belongs


def fit(model,qposes,objects,registration,tracking,room,seed_positions=None):
    started=time.time();d=mujoco.MjData(model);oid=model.body('demo_object').id;mc=model.body_mocapid[oid]
    original=np.asarray(objects['position']);n=len(original);K=np.asarray(registration['camera']['intrinsics'])
    Rc=np.asarray(registration['camera']['camera_to_world_rotation']).T@np.asarray(registration['rigid_transform']['rotation'])
    tc=np.asarray(registration['camera']['camera_to_world_rotation']).T@(np.asarray(registration['rigid_transform']['translation'])-np.asarray(registration['camera']['position']))
    boxes=np.asarray(tracking['boxes_xywh']);confidence=np.clip(tracking['confidence'],0,1);assert boxes.shape==(n,4)
    corners=np.array(list(itertools.product([-1,1],repeat=3)));vertices=[]
    object_geoms=set(np.flatnonzero(model.geom_bodyid==oid).tolist())
    for g in object_geoms:
        if model.geom_group[g]>2 or model.geom_rgba[g,3]<=0:continue
        if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:v=corners*model.geom_size[g]
        elif model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
            mid=model.geom_dataid[g];start=model.mesh_vertadr[mid];v=model.mesh_vert[start:start+model.mesh_vertnum[mid]]
        else:raise ValueError('Object path guide currently requires boxes/meshes')
        rg=Rotation.from_quat(model.geom_quat[g][[1,2,3,0]]).as_matrix();vertices.append(v@rg.T+model.geom_pos[g])
    local=np.concatenate(vertices);rot=Rotation.from_quat(objects['quaternion_wxyz'][:,[1,2,3,0]]).as_matrix()
    world_R=np.asarray(registration['rigid_transform']['rotation']);world_t=np.asarray(registration['rigid_transform']['translation']);up=world_R[2]
    d.qpos[:]=qposes[0];kin(model,d);endpoints={};support_priors=[]
    for f,node in [(0,'floor'),(n-1,'tabletop')]:
        record=next(row for row in room['coverage'] if row['node']==node and row['status']=='convex_proxy')
        g=model.geom(record['geom_name']).id;mid=model.geom_dataid[g];start=model.mesh_vertadr[mid]
        v=model.mesh_vert[start:start+model.mesh_vertnum[mid]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        top=float((v@world_R.T+world_t)[:,2].max());bottom=float((local@rot[f].T@world_R.T)[:,2].min())
        endpoints[f]=top+.0001-bottom-world_t[2]
        # Same support inference at every frame: image proximity to the
        # observed resting configuration, without timestamp phase labels.
        centers=boxes[:,:2]+boxes[:,2:]/2
        weight=np.exp(-.5*np.sum((centers-centers[f])**2,axis=1)/8.**2)*confidence
        bottom_each=np.min(np.einsum('ij,njk,vk->nvi',world_R,rot,local)[:,:,2],axis=1)
        support_priors.append((weight,top+.0001-bottom_each-world_t[2]))
    offsets=np.einsum('ij,njk,vk->nvi',Rc,rot,local)
    knots=np.r_[np.zeros(4),np.arange(8.,n-1,8.),np.full(4,n-1.)];basis=BSpline.design_matrix(np.arange(n),knots,3).toarray()
    initial_positions=original if seed_positions is None else np.asarray(seed_positions)
    assert initial_positions.shape==original.shape and np.isfinite(initial_positions).all()
    control=np.linalg.lstsq(basis,initial_positions,rcond=None)[0];count=len(control);calls=0
    masks=model.geom_contype.copy(),model.geom_conaffinity.copy();margins=model.geom_margin.copy()
    for g in range(model.ngeom):
        if belongs(model,int(model.geom_bodyid[g]),model.body('pelvis').id):model.geom_contype[g]=model.geom_conaffinity[g]=0
    model.geom_margin[:]=np.maximum(model.geom_margin,.003)
    def objective(flat):
        nonlocal calls
        x=basis@flat.reshape(count,3);grad=np.zeros_like(x);cost=0.;worst=0.
        for f in range(n):
            camera=offsets[f]+Rc@x[f]+tc
            if np.any(camera[:,2]<=.1):raise ValueError('Object projection behind camera')
            homogeneous=camera@K.T;pixels=homogeneous[:,:2]/homogeneous[:,2:]
            indices=[np.argmin(pixels[:,0]),np.argmin(pixels[:,1]),np.argmax(pixels[:,0]),np.argmax(pixels[:,1])]
            bounds=np.array([pixels[k,axis] for k,axis in zip(indices,[0,1,0,1])]);jac=[]
            for k,axis in zip(indices,[0,1,0,1]):
                hp=homogeneous[k];jac.append(((K[axis]*hp[2]-hp[axis]*K[2])/hp[2]**2)@Rc)
            jac=np.array(jac);obs=boxes[f];target=np.r_[obs[:2],obs[:2]+obs[2:]]
            error=bounds-target;weight=max(.05,float(confidence[f]));delta=30.
            cost+=weight*float(np.sum(np.where(abs(error)<=delta,error**2,2*delta*abs(error)-delta**2)))
            grad[f]+=2*weight*np.clip(error,-delta,delta)@jac
            d.qpos[:]=qposes[f];d.mocap_pos[mc]=x[f];d.mocap_quat[mc]=objects['quaternion_wxyz'][f];kin(model,d)
            pairs={}
            for c in stable_contacts(model,d):
                first,second=int(c.geom1),int(c.geom2)
                if (first in object_geoms)==(second in object_geoms):continue
                other=second if first in object_geoms else first
                if belongs(model,int(model.geom_bodyid[other]),model.body('pelvis').id):continue
                key=tuple(sorted((first,second)))
                if key not in pairs or c.dist<pairs[key].dist:pairs[key]=c
            for c in pairs.values():
                gap=.001-float(c.dist)
                if gap<=0:continue
                sign=-1 if int(c.geom1) in object_geoms else 1
                cost+=1e8*gap**2;grad[f]-=2e8*gap*sign*np.asarray(c.frame[:3]);worst=max(worst,-float(c.dist))
        # Constrain the same interpolation used by the independent120Hz audit.
        for f in range(n-1):
            for fraction in (.25,.5,.75):
                d.qpos[:]=qposes[f]
                d.mocap_pos[mc]=(1-fraction)*x[f]+fraction*x[f+1]
                qa,qb=objects['quaternion_wxyz'][f],objects['quaternion_wxyz'][f+1]
                if qa@qb<0:qb=-qb
                quat=(1-fraction)*qa+fraction*qb;d.mocap_quat[mc]=quat/np.linalg.norm(quat);kin(model,d)
                pairs={}
                for c in stable_contacts(model,d):
                    first,second=int(c.geom1),int(c.geom2)
                    if (first in object_geoms)==(second in object_geoms):continue
                    other=second if first in object_geoms else first
                    if belongs(model,int(model.geom_bodyid[other]),model.body('pelvis').id):continue
                    key=tuple(sorted((first,second)))
                    if key not in pairs or c.dist<pairs[key].dist:pairs[key]=c
                for c in pairs.values():
                    gap=.001-float(c.dist)
                    if gap<=0:continue
                    sign=-1 if int(c.geom1) in object_geoms else 1
                    cost+=1e8*gap**2
                    gradient=-2e8*gap*sign*np.asarray(c.frame[:3])
                    grad[f]+=(1-fraction)*gradient;grad[f+1]+=fraction*gradient
                    worst=max(worst,-float(c.dist))
        for weight,target in support_priors:
            error=x@up-target;cost+=1e8*float(np.sum(weight*error**2));grad+=2e8*(weight*error)[:,None]*up
        for f,target in endpoints.items():
            error=float(up@x[f]-target);cost+=1e8*error**2;grad[f]+=2e8*error*up
        for order,weight in [(1,1e4),(2,1e6)]:
            diff=np.diff(x,n=order,axis=0);cost+=weight*float(np.sum(diff**2));g=2*weight*diff
            if order==1:grad[:-1]-=g;grad[1:]+=g
            else:grad[:-2]+=g;grad[1:-1]-=2*g;grad[2:]+=g
        calls+=1
        if calls%20==0:print('OBJECT_GUIDE',json.dumps(dict(calls=calls,cost=cost,maximum_sampled_penetration_m=worst,elapsed_seconds=time.time()-started)),flush=True)
        return cost/1e4,(basis.T@grad).ravel()/1e4
    try:
        initial=control.ravel();value,gradient=objective(initial);direction=np.sin(np.arange(len(initial))+.37);direction/=np.linalg.norm(direction);eps=1e-6
        numerical=(objective(initial+eps*direction)[0]-objective(initial-eps*direction)[0])/(2*eps);analytic=float(gradient@direction)
        error=abs(numerical-analytic)/max(1.,abs(numerical),abs(analytic))
        if error>.03:raise ValueError(f'Object guide derivative check failed: {error}')
        bounds=[(float(v-.75),float(v+.75)) for v in initial]
        result=minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=250,ftol=1e-10,maxls=30))
        positions=basis@result.x.reshape(count,3)
        return positions,dict(internal_guide_only=True,phase_labels_used=False,support_prior='Source box center proximity to observed initial floor and terminal tabletop rests; Gaussian 8px scale, confidence weighted. No timing labels.',geometry_and_orientation_unchanged=True,solver_success=bool(result.success),message=str(result.message),calls=calls,gradient_relative_error=error,maximum_translation_change_m=float(np.linalg.norm(positions-original,axis=1).max()),elapsed_seconds=time.time()-started,limitations=['Source optical-flow boxes are uncertain; not silhouettes.','Object-only guide must be coupled to robot and independently audited.','No dynamics certificate.'])
    finally:
        model.geom_contype[:]=masks[0];model.geom_conaffinity[:]=masks[1];model.geom_margin[:]=margins
