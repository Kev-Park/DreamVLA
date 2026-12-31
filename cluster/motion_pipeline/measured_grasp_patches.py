"""Attribute grasp patches to native loaded contact positions, not proximity.

Mean native contact locations guide selection of a real hand/object surface
witness. Poor geometry correspondence is rejected and explicitly reported.
These are transferable geometric hypotheses, never a target physics certificate.
"""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation


def force_geometry_proxy(model,data,index,names,parts,digits,source_bounds,target_bounds):
    """Legacy fallback with force attribution but no recorded contact point."""
    forces=np.linalg.norm(data['object_robot_force'],axis=-1);scale=np.diff(target_bounds,axis=0)[0]/np.diff(source_bounds,axis=0)[0];guides=[];audit=[]
    first,last=max(0,index-10),min(len(forces),index+11)
    for side,required in digits.items():
        for digit in required:
            ids=[j for j,n in enumerate(parts) if n.startswith(side+'_hand_'+digit+'_') or (digit=='palm' and n==side+'_wrist_yaw_link')]
            body_index=max(ids,key=lambda j:forces[first:last,j].mean());body=parts[body_index]
            valid=np.flatnonzero(forces[:,body_index]>.1);valid=valid[(valid>=first)&(valid<last)]
            if not len(valid):continue
            j=min(valid,key=lambda j:abs(j-index));obj=data['object_pose_wxyz'][j];model.pose(data['qpos'][j],obj,names,collisions=False);F=data['object_robot_force'][j,body_index];options=[]
            for ga in model.hands[side][digit]:
                if model.m.body(model.m.geom_bodyid[ga]).name!=body:continue
                for gb in model.object_geoms:
                    if np.linalg.norm(model.d.geom_xpos[ga]-model.d.geom_xpos[gb])>model.m.geom_rbound[ga]+model.m.geom_rbound[gb]+.003:continue
                    witness=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,int(ga),int(gb),.0031,witness)
                    if abs(gap)<1.e-8 or abs(gap)>.003:continue
                    n=(witness[3:]-witness[:3])/gap
                    if n@(model.d.geom_xpos[gb]-model.d.geom_xpos[ga])<0:n=-n
                    n=model.R@n;alignment=float(n@F/max(np.linalg.norm(F),1.e-9));world=witness.reshape(2,3)@model.R.T+model.t
                    if alignment>=-.2:options.append((abs(gap)+.01*(1-alignment),int(ga),gap,n,world,alignment))
            if not options:continue
            _,ga,gap,n,world,alignment=min(options,key=lambda v:v[0]);b=int(model.m.geom_bodyid[ga]);B=model.R@model.d.xmat[b].reshape(3,3);pos=model.R@model.d.xpos[b]+model.t;O=Rotation.from_quat(obj[[4,5,6,3]]).as_matrix();local=O.T@(world[1]-obj[:3]);normal=(O.T@n)/scale;normal/=np.linalg.norm(normal)
            row=dict(side=side,digit=digit,body=body,source_frame=int(j),normal_force_alignment=alignment,native_contact_force_world_N=F.tolist(),native_contact_point_available=False,accepted=True)
            audit.append(row);guides.append(dict(side=side,digit=digit,body=body,hand_point_body=(B.T@(world[0]-pos)).tolist(),normal_body=(B.T@n).tolist(),object_point=(target_bounds.mean(0)+scale*(local-source_bounds.mean(0))).tolist(),normal_object=normal.tolist(),native_gap_m=float(gap),native_contact_guide=row,scope='Force-attributed geometric witness proxy; native contact point was not recorded. Target physical motion unvalidated.'))
    return guides,dict(available=bool(guides),native_contact_locations_available=False,force_attributed_geometry_proxy=True,patches=audit,accepted_patches=len(guides))


def extract(source_model, data, index, names, parts, digits, source_bounds, target_bounds):
    if 'object_robot_contact_position' not in data:
        if 'object_robot_force' in data:return force_geometry_proxy(source_model,data,index,names,parts,digits,source_bounds,target_bounds)
        return [],dict(available=False,reason='Legacy trace has no native contact locations')
    scale=np.diff(target_bounds,axis=0)[0]/np.diff(source_bounds,axis=0)[0]
    source_center=source_bounds.mean(0);target_center=target_bounds.mean(0)
    model=source_model;guides=[];audit=[]
    forces=np.linalg.norm(data['object_robot_force'],axis=-1)
    first,last=max(0,index-10),min(len(forces),index+11)
    for side,required in digits.items():
        for digit in required:
            ids=[j for j,n in enumerate(parts) if n.startswith(side+'_hand_'+digit+'_') or (digit=='palm' and n in [side+'_wrist_yaw_link',side+'_rubber_hand'])]
            body_index=max(ids,key=lambda j:np.median(forces[first:last,j]))
            body=parts[body_index]
            valid=[j for j in range(first,last) if forces[j,body_index]>.1 and np.isfinite(data['object_robot_contact_position'][j,body_index]).all()]
            if not valid:
                audit.append(dict(side=side,digit=digit,accepted=False,reason='No finite loaded native point'));continue
            j=min(valid,key=lambda j:abs(j-index));q=data['qpos'][j];obj=data['object_pose_wxyz'][j]
            model.pose(q,obj,names,collisions=False)
            point=data['object_robot_contact_position'][j,body_index];force=data['object_robot_force'][j,body_index]
            candidates=[]
            for ga in model.hands[side][digit]:
                if model.m.body(model.m.geom_bodyid[ga]).name!=body:continue
                for gb in model.object_geoms:
                    center=model.R@model.d.geom_xpos[gb]+model.t
                    if np.linalg.norm(center-point)>model.m.geom_rbound[gb]+.025:continue
                    witness=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,int(ga),int(gb),.05,witness)
                    if abs(gap)<1e-8 or gap>=.05:continue
                    normal=(witness[3:]-witness[:3])/gap
                    if normal@(model.d.geom_xpos[gb]-model.d.geom_xpos[ga])<0:normal=-normal
                    normal=model.R@normal;world=np.reshape(witness,(2,3))@model.R.T+model.t
                    correspondence=max(np.linalg.norm(world[0]-point),np.linalg.norm(world[1]-point))
                    alignment=float(normal@force/max(np.linalg.norm(force),1e-9))
                    score=correspondence+.01*max(0.,-alignment)
                    candidates.append((score,correspondence,int(ga),int(gb),gap,world,normal,alignment))
            if not candidates:
                audit.append(dict(side=side,digit=digit,accepted=False,reason='No geometry witness near measured loaded point'));continue
            _,error,ga,gb,gap,world,normal,alignment=min(candidates,key=lambda x:x[0])
            row=dict(side=side,digit=digit,body=body,source_frame=j,native_contact_point_world=point.tolist(),native_contact_force_world_N=force.tolist(),surface_correspondence_error_m=float(error),normal_force_alignment=alignment,accepted=bool(error<=.015 and alignment>=-.2))
            audit.append(row)
            if not row['accepted']:continue
            b=int(model.m.geom_bodyid[ga]);B=model.R@model.d.xmat[b].reshape(3,3);p=model.R@model.d.xpos[b]+model.t
            O=Rotation.from_quat(obj[[4,5,6,3]]).as_matrix();local=O.T@(world[1]-obj[:3]);normal_object=(O.T@normal)/scale;normal_object/=np.linalg.norm(normal_object)
            guides.append(dict(side=side,digit=digit,body=model.m.body(b).name,hand_point_body=(B.T@(world[0]-p)).tolist(),normal_body=(B.T@normal).tolist(),object_point=(target_center+scale*(local-source_center)).tolist(),normal_object=normal_object.tolist(),native_gap_m=float(gap),native_contact_guide=row,scope='Measured source load patch fitted to receiving geometry; target pickup unvalidated'))
    return guides,dict(available=True,scale_source_geometry_to_target=scale.tolist(),patches=audit,accepted_patches=len(guides))
