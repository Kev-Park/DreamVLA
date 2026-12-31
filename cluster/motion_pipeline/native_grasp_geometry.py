"""Small object-relative wrist space for native grasp experiments; fixed support."""
from pathlib import Path
import json,hashlib
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
if __package__:
    from .reference_diagnostics import RegisteredModel
else:
    from reference_diagnostics import RegisteredModel


class GeometryPlanner:
    variable_names=['wrist_vertical_m','wrist_inward_m','wrist_along_rail_m','wrist_rail_tilt_rad']
    lower=[-.055,-.025,-.035,-.85]
    upper=[.035,.025,.035,.85]

    @staticmethod
    def hand_geometry(model,g):
        name=model.m.body(model.m.geom_bodyid[g]).name
        return any(name.startswith(side+'_hand_') or name in [side+'_wrist_yaw_link',side+'_rubber_hand'] for side in ['left','right'])

    @staticmethod
    def fit_isolated_pose(model,q,obj,names,goals):
        """Resolve isolated wrist registration after arm-only IK misses.

        Add waist and at most six centimeters of root translation; leg joints
        stay fixed. This isolated fixture placement is not grounded task/body
        approval and must never be transferred as a whole-body motion.
        """
        selected=[j for j,n in enumerate(names[:29]) if n.startswith('waist_') or (any(n.startswith(side+'_') for side in goals) and any(k in n for k in ['shoulder','elbow','wrist']))]
        cols=7+np.array(selected);joints=np.array([model.m.joint(names[j]).id for j in selected]);dofs=model.m.jnt_dofadr[joints];lo,hi=model.m.jnt_range[joints].T;prior=q[cols].copy();root=q[:3].copy();lower=np.r_[lo,root-.06];upper=np.r_[hi,root+.06];anchor=np.r_[prior,root]
        def value(v,jac=False):
            probe=q.copy();probe[cols]=v[:-3];probe[:3]=v[-3:];model.pose(probe,obj,names,collisions=False);rows=[]
            for side,(position,basis) in goals.items():
                body=model.m.body(side+'_wrist_yaw_link').id;p=model.R@model.d.xpos[body]+model.t;B=model.R@model.d.xmat[body].reshape(3,3)
                if jac:
                    P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body);rows.extend([np.c_[1000*model.R@P[:,dofs],1000*np.eye(3)],np.c_[100*basis.T@model.R@A[:,dofs],np.zeros((3,3))]])
                else:rows.extend([1000*(p-position),100*Rotation.from_matrix(basis.T@B).as_rotvec()])
            weights=np.r_[np.full(len(prior),.001),np.full(3,.1)];rows.append(np.diag(weights) if jac else weights*(v-anchor));return np.vstack(rows) if jac else np.concatenate(rows)
        fit=least_squares(value,np.clip(anchor,lower+1e-9,upper-1e-9),jac=lambda v:value(v,True),bounds=(lower,upper),max_nfev=200,ftol=1e-10,xtol=1e-10,gtol=1e-10);q[cols]=fit.x[:-3];q[:3]=fit.x[-3:];value(fit.x);errors=[]
        for side,(position,basis) in goals.items():
            body=model.m.body(side+'_wrist_yaw_link').id;p=model.R@model.d.xpos[body]+model.t;B=model.R@model.d.xmat[body].reshape(3,3);errors.append(dict(side=side,position_m=float(np.linalg.norm(p-position)),orientation_rad=float(Rotation.from_matrix(basis.T@B).magnitude())))
        return q,errors

    def refit_isolated_wrists(self,model,q,obj,goals):
        return self.fit_isolated_pose(model,q,obj,self.names,goals)

    def release_fingers(self,model,q,obj):
        selected=[j for j,n in enumerate(self.names[29:]) if any(n.startswith(s+'_') for s in model.clip['active_hands'])];cols=36+np.array(selected)
        joints=np.array([model.m.joint(self.names[29+j]).id for j in selected]);dofs=model.m.jnt_dofadr[joints];prior=q[cols].copy();lo=np.maximum(model.m.jnt_range[joints,0],prior-.30);hi=np.minimum(model.m.jnt_range[joints,1],prior+.30)
        model.pose(q,obj,self.names);pairs=[]
        for side in model.clip['active_hands']:
            for digit in ['thumb','index','middle']:
                hit=model.gaps(model.hands[side][digit])
                if hit['pair']:pairs.append(tuple(model.m.geom(name).id for name in hit['pair']))
        avoid=set()
        for outer in range(2):
            model.pose(q,obj,self.names)
            for hit in model.collisions():
                geoms=tuple(model.m.geom(name).id for name in hit['geoms'])
                # This optimizer runs only in the explicitly isolated native
                # hand/object fixture. Its disabled hips, knees and room must
                # not distort a finger aperture or reject a wrist proposal.
                if hit['category']=='robot_robot' and all(self.hand_geometry(model,g) for g in geoms):avoid.add(geoms)
            def value(v,jacobian=False):
                probe=q.copy();probe[cols]=v;model.pose(probe,obj,self.names,collisions=False);rows=[];jac=[]
                for a,b,margin,weight in [(a,b,.004,100.) for a,b in pairs]+[(a,b,.00015,200.) for a,b in sorted(avoid)]:
                    points=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,a,b,.05,points);rows.append(weight*min(0.,gap-margin));gradient=np.zeros(len(cols))
                    if gap<margin and abs(gap)>1e-9:
                        n=(points[3:]-points[:3])/gap
                        if n@(model.d.geom_xpos[b]-model.d.geom_xpos[a])<0:n=-n
                        P,A=np.zeros((2,3,model.m.nv));U,V=np.zeros((2,3,model.m.nv));mj.mj_jac(model.m,model.d,P,A,points[:3],int(model.m.geom_bodyid[a]));mj.mj_jac(model.m,model.d,U,V,points[3:],int(model.m.geom_bodyid[b]));gradient=weight*n@(U[:,dofs]-P[:,dofs])
                    jac.append(gradient)
                return np.r_[rows,.02*(v-prior)] if not jacobian else np.vstack([jac,np.eye(len(v))*.02])
            fit=least_squares(value,np.clip(q[cols],lo+1e-9,hi-1e-9),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=30,ftol=1e-9,xtol=1e-9,gtol=1e-9);q[cols]=fit.x
        return q

    def __init__(self,env,initial,body,fingers,source_report,template_root=None):
        self.env=env;self.initial=initial;self.names=list(env.motion_lib.joint_names)+[env.scene['robot'].joint_names[i] for i in fingers.tolist()]
        self.assignment=env.motion_ids.cpu().numpy();self.models=[];self.q=[];self.base_frames=[];self.preshape=[];self.provenance=[];self.command_base=[]
        previous=json.loads(Path(source_report).read_text());self.previous=previous;self.pools=[] if template_root else None
        refs=env.motion_lib.references if hasattr(env.motion_lib,'references') else None
        if refs is None:
            import os
            refs=Path(json.loads(Path(os.environ['HS_RECONSTRUCTION_ASSETS']).read_text())['reference_dir'])
        for i,clip in enumerate(env.motion_lib.manifest['clips']):
            eid=int(np.flatnonzero(self.assignment==i)[0]);model=RegisteredModel(refs,clip);self.models.append(model)
            q=np.r_[initial['root_pos'][eid].cpu().numpy(),initial['root_rot'][eid].cpu().numpy(),initial['dof_pos'][eid].cpu().numpy(),initial['finger_pos'][eid].cpu().numpy()]
            if self.pools is not None:
                path=Path(template_root)/clip['clip']/'templates.json';pool=json.loads(path.read_text());assert pool['complete'] and pool['source_sha256']==clip['reference_sha256'];self.pools.append(pool['templates'])
            obj=initial['object_poses'][eid].cpu().numpy();model.pose(q,obj,self.names,collisions=False)
            case=previous['cases'][i];assert case['clip']==clip['clip']
            path=Path(source_report).parent/case['data'];assert hashlib.sha256(path.read_bytes()).hexdigest()==case['data_sha256']
            with np.load(path) as z:
                last=z['object_pose_wxyz'][-1].copy();last[:3]=np.median(z['object_pose_wxyz'][-10:,:3],axis=0);last[3:]=Rotation.from_quat(z['object_pose_wxyz'][-10:,[4,5,6,3]]).mean().as_quat()[[3,0,1,2]]
                held=z['qpos'][-1].copy();lastf=np.median(z['qpos'][-10:,36:],axis=0);command=z['finger_target'].copy()
            profile=(case.get('parameters') or case['profile_rad'])[:8]
            for offset,side,op in [(0,'left',6),(7,'right',7)]:
                command[offset]-=profile[op]
                for j in range(1,7):
                    digit=0 if j<3 else 1 if j<5 else 2
                    command[offset+j]-=(1 if digit==0 else -1)*(1 if side=='left' else -1)*profile[(0 if side=='left' else 3)+digit]
            self.command_base.append(command)
            use=self.pools is None and case['maximum_object_drop_m']<.1 and case['mean_object_error_m']<.12
            C=Rotation.from_quat(obj[[4,5,6,3]])*Rotation.from_quat(last[[4,5,6,3]]).inv() if use else Rotation.identity()
            shift=obj[:3]-C.apply(last[:3]) if use else np.zeros(3)
            frames={}
            if use:
                arm=[7+j for j,n in enumerate(self.names[:29]) if any(n.startswith(s+'_') for s in clip['active_hands']) and any(k in n for k in ['shoulder','elbow','wrist'])]
                q[arm]=held[arm];model.pose(q,obj,self.names,collisions=False)
            for side in clip['active_hands']:
                bid=model.m.body(side+'_wrist_yaw_link').id
                p=model.R@model.d.xpos[bid]+model.t;B=model.R@model.d.xmat[bid].reshape(3,3)
                frames[side]=(C.apply(p)+shift,C.as_matrix()@B)
            self.base_frames.append(frames);self.q.append(q);self.preshape.append(lastf if use else q[36:].copy())
            self.provenance.append(dict(clip=clip['clip'],settled_grasp_registration_used=use,world_rotation=C.as_quat()[[3,0,1,2]].tolist(),world_translation_m=shift.tolist(),parent_search_data_sha256=case['data_sha256']))

    def plan(self,profiles):
        plans=[];rows=[]
        for eid,v in enumerate(profiles):
            clip=int(self.assignment[eid]);model=self.models[clip];q=self.q[clip].copy();obj=self.initial['object_poses'][eid].cpu().numpy();errors=[]
            frames=self.base_frames[clip];preshape=self.preshape[clip]
            template=None
            if self.pools is not None:
                template=self.pools[clip][int(np.clip(round(v[12]),0,len(self.pools[clip])-1))]
                frames={s:(np.array(f['position']),np.array(f['rotation'])) for s,f in template['wrist_frames'].items()};preshape=np.array(template['reference_fingers'])
            goals={}
            for side,(wrist,B) in frames.items():
                inward=obj[:3]-wrist;inward[2]=0;inward/=max(np.linalg.norm(inward),1e-9)
                along=np.cross([0.,0.,1.],inward);C=Rotation.from_rotvec(v[11]*along)
                center=wrist+B@np.array([.12,0.,0.])
                target=center+C.apply(wrist-center)+v[8]*np.array([0,0,1.])+v[9]*inward+v[10]*along
                orient=C.as_matrix()@B;body=model.m.body(side+'_wrist_yaw_link').id
                goals[side]=(target,orient)
                selected=[j for j,n in enumerate(self.names[:29]) if n.startswith(side+'_') and any(p in n for p in ['shoulder','elbow','wrist'])]
                indices=7+np.array(selected);joints=np.array([model.m.joint(self.names[j]).id for j in selected]);dofs=model.m.jnt_dofadr[joints];lo,hi=model.m.jnt_range[joints].T;seed=q[indices].copy()
                def value(x,jacobian=False):
                    probe=q.copy();probe[indices]=x;model.pose(probe,obj,self.names,collisions=False)
                    p=model.R@model.d.xpos[body]+model.t;R=model.R@model.d.xmat[body].reshape(3,3)
                    if not jacobian:return np.r_[p-target,.12*Rotation.from_matrix(orient.T@R).as_rotvec(),.0001*(x-seed)]
                    P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body)
                    return np.vstack([model.R@P[:,dofs],.12*orient.T@model.R@A[:,dofs],np.eye(len(x))*.0001])
                fit=least_squares(value,np.clip(seed,lo+1e-9,hi-1e-9),jac=lambda x:value(x,True),bounds=(lo,hi),max_nfev=35,ftol=1e-9,xtol=1e-9,gtol=1e-9)
                q[indices]=fit.x;error=value(fit.x);errors.append(dict(side=side,position_m=float(np.linalg.norm(error[:3])),orientation_rad=float(np.linalg.norm(error[3:6])/.12)))
            arm_errors=errors;waist_ik=any(e['position_m']>.00005 or e['orientation_rad']>.0005 for e in errors)
            if waist_ik:q,errors=self.refit_isolated_wrists(model,q,obj,goals)
            # Back away from each actual contact normal. Uniform negative
            # closure can move a wrapped digit into the opposite rail face.
            q[36:]=preshape
            for offset,side,op in [(0,'left',6),(7,'right',7)]:
                if side not in model.clip['active_hands']:continue
                q[36+offset]=(preshape[offset] if template is not None else self.q[clip][36+offset])+v[op]
            for j,name in enumerate(self.names[29:],36):
                q[j]=np.clip(q[j],*model.m.jnt_range[model.m.joint(name).id])
            measured=bool(template and template.get('measured_native_incumbent'))
            loaded_hypothesis=bool(template and template.get('loaded_contact_hypothesis'))
            if not (measured or loaded_hypothesis):q=self.release_fingers(model,q,obj)
            model.pose(q,obj,self.names);hits=model.collisions();depth=max([0.]+[h['depth_m'] for h in hits]);ik_valid=all(e['position_m']<.0001 and e['orientation_rad']<.001 for e in errors)
            hand_hits=[]
            for h in hits:
                ids=[model.m.geom(name).id for name in h['geoms']]
                if (h['category']=='robot_robot' and all(self.hand_geometry(model,g) for g in ids)) or (h['category']=='object_robot' and any(self.hand_geometry(model,g) for g in ids)):hand_hits.append(h)
            hand_depth=max([0.]+[h['depth_m'] for h in hand_hits]);object_depth=max([0.]+[h['depth_m'] for h in hand_hits if h['category']=='object_robot']);self_depth=max([0.]+[h['depth_m'] for h in hand_hits if h['category']=='robot_robot'])
            # A measured loaded base contains ordinary compliant contact.
            # Synthetic additions retain that base but inherit no acceptance.
            # Its initial tolerances are exactly the existing native screen's
            # 3mm object / 1mm self limits; generated open seeds stay separate.
            isolated_valid=ik_valid and ((object_depth<.003 and self_depth<.001) if measured or loaded_hypothesis else hand_depth<=1e-6)
            # Preserve the full-body failure in provenance. It cannot certify
            # a task pose, but is not part of this isolated screening physics.
            plans.append(q if isolated_valid else self.q[clip].copy());rows.append(dict(valid=bool(depth<=1e-6 and ik_valid),isolated_hand_geometry_valid=bool(isolated_valid),isolated_hand_penetration_m=hand_depth,measured_native_incumbent=measured,synthetic_loaded_contact_hypothesis=loaded_hypothesis,initial_hand_object_penetration_m=object_depth,initial_hand_self_penetration_m=self_depth,full_body_support_validated=False,initial_penetration_m=depth,ik=errors,preceding_arm_only_ik=arm_errors,isolated_waist_ik_used=waist_ik,isolated_root_shift_m=(q[:3]-self.q[clip][:3]).tolist(),template_index=template['index'] if template else None,initial_collision_pairs=sorted(hits,key=lambda h:h['depth_m'],reverse=True)[:4]))
        return np.array(plans),rows

    def command_references(self,profiles):
        result=np.array([self.command_base[int(i)] for i in self.assignment])
        if self.pools is not None:
            for eid,v in enumerate(profiles):
                pool=self.pools[int(self.assignment[eid])];template=pool[int(np.clip(round(v[12]),0,len(pool)-1))];result[eid]=template.get('motor_reference',template['reference_fingers'])
        return result
