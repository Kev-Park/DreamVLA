"""Fit an opposing thumb with bounded wrist redundancy and native geometry.

Preserve the measured load-bearing middle-pad patch, allowing tangent slip along
its component. Adjust arm/hand posture locally when thumb-only opposition is
unreachable. Bound wrist displacement and rotation, retain pose, and screen
object/self clearance. Proposed contact-pressure commands use unchanged native
drives; they remain hypotheses until acquisition and full transport are replayed.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares,lsq_linear
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .native_hand_bounds import planning_bounds


def fit(model,q,obj,names,side,support_surface='middle'):
    assert support_surface in ['middle','palm','deep_hook'];deep_hook=support_surface=='deep_hook';support_digit='middle' if deep_hook else support_surface
    model.pose(q,obj,names);hit=model.gaps(model.hands[side][support_digit]);assert hit['pair'] and abs(hit['gap_m'])<(.2 if support_surface=='palm' else .004)
    middle,component=[model.m.geom(n).id for n in hit['pair']]
    w=np.array(hit['witness_world']);normal=(w[1]-w[0])/hit['gap_m']
    if normal@(model.R@(model.d.geom_xpos[component]-model.d.geom_xpos[middle]))<0:normal=-normal
    normal/=np.linalg.norm(normal);verts=model.vertices(component);_,_,axes=np.linalg.svd(verts-verts.mean(0),full_matrices=False)
    tangent=axes[0]-normal*(axes[0]@normal);tangent/=max(np.linalg.norm(tangent),1e-8)
    posts=[g for g in model.object_geoms if model.m.geom_type[g]==6 and model.m.geom_size[g,2]>.03 and model.m.geom_size[g,2]>max(model.m.geom_size[g,:2])]
    post_gap=min([1.]+[float(mj.mj_geomDistance(model.m,model.d,middle,g,1.,None)) for g in posts])
    load_face_revision=None;maximum_wrist_shift=.022
    # A nearest upright-post contact is not automatically a load-bearing rim
    # grasp. For an open container, find the nearby upper horizontal rail and
    # place the middle pad beneath it before fitting an opposing thumb above.
    if normal[2]<.35 or post_gap<.003 or support_surface=='palm':
        pad=model.vertices(middle);top=pad[pad[:,2]>pad[:,2].max()-.001].mean(0);rails=[]
        for g in model.object_geoms:
            size=model.m.geom_size[g]
            if model.m.geom_type[g]!=6 or max(size[:2])<.06 or size[2]>.015:continue
            V=model.R@model.d.geom_xmat[g].reshape(3,3);center=model.R@model.d.geom_xpos[g]+model.t
            if abs(V[2,2])<.95:continue
            local=V.T@(top-center);long=int(np.argmax(size[:2]));short=1-long
            local[long]=np.clip(local[long],-size[long]+.035,size[long]-.035);local[short]=np.clip(local[short],-.5*size[short],.5*size[short]);local[2]=-size[2]-.00035
            target=center+V@local;rails.append((np.linalg.norm(target-top),g,target,V[:,2],V[:,long]))
        assert rails,'No reachable horizontal rail hypothesis'
        distance,component,target,normal,tangent=min(rails,key=lambda z:z[0]);w=np.array([target,target+.00035*normal]);verts=model.vertices(component);maximum_wrist_shift=.14 if support_surface=='palm' else .065
        load_face_revision=dict(original_nearest_pair=hit['pair'],selected_component=model.m.geom(component).name,desired_middle_contact=target.tolist(),desired_hand_to_object_normal=normal.tolist(),pad_displacement_m=float(distance),reason='Select support beneath a nearby horizontal rim and keep competing upright-post contacts clear; this is a new geometric hypothesis, not native acceptance.')
    opposite=w[1]+normal*((verts@normal).max()-w[1]@normal+.00035)
    body=model.m.body(side+'_wrist_yaw_link').id;W=model.R@model.d.xpos[body]+model.t;B=model.R@model.d.xmat[body].reshape(3,3)
    selected=[j for j,n in enumerate(names) if n.startswith(side+'_') and (any(k in n for k in ['shoulder','elbow','wrist']) or ('_hand_' in n if support_surface in ['palm','deep_hook'] else '_hand_thumb_' in n))]
    cols=7+np.array(selected);joints=np.array([model.m.joint(names[j]).id for j in selected]);bounds=model.m.jnt_range[joints].copy();prior=q[cols].copy()
    fingers=np.array(['_hand_' in names[j] for j in selected]);bounds[fingers]=planning_bounds(model,[names[j] for j in selected if '_hand_' in names[j]])
    bounds[:,0]=np.maximum(bounds[:,0],prior-np.where(fingers,.9,1.2 if support_surface=='palm' else .65));bounds[:,1]=np.minimum(bounds[:,1],prior+np.where(fingers,.9,1.2 if support_surface=='palm' else .65))
    maximum_rotation=2.2 if support_surface=='palm' else .65
    hook_ids=np.array([i for i,j in enumerate(selected) if '_hand_middle_' in names[j]],dtype=int);closing_sign=1. if side=='right' else -1.
    thumb=[g for g in model.hands[side]['thumb'] if model.m.body(model.m.geom_bodyid[g]).name==side+'_hand_thumb_2_link']
    owned={model.m.body(model.m.geom_bodyid[g]).name for groups in model.hands[side].values() for g in groups}
    finger_geoms=[g for group in model.hands[side].values() for g in group]
    post_pairs=[(g,h) for g in finger_geoms for h in posts if mj.mj_geomDistance(model.m,model.d,g,h,.07,None)<.06] if load_face_revision else []
    def contact(g):
        pts=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,g,component,1.,pts);points=pts.reshape(2,3)@model.R.T+model.t
        n=(points[1]-points[0])/gap if abs(gap)>1e-9 else normal.copy()
        if n@(model.R@(model.d.geom_xpos[component]-model.d.geom_xpos[g]))<0:n=-n
        return float(gap),points,n/max(np.linalg.norm(n),1e-9)
    def sample(v):
        probe=q.copy();probe[cols]=v;model.pose(probe,obj,names)
        mg,mp,mn=contact(middle);tg,g,tp,tn=min([(contact(g)[0],g,*contact(g)[1:]) for g in thumb],key=lambda z:z[0])
        hits=[h for h in model.collisions() if any(b in owned for b in h['bodies'])]
        depth=max([0.]+[h['depth_m'] for h in hits if h['category']=='object_robot']);selfdepth=max([0.]+[h['depth_m'] for h in hits if h['category']=='robot_robot' and all(b in owned for b in h['bodies'])])
        p=model.R@model.d.xpos[body]+model.t;r=Rotation.from_matrix(B.T@model.R@model.d.xmat[body].reshape(3,3)).as_rotvec()
        return probe,mg,mp,mn,tg,g,tp,tn,depth,selfdepth,p,r
    def residual(v):
        _,mg,mp,mn,tg,g,tp,tn,depth,sd,p,r=sample(v)
        me=mp[0]-w[0];me-=.9*tangent*(me@tangent);te=tp[0]-opposite;te-=.9*tangent*(te@tangent)
        clearance=np.array([mj.mj_geomDistance(model.m,model.d,g,h,.1,None) for g,h in post_pairs])
        contact_error=np.r_[2000*min(0.,tg-.001),3.*(closing_sign*v[hook_ids].sum()-2.4)] if deep_hook else np.r_[700*te,1800*(tg-.00035),2.*(tn+normal)]
        return np.r_[1000*me,1800*(mg-.00035),2.*(mn-normal),contact_error,2500*np.minimum(0.,clearance-.003),5000*max(0.,depth-.0001),5000*max(0.,sd-.0001),10*(p-W),2*r,4000*max(0.,np.linalg.norm(p-W)-maximum_wrist_shift),100*max(0.,np.linalg.norm(r)-maximum_rotation),.01*(v-prior)]
    starts=[prior.copy() for _ in range(3)]
    for v,delta in zip(starts,[0.,-.35,.35]):
        for j,index in enumerate(selected):
            if names[index].endswith('wrist_yaw_joint'):v[j]+=delta
    if support_surface in ['palm','deep_hook']:
        # A local fit starting above a solid rim cannot cross it to discover an
        # under-rim support pose. Seed complete, geometry-derived wrist frames
        # on the other side first; the final contact/clearance fit remains the
        # same. This is a static grasp hypothesis, not an insertion trajectory.
        arm=np.flatnonzero(~fingers);arm_cols=cols[arm];arm_dofs=model.m.jnt_dofadr[joints[arm]]
        def wrist_ik(value,position,basis):
            def fun(x,jac=False):
                probe=q.copy();probe[cols]=value;probe[arm_cols]=x;model.pose(probe,obj,names,collisions=False);p=model.R@model.d.xpos[body]+model.t;C=model.R@model.d.xmat[body].reshape(3,3)
                if jac:
                    J,K=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,J,K,body);return np.vstack([1000*model.R@J[:,arm_dofs],100*basis.T@model.R@K[:,arm_dofs],.01*np.eye(len(x))])
                return np.r_[1000*(p-position),100*Rotation.from_matrix(basis.T@C).as_rotvec(),.01*(x-prior[arm])]
            solution=least_squares(fun,np.clip(value[arm],bounds[arm,0]+1e-7,bounds[arm,1]-1e-7),jac=lambda x:fun(x,True),bounds=(bounds[arm,0],bounds[arm,1]),max_nfev=80,ftol=1e-9,xtol=1e-9,gtol=1e-9);out=value.copy();out[arm]=solution.x;fun(solution.x);return out
        orientations=[B@Rotation.from_euler(axis,angle).as_matrix() for axis in ['y','z'] for angle in [-np.pi/2,np.pi/2]] if not deep_hook else [B,B,B]
        for k,basis in enumerate(orientations):
            value=prior.copy()
            if deep_hook:value[hook_ids]=closing_sign*np.array([[1.1,1.3],[1.2,1.2],[1.3,1.1]][k])
            value=wrist_ik(value,W,basis);points=model.vertices(middle);top=points[points@normal>(points@normal).max()-.001].mean(0);position=model.R@model.d.xpos[body]+model.t+w[0]-top;starts.append(wrist_ik(value,position,basis))
    fits=[least_squares(residual,np.clip(v,bounds[:,0]+1e-7,bounds[:,1]-1e-7),bounds=(bounds[:,0],bounds[:,1]),max_nfev=120,diff_step=1e-4,ftol=1e-8,xtol=1e-8,gtol=1e-8) for v in starts]
    best=min(fits,key=lambda f:np.linalg.norm(residual(f.x)));probe,mg,mp,mn,tg,g,tp,tn,depth,sd,p,r=sample(best.x)
    minimum_post_gap=min([1.]+[float(mj.mj_geomDistance(model.m,model.d,g,h,.1,None)) for g,h in post_pairs])
    contact_valid=(tg>.0005 and closing_sign*best.x[hook_ids].sum()>2.2 and mn[2]>.5) if deep_hook else (abs(tg)<.002 and mn@tn<-.5)
    valid=bool(abs(mg)<.002 and contact_valid and depth<.00075 and sd<.001 and minimum_post_gap>.001 and np.linalg.norm(p-W)<maximum_wrist_shift+.0005 and np.linalg.norm(r)<maximum_rotation+.01)
    force_terms=[]
    for digit,geom,points,n in [(support_digit,middle,mp,mn),('thumb',g,tp,tn)]:
        ids=[j for j,name in enumerate(names[29:]) if name.startswith(side+'_hand_'+digit+'_')];dofs=np.array([model.m.jnt_dofadr[model.m.joint(names[29+j]).id] for j in ids],dtype=int);P,A=np.zeros((2,3,model.m.nv));mj.mj_jac(model.m,model.d,P,A,model.R.T@(points[0]-model.t),int(model.m.geom_bodyid[geom]));force_terms.append((np.array(ids,dtype=int),model.R@P[:,dofs],digit,.5*(points[0]+points[1]),n.copy()))
    evidence=dict(valid=valid,side=side,support_surface=support_surface,support_gap_m=mg,thumb_gap_m=tg,hook_flexion_sum_rad=float(closing_sign*best.x[hook_ids].sum()) if len(hook_ids) else None,opposing_normal_dot=float(mn@tn),object_depth_m=depth,hand_self_depth_m=sd,wrist_shift_m=(p-W).tolist(),wrist_rotation_rad=r.tolist(),load_bearing_face_revision=load_face_revision,minimum_nonload_post_gap_m=minimum_post_gap,evaluations=sum(f.nfev for f in fits))
    return probe,force_terms,evidence


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','search','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clips',nargs='+',required=True);p.add_argument('--support-surface',choices=['middle','palm','deep_hook'],default='middle');a=p.parse_args();bundle=json.loads(a.assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());source=json.loads((a.search/'report.json').read_text());root=Path(bundle['grasp_search_geometry']['template_root']);a.output.mkdir(parents=True,exist_ok=False);out=a.output/'templates';out.mkdir();reports=[]
    for c in manifest['clips']:
        original=root/c['clip']/'templates.json';folder=out/c['clip'];folder.mkdir()
        if c['clip'] not in a.clips:(folder/'templates.json').symlink_to(original.resolve());continue
        old=json.loads(original.read_text());case,=[v for v in source['cases'] if v['clip']==c['clip']];path=a.search/case['data'];assert digest(path)==case['data_sha256'];assert case['retained_fraction']>=.95
        with np.load(path) as z:q=z['qpos'][-1].copy();q[36:]=np.median(z['qpos'][-10:,36:],axis=0);obj=z['object_pose_wxyz'][-1].copy();motor=z['finger_target'].copy();names=z['joint_names'].tolist()
        model=RegisteredModel(refs,c);fitted=q.copy();terms=[];evidence=[]
        for side in c['active_hands']:
            proposal,force,check=fit(model,fitted,obj,names,side,a.support_surface);evidence.append(check)
            if check['valid']:fitted=proposal;terms.extend(force)
            print('OPPOSED_WRIST_FIT',c['clip'],check,flush=True)
        pool=[copy.deepcopy(old['templates'][0])]
        if terms:
            model.pose(q,obj,names);original_frames={}
            for side in c['active_hands']:
                b=model.m.body(side+'_wrist_yaw_link').id;original_frames[side]=(model.R@model.d.xpos[b]+model.t,model.R@model.d.xmat[b].reshape(3,3))
            model.pose(fitted,obj,names);frames={}
            for side in c['active_hands']:
                b=model.m.body(side+'_wrist_yaw_link').id;p=model.R@model.d.xpos[b]+model.t;B=model.R@model.d.xmat[b].reshape(3,3);prior_p,prior_B=original_frames[side];old_frame=old['templates'][0]['wrist_frames'][side]
                frames[side]=dict(position=(np.array(old_frame['position'])+p-prior_p).tolist(),rotation=(B@prior_B.T@np.array(old_frame['rotation'])).tolist())
            for force in [5.,10.,15.,20.,25.,30.,35.]:
                # Counter-opening commands from a post-interlocked incumbent
                # can unfold a newly cleared grip during unloaded acquisition.
                # Start at its actual desired posture. Add opposing pressure
                # and the object's static weight share on the lower pad.
                command=fitted[36:].copy();radius=max(bundle['clips'][int(c['clip'][-2:])-1]['extent'])/2
                directions=[];columns=[]
                for _,_,_,point,n in terms:
                    axis=np.eye(3)[np.argmin(abs(n))];u=np.cross(n,axis);u/=np.linalg.norm(u);v=np.cross(n,u)
                    D=np.array([n+u,n-u,n+v,n-v]).T;directions.append(D)
                    columns.append(np.vstack([D,np.cross(point-obj[:3],D.T).T/radius]))
                matrix=np.concatenate(columns,axis=1);normal_sum=np.kron(np.eye(len(terms)),np.ones((1,4)))
                rhs=np.array([0.,0.,c['mass_kg']*9.81,0.,0.,0.])
                preferred=np.array([force+c['mass_kg']*9.81/len(c['active_hands']) if digit in ['middle','palm'] else force for _,_,digit,_,_ in terms])
                allocation=lsq_linear(np.vstack([100*matrix,.1*normal_sum,.01*np.eye(4*len(terms))]),np.r_[100*rhs,.1*preferred,np.zeros(4*len(terms))],bounds=(np.full(4*len(terms),.125),np.full(4*len(terms),20.)),tol=1e-10)
                wrench_error=matrix@allocation.x-rhs
                contact_forces=[D@allocation.x[4*i:4*i+4] for i,D in enumerate(directions)]
                for (cols,jacobian,digit,point,n),vector in zip(terms,contact_forces):
                    command[cols]=fitted[36+cols]+np.clip(jacobian.T@vector,-3.,3.)/15.
                if a.support_surface=='deep_hook':
                    command=fitted[36:].copy();closing_preload=force/250.
                    for side in c['active_hands']:
                        ids=[j for j,n in enumerate(names[29:]) if n.startswith(side+'_hand_middle_')];command[ids]+=(1 if side=='right' else -1)*closing_preload
                limits=planning_bounds(model,names[29:]);command=np.clip(command,limits[:,0],limits[:,1]);v=copy.deepcopy(old['templates'][0]);v.pop('measured_native_incumbent',None);v.update(index=len(pool),wrist_frames=frames,reference_fingers=fitted[36:].tolist(),motor_reference=command.tolist(),loaded_contact_hypothesis=dict(method=__doc__,source_data_sha256=digest(path),fitted_contacts=evidence,preferred_thumb_pressure_N=force,allocated_contact_force_vectors_N=[f.tolist() for f in contact_forces],friction_cone_mu=1.,unclamped_wrench_force_error_N=wrench_error[:3].tolist(),unclamped_wrench_moment_error_Nm=(wrench_error[3:]*radius).tolist(),allocation_scope='Approximate static four-ray friction-cone balance about geometric object root, matching native mu=1; actuator clamping and native dynamics require fresh validation.',native_validated=False));pool.append(v)
                if a.support_surface=='deep_hook':
                    v['loaded_contact_hypothesis'].update(preferred_thumb_pressure_N=None,allocation_used_for_motor_commands=False,closing_preload_rad=closing_preload,motor_command_model='Physical finger posture plus bounded closing preload on each middle digit; other fingers retain their cleared physical posture. The separately recorded allocator is not used for these commands.')
        old.update(templates=pool,opposed_wrist_augmentation=dict(method=__doc__,source_data_sha256=digest(path),native_validated=False))
        (folder/'templates.json').write_text(json.dumps(old,indent=2));reports.append(dict(clip=c['clip'],fits=evidence,generated=len(pool)-1))
    bundle['grasp_search_geometry']['template_root']=str(out.resolve());bundle.pop('grasp_validate_incumbent_only',None)
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,clips=reports),indent=2))


if __name__=='__main__':main()
