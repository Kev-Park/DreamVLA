"""Add opposed thumb contacts to a measured object-relative grasp hypothesis.

Keep the measured wrists and other digits. Reflect each load-bearing middle-pad
witness onto the opposite surface of the same collision component, fit the thumb
there with actual geometry and native bounds, and propose bounded inward drive
torque. These synthetic contact seeds inherit no native acceptance. They require
new loading, acquisition, complete transport and release checks.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from .reference_diagnostics import RegisteredModel,digest
from .native_hand_bounds import planning_bounds


def fit_thumb(model,q,obj,names,side,along):
    model.pose(q,obj,names)
    middle=model.gaps(model.hands[side]['middle']);assert middle['gap_m']<.003 and middle['pair']
    a,b=[model.m.geom(name).id for name in middle['pair']]
    assert model.kinds[a]=='robot' and model.kinds[b]=='object'
    pts=np.array(middle['witness_world']);normal=(pts[1]-pts[0])/middle['gap_m'] if abs(middle['gap_m'])>1e-8 else model.R@(model.d.geom_xpos[b]-model.d.geom_xpos[a])
    if normal@(model.R@(model.d.geom_xpos[b]-model.d.geom_xpos[a]))<0:normal=-normal
    normal/=np.linalg.norm(normal)
    vertices=model.vertices(b);_,_,axes=np.linalg.svd(vertices-vertices.mean(0),full_matrices=False)
    tangent=axes[0]-normal*(axes[0]@normal);tangent/=max(np.linalg.norm(tangent),1e-8)
    target=pts[1]+normal*((vertices@normal).max()-pts[1]@normal+.00025)+along*tangent
    cols=np.array([7+j for j,n in enumerate(names) if n.startswith(side+'_hand_thumb_')]);assert len(cols)==3
    joints=np.array([model.m.joint(names[j-7]).id for j in cols]);dofs=model.m.jnt_dofadr[joints]
    limits=planning_bounds(model,[names[j-7] for j in cols]);prior=q[cols].copy()
    distal=[g for g in model.hands[side]['thumb'] if model.m.body(model.m.geom_bodyid[g]).name==side+'_hand_thumb_2_link']
    thumb_bodies={side+'_hand_thumb_'+str(j)+'_link' for j in range(3)}
    def sample(value):
        probe=q.copy();probe[cols]=value;model.pose(probe,obj,names)
        choices=[]
        for g in distal:
            points=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,g,b,10.,points)
            choices.append((gap,g,points.copy()))
        gap,g,points=min(choices,key=lambda v:v[0]);world=points.reshape(2,3)@model.R.T+model.t
        n=(world[1]-world[0])/gap if abs(gap)>1e-8 else -normal
        if n@(model.R@(model.d.geom_xpos[b]-model.d.geom_xpos[g]))<0:n=-n
        n/=max(np.linalg.norm(n),1e-9)
        hits=[h for h in model.collisions() if any(k in thumb_bodies for k in h['bodies'])]
        object_depth=max([0.]+[h['depth_m'] for h in hits if h['category']=='object_robot'])
        self_depth=max([0.]+[h['depth_m'] for h in hits if h['category']=='robot_robot'])
        return gap,g,world,n,object_depth,self_depth
    def residual(value):
        gap,g,world,n,depth,self_depth=sample(value)
        error=world[0]-target;error-=.9*tangent*(error@tangent)
        return np.r_[400*error,1600*(gap-.00025),.3*(n+normal),3000*max(0.,depth-.00005),3000*max(0.,self_depth-.00005),.01*(value-prior)]
    starts=[prior,prior+np.array([.45,0,0]),prior-np.array([.45,0,0])]
    fits=[least_squares(residual,np.clip(v,limits[:,0]+1e-7,limits[:,1]-1e-7),bounds=(limits[:,0],limits[:,1]),max_nfev=100,diff_step=1e-4,ftol=1e-9,xtol=1e-9,gtol=1e-9) for v in starts]
    best=min(fits,key=lambda f:np.linalg.norm(residual(f.x)));gap,g,world,n,depth,self_depth=sample(best.x)
    displacement=world[0]-target;perpendicular=displacement-tangent*(displacement@tangent)
    valid=bool(abs(gap)<.002 and np.linalg.norm(perpendicular)<.004 and n@normal<-.5 and depth<.0005 and self_depth<.001)
    result=q.copy();result[cols]=best.x
    P,A=np.zeros((2,3,model.m.nv));local=model.R.T@(world[0]-model.t)
    mj.mj_jac(model.m,model.d,P,A,local,int(model.m.geom_bodyid[g]))
    gradient=-n@model.R@P[:,dofs]
    evidence=dict(valid=valid,side=side,object_component=model.m.geom(b).name,middle_contact=middle,thumb_gap_m=float(gap),thumb_target_error_m=float(np.linalg.norm(displacement)),thumb_perpendicular_target_error_m=float(np.linalg.norm(perpendicular)),thumb_along_component_error_m=float(displacement@tangent),opposing_normal_dot=float(n@normal),thumb_object_depth_m=depth,thumb_self_depth_m=self_depth,along_component_offset_m=along,physical_thumb_angles=best.x.tolist(),distance_gradient=gradient.tolist(),source_thumb_angles=prior.tolist(),evaluations=sum(f.nfev for f in fits))
    return result,cols,gradient,evidence


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','search','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clips',nargs='+',required=True);a=p.parse_args()
    bundle=json.loads(a.assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    source=json.loads((a.search/'report.json').read_text());assert source['complete'] and source['articulation_kinematics_flushed_before_step']
    root=Path(bundle['grasp_search_geometry']['template_root']);a.output.mkdir(parents=True,exist_ok=False);out=a.output/'templates';out.mkdir()
    reports=[]
    for c in manifest['clips']:
        original=root/c['clip']/'templates.json';old=json.loads(original.read_text());folder=out/c['clip'];folder.mkdir()
        if c['clip'] not in a.clips:(folder/'templates.json').symlink_to(original.resolve());continue
        case,=[v for v in source['cases'] if v['clip']==c['clip']];assert case['retained_fraction']>=.95 and case['hand_geometry_screen_passed']
        path=a.search/case['data'];assert digest(path)==case['data_sha256']
        with np.load(path) as z:
            q=z['qpos'][-1].copy();q[36:]=np.median(z['qpos'][-10:,36:],axis=0);obj=z['object_pose_wxyz'][-1].copy();motor=z['finger_target'].copy();names=z['joint_names'].tolist()
        model=RegisteredModel(refs,c);assert old['source_sha256']==c['reference_sha256'];proposals=[]
        for along in [0.,-.008,.008]:
            fitted=q.copy();parts=[];geometry=[]
            for side in c['active_hands']:
                candidate,cols,gradient,check=fit_thumb(model,fitted,obj,names,side,along);geometry.append(check)
                if check['valid']:fitted=candidate;parts.append((cols,gradient,side))
            print('OPPOSED_THUMB_GEOMETRY',c['clip'],along,geometry,flush=True)
            if not parts:continue
            for force in [8.,16.,24.]:
                commands=motor.copy()
                for cols,gradient,side in parts:
                    bounds=planning_bounds(model,[names[j-7] for j in cols])
                    torque=np.clip(-force*gradient,-3.,3.)
                    commands[cols-36]=np.clip(fitted[cols]+torque/15.,bounds[:,0],bounds[:,1])
                v=copy.deepcopy(old['templates'][0]);v.pop('measured_native_incumbent',None)
                v.update(reference_fingers=fitted[36:].tolist(),motor_reference=commands.tolist(),loaded_contact_hypothesis=dict(method=__doc__,source_data_sha256=digest(path),fitted_thumb_contacts=geometry,applied_thumb_sides=[v[2] for v in parts],proposed_thumb_normal_force_N=force,native_validated=False))
                proposals.append(v)
        if not proposals:
            (folder/'templates.json').symlink_to(original.resolve());reports.append(dict(clip=c['clip'],generated=0,retained=0,reason='No geometrically feasible opposed thumb contact at these fixed measured wrists'))
            continue
        pool=[copy.deepcopy(old['templates'][0])]+proposals[:7]
        for i,v in enumerate(pool):v['index']=i
        old.update(templates=pool,opposed_thumb_augmentation=dict(method=__doc__,source_report_sha256=digest(a.search/'report.json'),source_data_sha256=digest(path),source_templates_sha256=digest(original),native_validated=False))
        (folder/'templates.json').write_text(json.dumps(old,indent=2));reports.append(dict(clip=c['clip'],generated=len(proposals),retained=len(pool)-1))
    bundle['grasp_search_geometry']['template_root']=str(out.resolve());bundle.pop('grasp_validate_incumbent_only',None)
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,clips=reports,method=__doc__),indent=2))


if __name__=='__main__':main()
