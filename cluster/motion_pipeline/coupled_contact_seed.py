"""Bounded AnyTO two-body equilibrium solve for a physically realizable contact seed.

This is a prerequisite diagnostic, not a trajectory or an accepted reconstruction.
Full native scene collisions are audited independently after the solve.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from .runtime import upstream, kinematics
from .spec import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('embodiment',type=Path);p.add_argument('contacts',type=Path)
    p.add_argument('reference',type=Path);p.add_argument('source',type=Path)
    p.add_argument('output',type=Path);p.add_argument('--frame',type=int,required=True)
    p.add_argument('--alignment',type=Path,required=True)
    p.add_argument('--audit-state',type=Path,help='Audit an existing saved numerical state without repeating optimization')
    p.add_argument('--contact-regions',action='store_true',help='Solve contact locations within verified native surface patches')
    p.add_argument('--clearance-seed',type=Path,help='Saved numerical initialization for a new hard native-clearance solve; not a promoted motion')
    a=p.parse_args();upstream()
    import casadi as ca
    from anyto.robot import Robot
    from anyto.dynamics import _quat_to_mat_sx
    from anyto.nlp import NLP
    from anyto.collocation import run_ipopt_nlp
    out=a.output.expanduser().resolve();out.mkdir(parents=True,exist_ok=False)
    hpath=a.contacts.expanduser()/'contact_hypothesis.json';h=json.loads(hpath.read_text())
    assert h['grasp']['gravity_feasible'] and len(h['grasp_contacts'])>=3
    e=a.embodiment.expanduser();source=a.source.expanduser()
    robot=Robot(e/'robot_spec.json',symmetrize=False,use_limit_overrides=False)
    obj=Robot(a.contacts.expanduser()/'object_spec.json',symmetrize=False,use_limit_overrides=False)
    # Empty joint lists are indices, not floating arrays, on an unactuated prop.
    obj.iq=obj.iq.astype(int);obj.iv=obj.iv.astype(int)
    native_model=a.contacts.expanduser()/'optimization_scene.xml'
    m=mujoco.MjModel.from_xml_path(str(native_model));d=mujoco.MjData(m)
    assert m.nmocap==0 and m.nq==robot.nq+obj.nq
    reference=a.reference.expanduser();q_native=np.load(reference)['qpos'][a.frame]
    objects=dict(np.load(source/'object_motion.npz'));R=np.asarray(h['registration']['rotation']);t=np.asarray(h['registration']['translation'])
    def registered(q):
        result=q.copy();result[:3]=R@q[:3]+t
        result[3:7]=(Rotation.from_matrix(R)*Rotation.from_quat(q[[4,5,6,3]])).as_quat()
        return result
    qr=registered(q_native)
    qo=registered(np.r_[objects['position'][a.frame],objects['quaternion_wxyz'][a.frame]])
    supports=[]
    for index,foot in enumerate(h['feet']):
        ids=tuple(robot.add_contact_frame(f'sole_{index}_{j}',foot['body'],pt) for j,pt in enumerate(foot['local_points']))
        surface=h['surfaces'][foot['surface']]
        supports.append((ids,foot,surface))
    ra=[];ob=[];normals=[]
    for index,c in enumerate(h['grasp_contacts']):
        ra.append(robot.add_contact_frame(f'finger_{index}',c['body'],c['robot_local_point']))
        ob.append(obj.add_contact_frame(f'grasp_{index}',h['object_body'],c['object_local_point']))
        normals.append(np.asarray(c['patch']['inward_normal'] if a.contact_regions else c['object_local_normal']))
    def cone(q,f):
        rotation=_quat_to_mat_sx(q[3:7]);rows=[]
        for j,n in enumerate(normals):
            tangent=np.cross(n,[0,0,1] if abs(n[2])<.9 else [1,0,0]);tangent/=np.linalg.norm(tangent)
            other=np.cross(n,tangent);force=f[3*j:3*j+3]
            normal=ca.dot(rotation@ca.DM(n),force)
            tangential=[ca.dot(rotation@ca.DM(axis),force) for axis in (tangent,other)]
            # Inscribed diamond cone, matching the verified four-ray grasp LP.
            for s1,s2 in ((1,1),(1,-1),(-1,1),(-1,-1)):
                rows.append(.5*normal+s1*tangential[0]+s2*tangential[1])
            rows.append(normal)
        return ca.vertcat(*rows)
    start=time.monotonic();nlp=NLP()
    rq=nlp.var(robot.nq,1);oq=nlp.var(obj.nq,1)
    foot_force=nlp.var(3*sum(len(x[0]) for x in supports),1)
    hand_force=nlp.var(3*len(ra),1)
    placement=nlp.var(2,1,lb=-.2,ub=.2)
    support_planes={name:ConvexHull(np.asarray(surface['polygon'])[:,:2]).equations for name,surface in h['surfaces'].items()}
    patch_bounds=[c['patch'].get('uv_bounds_m',[[-c['patch'].get('radius_m',.005)]*2,[c['patch'].get('radius_m',.005)]*2]) for c in h['grasp_contacts']]
    patch_vars=nlp.var(2*len(ra),1,lb=np.array([b[0] for b in patch_bounds]).reshape(-1,1),
                       ub=np.array([b[1] for b in patch_bounds]).reshape(-1,1)) if a.contact_regions else None
    nlp.bound(rq[robot.iq],robot.qlo[:,None],robot.qhi[:,None])
    nlp.bound(rq[:3],(qr[:3]-[.2,.2,.3])[:,None],(qr[:3]+[.2,.2,.3])[:,None])
    nlp.bound(oq[:3],(qo[:3]-.1)[:,None],(qo[:3]+.1)[:,None])
    limits=json.loads((e/'required_force_ranges.json').read_text())
    lower=-.95*robot.tau_max;upper=.95*robot.tau_max
    for i,name in enumerate(robot.names):
        if name in limits:
            lower[i]=max(lower[i],limits[name][0]);upper[i]=min(upper[i],limits[name][1])
    def constraints(q,o,ff,hf,placement_xy,uv=None):
        rr,rp,rf=robot.tree.sx_frames_fk(q);orr,orp,of=obj.tree.sx_frames_fk(o)
        rload=ca.SX.zeros(robot.nv);oload=ca.SX.zeros(obj.nv);rows=[];index=0
        for ids,foot,surface in supports:
            normal=ca.DM(surface['normal']);point=ca.DM(surface['point'])
            for fid,target in zip(ids,foot['initial_targets']):
                f=ff[3*index:3*index+3];index+=1
                J=robot.tree.sx_frame_jacobian_lwa(rr,rp,rf[fid],fid)[:3,:]
                rload+=J.T@f
                rows.extend([(ca.dot(normal,rf[fid]-point),-1e-6,1e-6),
                             (rf[fid][:2]-ca.DM(target[:2])-placement_xy,-.002,.002),
                             (ca.DM(support_planes[foot['surface']][:,:2])@rf[fid][:2]+ca.DM(support_planes[foot['surface']][:,2]),-np.inf,1e-7),
                             (ca.vertcat(.5*f[2]-f[0]-f[1],.5*f[2]-f[0]+f[1],.5*f[2]+f[0]-f[1],.5*f[2]+f[0]+f[1],f[2]),0,np.inf)])
        for j,(rid,oid) in enumerate(zip(ra,ob)):
            f=hf[3*j:3*j+3]
            rload-=robot.tree.sx_frame_jacobian_lwa(rr,rp,rf[rid],rid)[:3,:].T@f
            point=of[oid]
            if uv is not None:
                patch=h['grasp_contacts'][j]['patch']
                local=ca.DM(patch['center'])+uv[2*j]*ca.DM(patch['tangent'])+uv[2*j+1]*ca.DM(patch['bitangent'])
                point=o[:3]+_quat_to_mat_sx(o[3:7])@local
            oload+=obj.tree.sx_frame_jacobian_lwa(orr,orp,point,oid)[:3,:].T@f
            rows.append((rf[rid]-point,-1e-5,1e-5))
        rtau=robot.tree.sx_rnea(q,ca.SX.zeros(robot.nv),ca.SX.zeros(robot.nv))-rload
        otau=obj.tree.sx_rnea(o,ca.SX.zeros(obj.nv),ca.SX.zeros(obj.nv))-oload
        rows.extend([(rtau[:6]/(robot.mass*9.81),0,0),(otau/(obj.mass*9.81),0,0),
                     (rtau[robot.iv]/robot.tau_max,lower/robot.tau_max,upper/robot.tau_max),
                     (cone(o,hf),0,np.inf),(ca.sumsqr(q[3:7]),1,1),(ca.sumsqr(o[3:7]),1,1)])
        for side in ('left','right'):
            forces=[hf[3*j:3*j+3] for j,c in enumerate(h['grasp_contacts']) if c['body'].startswith(side)]
            rows.append((sum(ca.sqrt(ca.sumsqr(f)+1e-12) for f in forces),0,50.))
        if uv is not None:
            for j,c in enumerate(h['grasp_contacts']):
                patch=c['patch'];planes=np.asarray(patch['hull_planes'])
                local=ca.DM(patch['center'])+uv[2*j]*ca.DM(patch['tangent'])+uv[2*j+1]*ca.DM(patch['bitangent'])
                rows.append((ca.DM(planes[:,:3])@local+ca.DM(planes[:,3]),-np.inf,1e-7))
        return rows
    nlp.subject_to(constraints,[rq,oq,foot_force,hand_force,placement]+([patch_vars] if patch_vars is not None else []))
    alignment_path=a.alignment.expanduser();alignment=json.loads(alignment_path.read_text())
    registered_view=alignment['registered_view']
    assert np.allclose(registered_view['rigid_transform']['rotation'],R,atol=1e-8)
    assert np.allclose(registered_view['rigid_transform']['translation'],t,atol=1e-8)
    arrays_path=alignment_path.parent/'dense_alignment.npz';evidence=np.load(arrays_path)
    detector=evidence['detector'][a.frame];valid=evidence['valid'][a.frame]
    camera=registered_view['camera'];K=ca.DM(camera['intrinsics'])
    Rc=ca.DM(np.asarray(camera['camera_to_world_rotation']).T);cp=ca.DM(camera['position'])
    names=list(alignment['mapping'].values());image_rows=[]
    for j,name in enumerate(names):
        if valid[j] and robot.tree.exist_frame(name):image_rows.append((robot.tree.get_frame_id(name),detector[j]))
    def objective(q,o,ff,hf):
        _,_,frames=robot.tree.sx_frames_fk(q)
        cost=10*ca.sumsqr(q[:3]-qr[:3])+5*(1-ca.dot(q[3:7],qr[3:7])**2)
        cost+=2*ca.sumsqr(q[robot.iq]-qr[robot.iq])/robot.nj
        cost+=50*ca.sumsqr(o[:3]-qo[:3])+5*(1-ca.dot(o[3:7],qo[3:7])**2)
        for fid,obs in image_rows:
            proj=K@(Rc@(frames[fid]-cp));err=(proj[:2]/proj[2]-ca.DM(obs[:2]))/50.
            cost+=float(np.clip(obs[2],0,1))*2*(ca.sqrt(1+ca.sumsqr(err))-1)/max(len(image_rows),1)
        return cost+1e-5*(ca.sumsqr(ff)+ca.sumsqr(hf))
    nlp.minimize(objective,[rq,oq,foot_force,hand_force])
    # Reject behind-camera solutions explicitly rather than allowing reprojection singularities.
    def depth(q):
        _,_,frames=robot.tree.sx_frames_fk(q)
        return [(ca.vertcat(*[(Rc@(frames[fid]-cp))[2] for fid,_ in image_rows]),.01,np.inf)]
    nlp.subject_to(depth,[rq])
    # Keep the verified relative hand/object geometry in the initial guess.
    # This is not an accepted ancestor body pose or a replacement video prior.
    template_path=a.contacts.expanduser()/'grasp_template.npz'
    template=np.load(template_path);tq=template['qpos'];oa=int(template['object_address'])
    old_object=registered(tq[oa:oa+7]);old_robot=registered(tq[:robot.nq])
    relative=Rotation.from_quat(qo[3:7])*Rotation.from_quat(old_object[3:7]).inv()
    guess_robot=old_robot.copy();guess_robot[:3]=relative.apply(old_robot[:3]-old_object[:3])+qo[:3]
    guess_robot[3:7]=(relative*Rotation.from_quat(old_robot[3:7])).as_quat()
    x0=np.zeros(nlp.nx);x0[rq[:,0]]=guess_robot;x0[oq[:,0]]=qo
    x0[foot_force[2::3,0]]=(robot.mass+obj.mass)*9.81/(foot_force.shape[0]//3)
    clearance=None;axis_var=None
    if a.clearance_seed:
        if not a.contact_regions:raise ValueError('Clearance stage requires the verified surface-region formulation')
        from .native_separation import add_clearance
        saved=dict(np.load(a.clearance_seed.expanduser()))
        # Rejected numerical states may violate quaternion norm constraints.
        # Normalize only the initial guess before native/symbolic comparisons.
        for key in ('robot','object'):
            saved[key]=saved[key].copy();norm=np.linalg.norm(saved[key][3:7,0])
            if not np.isfinite(norm) or norm<1e-8:raise ValueError('Invalid initial quaternion')
            saved[key][3:7,0]/=norm
        for key,indices in (('robot',rq),('object',oq),('foot_force',foot_force),('hand_force',hand_force),('patch_offsets',patch_vars)):
            x0[indices]=saved[key]
        if 'placement_xy' in saved:x0[placement]=saved['placement_xy']
        previous_report=json.loads((a.clearance_seed.expanduser().parent/'report.json').read_text())
        retained_pairs=(previous_report.get('clearance') or {}).get('pairs',[])
        supported_surfaces={f['surface'] for f in h['feet']}
        axis_var,axis_guess,offset_var,offset_guess,clearance_fn,cut_audit,clearance=add_clearance(nlp,robot,obj,m,d,h['registration'],rq,oq,
            saved['robot'][:,0],saved['object'][:,0],{s['geom']:s['normal'] for name,s in h['surfaces'].items() if name in supported_surfaces},retained_pairs,
              (previous_report.get('clearance') or {}).get('next_vertex_cuts',(previous_report.get('clearance') or {}).get('active_vertex_cuts',{})),
              [x['pair'] for x in previous_report.get('native_penetrations',[])] if len(previous_report.get('native_penetrations',[]))<=4 else [])
        x0=np.pad(x0,(0,nlp.nx-len(x0)));x0[axis_var]=axis_guess;x0[offset_var]=offset_guess
    solver_options={'ipopt.max_cpu_time':480.,'ipopt.mu_strategy':'adaptive'}
    receipt=dict(status='compiled',solver_options=solver_options,
        implementation_sha256={str(Path(__file__).name):digest(Path(__file__)),
            'native_separation.py':digest(Path(__file__).with_name('native_separation.py'))},purpose='physical contact seed, not full trajectory',
        source_frame=a.frame,variables=nlp.nx,compile_seconds=time.monotonic()-start,
        initialization=('Saved numerical state with normalized quaternion initial guesses; not an accepted pose or motion' if a.clearance_seed else
            'Verified relative finger/object template, rigidly registered to current object pose; not an accepted motion'),
        object_position_bound_m=.1,root_position_bounds_m=[.2,.2,.3],
        native_actuator_bounds=True,contact_count=len(ra),scene_modified=False,
        contact_regions=a.contact_regions,contact_region_bounds_m=patch_bounds,coherent_stance_translation_bounds_m=[-.2,.2],finite_support_polygons=True,
        clearance=clearance,clearance_seed_sha256=digest(a.clearance_seed.expanduser()) if a.clearance_seed else None,
        dense_image_landmarks=len(image_rows),
        input_sha256={str(x.resolve()):digest(x) for x in [hpath,reference,source/'scene.xml',native_model,source/'object_motion.npz',alignment_path,arrays_path,template_path]},
        accepted=False,trajectory_solved=False,
        limitations=['Static equilibrium only; no full-trajectory dynamics or video fidelity validation.',
                    'All native collisions are independently audited; active-pair constraints do not certify all newly activated pairs.' if clearance else
                    'Scene clearance is independently audited, not enforced in this seed solve.'])
    (out/'report.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
    if a.audit_state:
        saved=np.load(a.audit_state.expanduser());solution=x0.copy()
        for key,indices in (('robot',rq),('object',oq),('foot_force',foot_force),('hand_force',hand_force)):
            solution[indices]=saved[key]
        if 'placement_xy' in saved:solution[placement]=saved['placement_xy']
        if patch_vars is not None:solution[patch_vars]=saved['patch_offsets']
        if axis_var is not None:
            solution[axis_var]=saved['separation_axes'];solution[offset_var]=saved['separation_offsets']
        meta_path=a.audit_state.expanduser().parent/'solver_meta.json'
        original_meta=json.loads(meta_path.read_text()) if meta_path.is_file() else None
        meta=dict(ok=bool(original_meta and original_meta.get('ok')),status='Audited_existing_state',
                  original_solver=original_meta,state_sha256=digest(a.audit_state.expanduser()))
    else:
        solution,meta=run_ipopt_nlp(nlp,x0,tag='contact_seed',max_iter=1500,tol=1e-6,verbose=True,
            ipopt=solver_options)
    (out/'solver_meta.json').write_text(json.dumps(meta))
    result={'robot':solution[rq],'object':solution[oq]}
    np.savez(out/'optimizer_state.npz',**result,placement_xy=solution[placement],foot_force=solution[foot_force],hand_force=solution[hand_force],
             patch_offsets=solution[patch_vars] if patch_vars is not None else np.empty(0),
             separation_axes=solution[axis_var] if axis_var is not None else np.empty(0),
             separation_offsets=solution[offset_var] if axis_var is not None else np.empty(0))
    q=result['robot'][:,0];o=result['object'][:,0]
    labels=[f'{foot["body"]}_{j}_{kind}' for ids,foot,_ in supports for j in range(len(ids)) for kind in ('surface','position_xy','support_polygon','friction')]
    labels += [f'finger_{j}_{c["body"]}' for j,c in enumerate(h['grasp_contacts'])]
    labels += ['robot_base_equilibrium','object_equilibrium','actuator_torque_bounds','finger_friction','robot_quaternion','object_quaternion','left_force_cap','right_force_cap']
    if patch_vars is not None:labels += [f'contact_patch_{j}' for j in range(len(ra))]
    evaluated=constraints(ca.DM(q),ca.DM(o),ca.DM(solution[foot_force]),ca.DM(solution[hand_force]),ca.DM(solution[placement]),
                          ca.DM(solution[patch_vars]) if patch_vars is not None else None)
    assert len(labels)==len(evaluated)
    residuals=[]
    for label,(value,lo,hi) in zip(labels,evaluated):
        value=np.asarray(ca.evalf(value)).ravel()
        violation=np.maximum(np.maximum(np.asarray(lo)-value,value-np.asarray(hi)),0)
        residuals.append(dict(name=label,maximum_violation=float(violation.max(initial=0))))
    from .native_separation import set_native_state
    set_native_state(m,d,robot,q,o,h['registration']);m.opt.disableflags=0
    mujoco.mj_forward(m,d)
    from .runtime import native_collision_pairs
    maximum_fk_error=0.
    for rob,pose in ((robot,q),(obj,o)):
        pose=pose.copy();pose[3:7]/=np.linalg.norm(pose[3:7])
        positions=rob.tree.frame_placements(pose)[3]
        for fid,frame in enumerate(rob.tree.frames):
            bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,frame.name)
            if bid>=0:maximum_fk_error=max(maximum_fk_error,float(np.max(abs(positions[fid]-(R@d.xpos[bid]+t)))))
    assert maximum_fk_error<1e-8,'Native free-object state mapping does not match symbolic FK'
    worst=sorted([dict(pair=[m.geom(int(c.geom1)).name,m.geom(int(c.geom2)).name],gap_m=float(c.dist))
                  for c in d.contact if c.dist< -1e-6],key=lambda x:x['gap_m'])
    receipt.update(status='solver_returned',solver=meta,wall_seconds=time.monotonic()-start,
        native_collision_pair_count=len(native_collision_pairs(m,'pelvis','demo_object')),
        full_free_object_collision_model=True,maximum_native_symbolic_fk_difference_m=maximum_fk_error,
        constraint_residuals=sorted(residuals,key=lambda x:-x['maximum_violation']),
        native_penetrations=worst[:30],maximum_native_penetration_m=max([0.]+[-x['gap_m'] for x in worst]),
        coherent_stance_translation_xy_m=solution[placement][:,0].tolist(),
        root_displacement_m=float(np.linalg.norm(q[:3]-qr[:3])),
        object_displacement_m=float(np.linalg.norm(o[:3]-qo[:3])))
    if axis_var is not None:
        receipt['clearance'].update(cut_audit(q,o,solution[axis_var],solution[offset_var]))
        receipt['minimum_constrained_separation_m']=float(np.asarray(clearance_fn(q,o,solution[axis_var])).min())
        receipt['maximum_separation_axis_norm_error']=float(np.max(abs(np.linalg.norm(solution[axis_var],axis=0)-1)))
    (out/'report.json').write_text(json.dumps(receipt,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x)))
    print('CONTACT_SEED_TERMINAL',json.dumps({k:v for k,v in receipt.items() if k not in ('input_sha256','native_penetrations','native_actuator_bounds')}),flush=True)


if __name__=='__main__':main()
