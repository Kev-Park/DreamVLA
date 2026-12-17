"""Video-grounded, two-body AnyTO trajectory solve with audited native clearance.

Each result is an unreviewed segment candidate. No result is promoted automatically.
The unchanged parent remains outside the declared segment for comparative rendering.
"""
import argparse
import json
import os
from pathlib import Path
import time
import sys
import traceback

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation, Slerp
from scipy.spatial import ConvexHull

from .runtime import upstream
from .spec import digest
from .motion_contacts import build_contact_model
from .native_separation import add_clearance, set_native_state
from .actuator_bounds import apply_native_force_ranges
from .motion_initialization import carry_guess
from .constraint_diagnostics import inspect
from .motion_refinement import load_iteration, constraints_for_sample
from .object_image_goal import add_goal, initial_object_path
from .audit_contact_forces import evaluate as audit_contact_forces


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist() if isinstance(x,np.ndarray) else float(x)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--inspect-state',type=Path,help='Inspect a saved vector without optimizing or exporting a candidate')
    args=parser.parse_args();upstream()
    import casadi as ca
    from anyto.unified.spec import MotionSpec,PhaseSpec,DimensionlessCostCfg,RefTrackGoal,CustomKnotConstraint,BoxGoal,ClearanceSpec
    from anyto.unified.compiler import compile_motion,pack_initial_guess,unpack_motion
    from anyto.collocation import run_ipopt_nlp,sample_coupled_250hz,default_ipopt_opts
    from anyto.math import poly
    spec=json.loads(args.spec.read_text());out=args.output.expanduser();out.mkdir(parents=True,exist_ok=False)
    paths={k:Path(spec[k]).expanduser() for k in ('embodiment','contacts','seed','source','reference','alignment')}
    source=paths['source'];seed=paths['seed'];folder=paths['contacts'];e=paths['embodiment']
    hpath=folder/'contact_hypothesis.json';h=json.loads(hpath.read_text());state=dict(np.load(seed))
    seed_report=json.loads((seed.parent/'report.json').read_text())
    assert seed_report['solver']['ok'] and not seed_report['native_penetrations']
    assert seed_report['clearance']['maximum_omitted_vertex_violation_m']<=1e-7
    first,last=spec['source_frames'];n=spec['intervals'];fps=30.;duration=(last-first)/fps
    assert first<last and n>=2 and spec['contact_mode']=='two_hand_carry'
    report=dict(purpose='Time-coupled motion segment candidate',status='initializing',accepted=False,
        executable=False,trajectory_validated=False,source_frames=[first,last],source_fps=fps,
        process=dict(pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0))),
        pending_gates=['full_clip_coverage','dense_collision','support','grasp','source_video','controller_playback'])
    report['implementation_sha256']={name:digest(Path(__file__).with_name(name)) for name in
        ('solve_contact_motion.py','motion_contacts.py','native_separation.py','actuator_bounds.py','motion_initialization.py',
         'motion_refinement.py','constraint_diagnostics.py','object_image_goal.py','audit_object_evidence.py',
         'audit_contact_forces.py')}
    save(out/'report.json',report);save(out/'resolved_spec.json',spec);started=time.monotonic()
    metadata=(source/'g1_motion.npz').resolve().parent
    render_receipt=source/'retarget_receipt.json'
    if not render_receipt.exists():render_receipt=metadata/'retarget_receipt.json'
    arrays_path=paths['alignment'].parent/'dense_alignment.npz'
    native=folder/'optimization_scene.xml'
    inputs=[args.spec,seed,seed.parent/'report.json',hpath,native,paths['reference'],source/'object_motion.npz',
            source/'g1_motion.npz',source/'scene.xml',render_receipt,paths['alignment'],arrays_path]
    report['input_sha256']={str(p.resolve()):digest(p) for p in inputs}
    if spec.get('object_tracking'):
        tracking=Path(spec['object_tracking']).expanduser()
        report['input_sha256'][str(tracking.resolve())]=digest(tracking)
    save(out/'report.json',report)
    robot,obj,contacts,forces,bodies=build_contact_model(e,folder,state,h)
    native=folder/'optimization_scene.xml';m=mujoco.MjModel.from_xml_path(str(native));d=mujoco.MjData(m)
    R=np.asarray(h['registration']['rotation']);t=np.asarray(h['registration']['translation'])
    def registered(Q):
        result=Q.copy();result[:,:3]=Q[:,:3]@R.T+t
        result[:,3:7]=(Rotation.from_matrix(R)*Rotation.from_quat(Q[:,[4,5,6,3]])).as_quat()
        return result
    reference=dict(np.load(paths['reference']));objects=dict(np.load(source/'object_motion.npz'))
    Qref=registered(reference['qpos']);Oref=registered(np.c_[objects['position'],objects['quaternion_wxyz']])
    assert last<len(Qref) and len(Qref)==len(Oref)
    times=np.arange(len(Qref))/fps;knots=np.linspace(first/fps,last/fps,n+1)
    def interpolate(Q):
        q=np.array([np.interp(knots,times,Q[:,i]) for i in range(Q.shape[1])])
        q[3:7]=Slerp(times,Rotation.from_quat(Q[:,3:7]))(knots).as_quat().T
        return q
    targets={'robot':interpolate(Qref),'object':interpolate(Oref)}
    goals=[]
    for name,r in (('robot',robot),('object',obj)):
        goals.append(RefTrackGoal(name,targets[name],w_pos=10. if name=='robot' else 50.,w_ori=5.,w_joint=2.))
        initial=ca.DM(state[name][:,0])
        goals.append(CustomKnotConstraint(bodies=(name,),at='start',
            fn=lambda q,initial=initial:[(q-initial,-1e-6,1e-6)]))
    goals.append(BoxGoal(body='object',idx=(0,1,2),lo=targets['object'][:3,-1]-.03,
                         hi=targets['object'][:3,-1]+.03,at='end'))
    # Dense source priors replace a generic fixed-posture preference. No
    # symmetry, phase posture template, or airborne tuck/swim objective.
    cost=DimensionlessCostCfg(w_post=0.,w_post_air=0.,w_tuck=0.,w_swim=0.,
        w_sym_q=0.,w_sym_v=0.,w_np=0.,w_np_v=0.,w_hint=0.)
    support_clearances=[];support_planes={}
    for contact,foot in zip(contacts,h['feet']):
        planes=ConvexHull(np.asarray(h['surfaces'][foot['surface']]['polygon'])[:,:2]).equations
        support_planes[contact.name]=planes
        def finite_support(q,ids=contact.frame_ids,planes=planes):
            _,_,positions=robot.tree.sx_frames_fk(q)
            return ca.vertcat(*[-ca.DM(planes[:,:2])@positions[fid][:2]-ca.DM(planes[:,2]) for fid in ids])
        support_clearances.append(ClearanceSpec(bodies=('robot',),fn=finite_support,lb=-1e-7,
            at='all',skip_first=False,skip_start_fixed=False))
    motion=MotionSpec(name=spec['name'],bodies=bodies,cost=cost,phases=(PhaseSpec(
        name='observed_carry',n=n,T=(duration,duration),contacts=tuple(contacts),goals=tuple(goals),clearances=tuple(support_clearances)),))
    compiled=compile_motion(motion);phase=compiled.phases[0];nlp=compiled.nlp
    limits=json.loads((e/'required_force_ranges.json').read_text());apply_native_force_ranges(compiled,'robot',limits)
    groups=[(0,len(nlp.blocks),'AnyTO dynamics, integration, contacts, support and goals')]
    for name in ('robot','object'):
        b=phase['bodies'][name];margin=np.array([.2,.2,.3]) if name=='robot' else np.repeat(.1,3)
        lo=np.minimum(targets[name][:3].min(axis=1),state[name][:3,0])-margin
        hi=np.maximum(targets[name][:3].max(axis=1),state[name][:3,0])+margin
        for key in ('Q','Qm'):nlp.bound(b[key][:3],lo[:,None],hi[:,None])
    guess,initialization=carry_guess(robot,obj,contacts,state,targets,forces,duration)
    previous_cuts=previous_collisions=None
    if spec.get('numerical_iteration'):
        guess,previous_cuts,previous_collisions,initialization=load_iteration(
            spec['numerical_iteration'],report['input_sha256'],[first,last],duration,contacts,spec)
        report['input_sha256'].update(initialization['input_sha256'])
    previous_spec=json.loads((Path(spec['numerical_iteration']).expanduser()/'resolved_spec.json').read_text()) if spec.get('numerical_iteration') else {}
    if spec.get('object_tracking') and not previous_spec.get('object_tracking'):
        camera=json.loads(paths['alignment'].read_text())['registered_view']['camera']
        guide,guide_receipt=initial_object_path(m,camera,tracking,state['object'],targets['object'],first,last)
        guess,ik_receipt=carry_guess(robot,obj,contacts,state,targets,forces,duration,object_guess=guide)
        initialization=dict(method='Source-conditioned object fit and contact-aware pose IK',
                            object_fit=guide_receipt,robot_fit=ik_receipt,
                            constraint_history=initialization if previous_cuts is not None else None)
    save(out/'initialization.json',initialization)
    np.savez(out/'initialization.npz',**{name+'_'+key:value for name,b in guess[0]['bodies'].items() for key,value in b.items()})
    x0=pack_initial_guess(compiled,guess,u_clip=1.)
    alignment=json.loads(paths['alignment'].read_text());arrays_path=paths['alignment'].parent/'dense_alignment.npz'
    evidence=dict(np.load(arrays_path));view=alignment['registered_view']
    assert np.allclose(view['rigid_transform']['rotation'],R,atol=1e-8)
    assert np.allclose(view['rigid_transform']['translation'],t,atol=1e-8)
    camera=view['camera'];K=ca.DM(camera['intrinsics']);Rc=ca.DM(np.asarray(camera['camera_to_world_rotation']).T);cp=ca.DM(camera['position'])
    names=list(alignment['mapping'].values());rb=phase['bodies']['robot'];sb=compiled.body_syms['robot'];dense_rows=0
    for frame in range(first,last+1):
        relative=(frame-first)/(last-first)*n;k=min(int(relative),n-1);fraction=relative-k
        valid=[(robot.tree.get_frame_id(name),evidence['detector'][frame,j]) for j,name in enumerate(names)
               if evidence['valid'][frame,j] and robot.tree.exist_frame(name)]
        if not valid:continue
        dense_rows+=len(valid)
        def image_cost(q,v,a,am,a1,fraction=fraction,valid=valid):
            pose,_,_=poly(q,bodies[0].sv*v,bodies[0].sa*a,bodies[0].sa*am,bodies[0].sa*a1,
                          duration/n,fraction,sb['integ'],floating_base=True)
            _,_,frames=robot.tree.sx_frames_fk(pose);value=0.
            for fid,observed in valid:
                projection=K@(Rc@(frames[fid]-cp));error=(projection[:2]/projection[2]-ca.DM(observed[:2]))/50.
                value+=float(np.clip(observed[2],0,1))*2*(ca.sqrt(1+ca.sumsqr(error))-1)
            return value/(len(valid)*(last-first+1))
        nlp.minimize(image_cost,[rb['Q'][:,k:k+1],rb['Vs'][:,k:k+1],rb['As'][:,k:k+1],rb['Ams'][:,k:k+1],rb['As'][:,k+1:k+2]])
    # Constraint generation stays smooth; all omitted vertices and all native
    # contacts are audited independently. A converged relaxation is not accepted.
    if spec.get('object_tracking'):
        report['object_image_evidence']=add_goal(nlp,compiled,bodies[1],m,camera,tracking,first,last,fps,n)
    supported={f['surface'] for f in h['feet']}
    surfaces={s['geom']:s['normal'] for name,s in h['surfaces'].items() if name in supported}
    clearance=[]
    groups.append((groups[-1][1],len(nlp.blocks),'dense source evidence'))
    for key,count in (('Q',n+1),('Qm',n)):
        for j in range(count):
            block_start=len(nlp.blocks)
            rq=phase['bodies']['robot'][key][:,j:j+1];oq=phase['bodies']['object'][key][:,j:j+1]
            coverage={} if previous_cuts is None else constraints_for_sample(previous_cuts,previous_collisions,
                key,j,first/fps+(j+(0.5 if key=='Qm' else 0))*duration/n,duration/n/2)
            result=add_clearance(nlp,robot,obj,m,d,h['registration'],rq,oq,x0[rq][:,0],x0[oq][:,0],surfaces,compact_full_support=True,**coverage)
            axis,axis0,offset,offset0,gap,audit,details=result
            x0=np.pad(x0,(0,nlp.nx-len(x0)));x0[axis]=axis0;x0[offset]=offset0
            clearance.append(dict(key=key,index=j,rq=rq,oq=oq,axis=axis,offset=offset,gap=gap,audit=audit,details=details))
            groups.append((block_start,len(nlp.blocks),f'native clearance {key} {j}'))
            print('CLEARANCE_COMPILED',key,j,nlp.nx,flush=True)
    report.update(status='compiled',variables=nlp.nx,
        dense_image_landmarks=dense_rows,compile_seconds=time.monotonic()-started,
        initialization=initialization,
        scene_geometry_unchanged=True,object_path_optimized=True,
        static_seed_sha256=digest(seed),contact_mode=spec['contact_mode'],knots=n+1,
        solver_options={'ipopt.mu_strategy':'adaptive','ipopt.max_cpu_time':480.})
    save(out/'report.json',report)
    save(out/'initial_constraint_diagnostics.json',inspect(nlp,x0,groups))
    if args.inspect_state is not None:
        state_path=args.inspect_state.expanduser()
        saved=np.load(state_path)['x']
        save(out/'saved_constraint_diagnostics.json',inspect(nlp,saved,groups))
        report.update(status='inspection_complete',inspected_state_sha256=digest(state_path),
                      motion_generated=False,solver_run=False)
        save(out/'report.json',report)
        return
    setup_started=time.monotonic()
    solver_options=default_ipopt_opts(max_iter=1500,tol=1e-6,verbose=True,extra=report['solver_options'])
    solver_options['record_time']=True
    solver=nlp.solver(solver_options)
    setup_seconds=time.monotonic()-setup_started
    print('SOLVER_SETUP_SECONDS',setup_seconds,flush=True)
    x,meta=run_ipopt_nlp(nlp,x0,tag=spec['name'],max_iter=1500,tol=1e-6,verbose=True,
                         ipopt=report['solver_options'],solver=solver)
    meta['setup_s']=setup_seconds;meta['wall_s']+=setup_seconds
    save(out/'solver_timing.json',{k:v for k,v in solver.stats().items() if k.startswith(('t_','n_call_'))})
    save(out/'final_constraint_diagnostics.json',inspect(nlp,x,groups))
    np.savez(out/'optimizer_state.npz',x=x);save(out/'solver_meta.json',meta)
    solution=unpack_motion(compiled,x);item=solution[0];flat=dict(T=item['T'],name=item['name'])
    body_specs=[];force_specs=[]
    for name,r in (('robot',robot),('object',obj)):
        for key in ('Q','V','A','Am'):flat[key+name]=item['bodies'][name][key]
        body_specs.append((name,r.tree,'Q'+name,'V'+name,'A'+name,'Am'+name,False))
    for name,contact in item['contacts'].items():
        flat['F'+name]=contact['F'];flat['Fm'+name]=contact['Fm']
        force_specs.append(('F'+name,'F'+name,'Fm'+name,contact['F'].shape[0]))
    dense=sample_coupled_250hz([flat],body_specs,dt=1/120.,force_specs=force_specs)
    np.savez(out/'dense_motion.npz',**{k:v for k,v in dense.items() if isinstance(v,np.ndarray)})
    force_audit=audit_contact_forces(robot,obj,contacts,dense)
    save(out/'contact_force_audit.json',force_audit)
    np.savez(out/'collocation.npz',**{k:v for k,v in flat.items() if isinstance(v,np.ndarray)})
    cut_reports=[]
    for row in clearance:
        q=x[row['rq']][:,0];o=x[row['oq']][:,0];axes=x[row['axis']];offsets=x[row['offset']]
        cut_reports.append(dict(key=row['key'],index=row['index'],**row['details'],
            **row['audit'](q,o,axes,offsets),minimum_full_support_gap_m=float(np.asarray(row['gap'](q,o,axes)).min())))
    save(out/'clearance_audit.json',cut_reports)
    m.opt.disableflags=0;collisions=[];maximum=0.;max_grasp=0.;foot_history={};foot_plane=0.;foot_polygon=0.
    for i,(q,o) in enumerate(zip(dense['Qrobot'],dense['Qobject'])):
        set_native_state(m,d,robot,q,o,h['registration']);mujoco.mj_forward(m,d)
        bad=[dict(pair=[m.geom(int(c.geom1)).name,m.geom(int(c.geom2)).name],gap_m=float(c.dist)) for c in d.contact if c.dist < -1e-6]
        if bad:
            maximum=max(maximum,max(-c['gap_m'] for c in bad));collisions.append(dict(source_time_s=first/fps+float(dense['t'][i]),contacts=bad))
        rp=robot.tree.frame_placements(q)[3];op=obj.tree.frame_placements(o)[3]
        for contact in contacts:
            if contact.kind=='coupled':
                max_grasp=max(max_grasp,max(float(np.linalg.norm(rp[fa]-op[fb])) for fa,fb in zip(contact.frame_ids,contact.frame_ids_b)))
            else:
                points=np.array([rp[fid] for fid in contact.frame_ids]);foot_history.setdefault(contact.name,[]).append(points)
                foot_plane=max(foot_plane,float(np.max(abs((points-np.array(contact.plane_point))@np.array(contact.plane_normal)))))
                planes=support_planes[contact.name]
                foot_polygon=max(foot_polygon,float((points[:,:2]@planes[:,:2].T+planes[:,2]).max()))
    dynamics={}
    for name,r in (('robot',robot),('object',obj)):
        inv,names_f=compiled.inv_dyn_fns[0][name]
        tau=np.asarray(inv.map(len(dense['t']))(dense['Q'+name].T,dense['V'+name].T,dense['A'+name].T,*[dense['F'+f].T for f in names_f]))
        dynamics[name]=dict(maximum_base_force_residual_N=float(abs(tau[:3]).max()),maximum_base_torque_residual_Nm=float(abs(tau[3:6]).max()))
        if r.nj:
            lo=-.95*r.tau_max;hi=.95*r.tau_max
            for j,name_j in enumerate(r.names):
                if name_j in limits:lo[j]=max(lo[j],limits[name_j][0]);hi[j]=min(hi[j],limits[name_j][1])
            dynamics[name]['maximum_effort_bound_violation_Nm']=float(np.maximum(np.maximum(lo[:,None]-tau[r.iv],tau[r.iv]-hi[:,None]),0).max())
    # Save a full-length review candidate, explicitly retaining the rejected
    # parent outside this segment. Boundary discontinuities are measured below.
    parent=dict(np.load(source/'g1_motion.npz'));candidate=parent['qpos'].copy();candidate_objects={k:v.copy() for k,v in objects.items()}
    def native_pose(Q):
        result=Q.copy();result[:,:3]=(Q[:,:3]-t)@R
        result[:,3:7]=(Rotation.from_matrix(R.T)*Rotation.from_quat(Q[:,3:7])).as_quat()[:,[3,0,1,2]]
        return result
    sampled=sample_coupled_250hz([flat],body_specs,dt=1/fps)
    pixel_errors=[]
    for frame,q in zip(range(first,last+1),sampled['Qrobot']):
        positions=robot.tree.frame_placements(q)[3]
        for j,name in enumerate(names):
            if not evidence['valid'][frame,j] or not robot.tree.exist_frame(name):continue
            projection=np.asarray(K)@(np.asarray(Rc)@(positions[robot.tree.get_frame_id(name)]-np.asarray(cp).ravel()))
            if projection[2]<=0:raise ValueError('Projected robot landmark behind source camera')
            pixel_errors.append(float(np.linalg.norm(projection[:2]/projection[2]-evidence['detector'][frame,j,:2])))
    candidate[first:last+1]=native_pose(sampled['Qrobot']);onative=native_pose(sampled['Qobject'])
    candidate_objects['position'][first:last+1]=onative[:,:3];candidate_objects['quaternion_wxyz'][first:last+1]=onative[:,3:7]
    parent.update(qpos=candidate,root_translation=candidate[:,:3],root_quaternion_wxyz=candidate[:,3:7],joint_positions=candidate[:,7:]);parent.pop('body_positions',None)
    np.savez(out/'g1_motion.npz',**parent);np.savez(out/'object_motion.npz',**candidate_objects)
    metadata=(source/'g1_motion.npz').resolve().parent
    for name in ('scene.xml','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','environment','contact_targets.json'):
        origin=source/name if (source/name).exists() else metadata/name
        if origin.exists():(out/name).symlink_to(origin.resolve(),target_is_directory=origin.is_dir())
    boundaries=[]
    for a,b in ((first-1,first),(last,last+1)):
        if a>=0 and b<len(candidate):boundaries.append(dict(frames=[a,b],root_translation_jump_m=float(np.linalg.norm(candidate[b,:3]-candidate[a,:3])),
            maximum_joint_jump_rad=float(abs(candidate[b,7:]-candidate[a,7:]).max()),object_translation_jump_m=float(np.linalg.norm(candidate_objects['position'][b]-candidate_objects['position'][a]))))
    report.update(status='solver_returned',solver=meta,wall_seconds=time.monotonic()-started,
        metrics=dict(maximum_penetration_m=maximum,collision_samples_failed=len(collisions),sampling_hz=120.,samples=len(dense['t']),
            maximum_grasp_point_gap_m=max_grasp,maximum_support_plane_error_m=foot_plane,
            maximum_support_polygon_violation_m=foot_polygon,
            maximum_joint_limit_violation_rad=float(np.maximum(np.maximum(robot.qlo[None,:]-dense['Qrobot'][:,robot.iq],dense['Qrobot'][:,robot.iq]-robot.qhi[None,:]),0).max()),
            maximum_foot_displacement_m=max(float(np.linalg.norm(np.array(v)-v[0],axis=2).max()) for v in foot_history.values()),
            maximum_joint_speed_rad_s=float(abs(dense['Vrobot'][:,robot.iv]).max()),maximum_joint_acceleration_rad_s2=float(abs(dense['Arobot'][:,robot.iv]).max()),
            maximum_omitted_vertex_violation_m=max(c['maximum_omitted_vertex_violation_m'] for c in cut_reports)),
        dynamics=dynamics,contact_force_audit=force_audit,boundary_discontinuities=boundaries,
        source_alignment=dict(landmark_count=len(pixel_errors),mean_pixel_error=float(np.mean(pixel_errors)),
            p95_pixel_error=float(np.percentile(pixel_errors,95)),maximum_pixel_error=float(max(pixel_errors)),
            provenance='Existing detector landmarks with valid masks; not robot ground truth',
            maximum_object_reference_deviation_m=float(np.linalg.norm(sampled['Qobject'][:,:3]-Oref[first:last+1,:3],axis=1).max())),
        limitations=['Only declared carry segment optimized; parent outside segment is unaccepted.',
            '120Hz collision sampling is not a continuous-time certificate.','Source/alternate videos and full-clip solve remain required.'])
    save(out/'collision_report.json',collisions);save(out/'report.json',report)
    save(out/'motion_adaptation_receipt.json',dict(candidate_only=True,accepted=False,source=str(source),backend='AnyTO MotionSpec coupled dynamics',
        output_motion_sha256=digest(out/'g1_motion.npz'),output_object_sha256=digest(out/'object_motion.npz'),
        source_frames=[first,last],scene_geometry_unchanged=True,object_motion_unchanged=False,root_unchanged=False,input_sha256=report['input_sha256']))
    for path,expected in report['input_sha256'].items():assert digest(Path(path))==expected,'Input changed during solve'
    print('MOTION_TERMINAL',json.dumps({k:v for k,v in report.items() if k!='input_sha256'}),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if len(sys.argv)>=3:
            receipt=Path(sys.argv[2]).expanduser()/'report.json'
            if receipt.is_file():
                result=json.loads(receipt.read_text())
                result.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
                save(receipt,result)
        raise
