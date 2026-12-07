"""Pose-driven surface correction with IPC barrier and continuous collision checks.

Original skeletal parameters remain the source of motion; the saved displacement
is a cache of this reproducible surface solve. Sequence mode warm-starts each
frame from the previous collision-free surface. Static boxes and conservative object solids participate in this single-frame
solve. Independent analytic scene/contact checks remain required; these outputs are never promoted automatically.
No posed boolean union or removal of intersecting limbs is performed.
"""
import argparse,json,os,sys,faulthandler,shutil
from pathlib import Path
import numpy as np
import torch
import ipctk
import mujoco
from scipy.sparse import coo_matrix,diags,eye,kron
from scipy.sparse.linalg import spsolve,cg,factorized,LinearOperator
from demo_human_surface import load_surface
from repair_demo_rest_surface import intersections
from demo_ground_clearance import ground_height
from demo_static_scene_mesh import static_box_surface,held_object_surface

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,default=0);p.add_argument('--sequence',action='store_true');p.add_argument('--initial-correction',type=Path);p.add_argument('--initial-pose-source',type=Path);p.add_argument('--resume-sequence',type=Path);a=p.parse_args()
if a.sequence or a.resume_sequence:raise ValueError('Fixed-object contact correction is single-frame only')
if a.initial_pose_source and (not a.initial_correction or a.sequence):raise ValueError('Alternate-pose initialization requires a correction and a single-frame solve')
resume=np.load(a.resume_sequence) if a.resume_sequence else None
if resume is not None:
    if not a.sequence or a.initial_correction:raise ValueError('Resume requires sequence mode and excludes initial correction')
    if not np.array_equal(resume['frames'],np.arange(len(resume['frames']))) or not len(resume['frames']):raise ValueError('Resume must be a contiguous prefix from frame zero')
    if not np.isfinite(resume['offsets']).all() or np.linalg.norm(resume['offsets'],axis=-1).max()>.02:raise ValueError('Invalid resume deformation')
    a.frame=int(resume['frames'][-1])
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,dst/'surface_fit_source.py')
ipctk.set_num_threads(len(os.sched_getaffinity(0)))
faulthandler.dump_traceback_later(120,repeat=True)
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);h=np.load(src/'human_parameters.npz')
if not 0 <= a.frame < len(h['incam_body_pose']):raise ValueError('Frame outside source motion')
params={k:torch.tensor(h['incam_'+k][a.frame:a.frame+1]) for k in ['body_pose','betas','global_orient','transl']}
other=torch.tensor(h['incam_other_pose'][a.frame:a.frame+1]) if 'incam_other_pose' in h else model.other_default_pose[None].clone()
body=params['body_pose'].clone()
def target(alpha):
    model.other_default_pose=other*alpha
    values=dict(params);values['body_pose']=body*alpha
    with torch.no_grad():return model(**values).numpy()[0].astype(np.float64)
x=target(0);faces=np.asarray(model.faces,dtype=np.int32)
if resume is not None:
    if not np.array_equal(resume['faces'],faces):raise ValueError('Resume topology mismatch')
    x=target(1.)+resume['offsets'][-1]
if a.initial_correction:
    initial=np.load(a.initial_correction);goal=target(1.)
    if a.initial_pose_source:
        previous_source=a.initial_pose_source.resolve();previous_h=np.load(previous_source/'human_parameters.npz')
        old_meta=json.loads((previous_source/'retarget_receipt.json').read_text());new_meta=json.loads((src/'retarget_receipt.json').read_text())
        for key in ['camera_to_robotworld_rotation','human_to_robot_scale','camera_position']:
            if not np.array_equal(old_meta[key],new_meta[key]):raise ValueError('Alternate pose uses another world transform')
        if int(initial['source_frame'])!=a.frame:raise ValueError('Alternate initialization frame mismatch')
        model.other_default_pose=torch.tensor(previous_h['incam_other_pose'][a.frame:a.frame+1])
        with torch.no_grad():goal=model(**{k:torch.tensor(previous_h['incam_'+k][a.frame:a.frame+1]) for k in params}).numpy()[0].astype(np.float64)
        model.other_default_pose=other
    if not np.array_equal(initial['faces'],faces) or not np.allclose(goal,initial['reference_vertices'],atol=1e-6,rtol=0):raise ValueError('Initial correction does not match the exact source pose and surface')
    x=goal+initial['offset']
floor=None
if (src/'scene.xml').exists() and (src/'retarget_receipt.json').exists():
    scene=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));scene_data=mujoco.MjData(scene);mujoco.mj_kinematics(scene,scene_data)
    floor=ground_height(scene,scene_data)
    meta=json.loads((src/'retarget_receipt.json').read_text());floor_normal=np.array(meta['camera_to_robotworld_rotation'])[2]*meta['human_to_robot_scale'];floor_origin=float(meta['camera_position'][2]);floor_clearance=.0002
    # Translation preserves the collision-free canonical surface while placing
    # its initial lowest vertex above the actual scene floor.
    lift=max(0.,floor+floor_clearance-float(np.min(x@floor_normal+floor_origin)))
    x+=lift*floor_normal/np.dot(floor_normal,floor_normal)
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
objects=np.load(src/'object_motion.npz');scene_data.mocap_pos[0]=objects['position'][a.frame];scene_data.mocap_quat[0]=objects['quaternion_wxyz'][a.frame];mujoco.mj_kinematics(scene,scene_data)
sv,sf,snames=static_box_surface(scene,scene_data,meta,np.stack([x,target(1.)]))
ov,of,onames=held_object_surface(scene,scene_data,meta);static_vertices=np.vstack([sv,ov]);static_faces=np.vstack([sf,of+len(sv)])
count=len(x);full=lambda v:np.vstack([v,static_vertices])
all_faces=np.vstack([faces,static_faces+count]).astype(np.int32);all_edges=np.unique(np.sort(np.concatenate([all_faces[:,[0,1]],all_faces[:,[1,2]],all_faces[:,[2,0]]]),axis=1),axis=0)
mesh=ipctk.CollisionMesh(full(x),all_edges,all_faces);mesh.can_collide=ipctk.make_static_obstacle_filter(count)
(dst/'obstacle_receipt.json').write_text(json.dumps(dict(fixed_frame=a.frame,static_boxes=snames,object_geoms=onames,cylinder_approximation='128-sided circumscribed; 1 micrometer padding',independent_analytic_audit_required=True),indent=2))
if ipctk.has_intersections(mesh,full(x)):raise RuntimeError('Initial canonical shape intersects; refusing unsafe IPC initialization')
adj=coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(x),len(x))).tocsr()
lap=diags(np.asarray(adj.sum(1)).ravel())-adj
quadratic=kron(eye(len(x))+2*lap,eye(3),format='csc')
solve_quadratic=factorized(quadratic)
preconditioner=LinearOperator(quadratic.shape,matvec=solve_quadratic,dtype=np.float64)
barrier=ipctk.BarrierPotential(.001,1e8)
# Tight-Inclusion supports conservative early termination. The default ten
# million refinements stalls on nearly degenerate contacts in these meshes.
# Keep geometric tolerance and conservative rescaling unchanged.
# https://github.com/Continuous-Collision-Detection/Tight-Inclusion
ccd=ipctk.TightInclusionCCD(tolerance=1e-6,max_iterations=100000,conservative_rescaling=.8)
history=[]

def collision_free_fraction(current,step):
    # Retry a shorter proposed displacement when CCD cannot resolve a
    # near-degenerate query. Every accepted segment still passes CCD.
    for attempt in range(9):
        scale=2.**-attempt
        try:return scale*float(ipctk.compute_collision_free_stepsize(mesh,full(current),full(current+step*scale),narrow_phase_ccd=ccd))
        except RuntimeError:
            if attempt==8:raise
def contacts(v):
    c=ipctk.NormalCollisions();c.build(mesh,full(v),.001);return c
def energy(v,goal,c):
    delta=(v-goal).ravel();return .5*delta@(quadratic@delta)+barrier(c,mesh,full(v))
stages=[(a.frame,float(alpha)) for alpha in np.linspace(0,1,21)[1:]]
if a.initial_correction:stages=[(a.frame,1.)]
if resume is not None:stages=[]
if a.sequence:stages += [(frame,1.) for frame in range(a.frame+1,len(h['incam_body_pose']))]
stages=[(frame,alpha,part) for frame,alpha in stages for part in ([.25,.5,.75,1.] if a.sequence and frame>a.frame else [1.])]
if a.initial_pose_source:stages=[(a.frame,1.,float(part)) for part in np.linspace(.1,1.,10)]
saved_frames=list(map(int,resume['frames'])) if resume is not None else []
offsets=list(resume['offsets']) if resume is not None else []
frame_checks=[];previous_goal=target(1.) if resume is not None else None;active_frame=None
if a.initial_pose_source:previous_goal=initial['reference_vertices'].astype(np.float64)
for stage,(frame,alpha,transition) in enumerate(stages,1):
    params={k:torch.tensor(h['incam_'+k][frame:frame+1]) for k in ['body_pose','betas','global_orient','transl']}
    body=params['body_pose'].clone()
    if 'incam_other_pose' in h:other=torch.tensor(h['incam_other_pose'][frame:frame+1])
    endpoint_goal=target(float(alpha))
    if active_frame!=frame:
        transition_origin=previous_goal.copy() if previous_goal is not None else endpoint_goal.copy()
        active_frame=frame
    goal=transition_origin*(1-transition)+endpoint_goal*transition
    for iteration in range(120):
        c=contacts(x);delta=(x-goal).ravel()
        gradient=quadratic@delta+barrier.gradient(c,mesh,full(x))[:count*3]
        hessian=quadratic+barrier.hessian(c,mesh,full(x),ipctk.PSDProjectionMethod.CLAMP)[:count*3,:count*3]
        # The fixed smoothness matrix is factored once. Reuse it as an SPD
        # preconditioner instead of repeatedly factoring a large contact
        # Hessian. Verify the actual linear residual and retain direct solve
        # as a fallback; all line-search and collision gates remain unchanged.
        direction,status=cg(hessian,-gradient,M=preconditioner,rtol=1e-8,atol=1e-10,maxiter=300)
        linear_error=np.linalg.norm(hessian@direction+gradient)/max(1.,np.linalg.norm(gradient))
        if status!=0 or not np.isfinite(direction).all() or linear_error>1e-7:
            direction=spsolve(hessian,-gradient)
        step=direction.reshape(-1,3)
        if not np.isfinite(step).all():raise RuntimeError('Nonfinite IPC step')
        if floor is not None:
            # Project only the proposed normal displacement. Both endpoints of
            # the CCD segment then remain in the floor's admissible halfspace.
            missing=np.maximum(floor+floor_clearance-((x+step)@floor_normal+floor_origin),0.)
            step+=missing[:,None]*floor_normal[None]/np.dot(floor_normal,floor_normal)
        fraction=collision_free_fraction(x,step)
        fraction=min(1.,fraction*.99)
        before=energy(x,goal,c)
        for backtrack in range(24):
            trial=x+step*fraction;tc=contacts(trial)
            if energy(trial,goal,tc)<=before+1e-12:break
            fraction*=.5
        else:
            # Projected Newton need not be a descent direction at an active
            # floor constraint. Fall back to Euclidean projected gradient,
            # retaining the same IPC and floor checks instead of accepting an
            # energy-increasing or penetrating step.
            step=-gradient.reshape(-1,3)/max(1.,float(np.max(np.abs(hessian.diagonal()))))
            if floor is not None:
                missing=np.maximum(floor+floor_clearance-((x+step)@floor_normal+floor_origin),0.)
                step+=missing[:,None]*floor_normal[None]/np.dot(floor_normal,floor_normal)
            fraction=min(1.,collision_free_fraction(x,step)*.99)
            for backtrack in range(30):
                trial=x+step*fraction;tc=contacts(trial)
                if energy(trial,goal,tc)<=before+1e-12:break
                fraction*=.5
            else:raise RuntimeError('IPC projected-gradient line search failed')
        x=trial
        if np.linalg.norm(step*fraction,axis=1).max()<1e-5:break
    bad=bool(ipctk.has_intersections(mesh,full(x)))
    row=dict(stage=stage,frame=frame,alpha=float(alpha),iterations=iteration+1,intersections=bad,max_target_error_m=float(np.linalg.norm(x-goal,axis=1).max()),mean_target_error_m=float(np.linalg.norm(x-goal,axis=1).mean()))
    row['floor_penetration_m']=max(0.,float(floor-np.min(x@floor_normal+floor_origin))) if floor is not None else None
    history.append(row);print(json.dumps(row),flush=True)
    np.savez(dst/'surface_progress.npz',positions=x,stage=stage)
    if bad:raise RuntimeError('Independent IPC intersection check failed')
    row['transition_fraction']=transition
    if transition==1.:previous_goal=endpoint_goal.copy()
    if alpha==1. and transition==1.:
        if row['max_target_error_m']>.02:
            (dst/'repair_failure.json').write_text(json.dumps(dict(reason='Surface correction exceeds 2 cm candidate deformation budget',**row),indent=2))
            raise RuntimeError('Refit skeleton instead of accepting excessive skin deformation')
        pairs=intersections(x,faces)
        if len(pairs):raise RuntimeError('Independent triangle crossing audit failed')
        saved_frames.append(frame);offsets.append((x-goal).astype(np.float32));frame_checks.append(row)
        np.savez(dst/'surface_sequence_progress.npz',frames=np.array(saved_frames),offsets=np.array(offsets),faces=faces)
        (dst/'sequence_progress.json').write_text(json.dumps(dict(completed_frames=saved_frames,latest=row,scene_collision_checked=False),indent=2))
final=target(1);pairs=intersections(x,faces)
np.savez(dst/'surface_corrective.npz',offset=x-final,reference_vertices=final,faces=faces,source_frame=frame)
receipt=dict(candidate_only=True,source=str(src),source_frame=a.frame,frames_checked=len(saved_frames),frames=saved_frames,ipc_intersections=bool(ipctk.has_intersections(mesh,full(x))),independent_triangle_crossings=len(pairs),scene_collision_checked=False,original_pose_parameters_preserved=True,history=history)
(dst/'ipc_surface_audit.json').write_text(json.dumps(receipt,indent=2));print('IPC_SURFACE_COMPLETE',flush=True)
