"""Propose minimal object-path clearance for a measured successful carry.

Keep source orientation, acquisition prefix, supported endpoint and scene fixed.
Bound position corrections to 3 cm, correction speed to 0.1 m/s and correction
acceleration to 0.75 m/s^2. Source video remains the fidelity prior. This is an
unqualified data proposal requiring grasp retargeting, visual review and fresh
native free-object replay; query margins never change simulation physics.
"""
import argparse,json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import osqp
import mujoco as mj
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest


def geom_bounds(model,data,ids):
    rotation=data.geom_xmat[ids].reshape(-1,3,3)
    center=np.einsum('nij,nj->ni',rotation,model.geom_aabb[ids,:3])+data.geom_xpos[ids]
    half=np.einsum('nij,nj->ni',abs(rotation),model.geom_aabb[ids,3:])
    return center-half,center+half


def broad_phase_pairs(model,data,objects,room,room_bounds=None):
    room_low,room_high=room_bounds if room_bounds is not None else geom_bounds(model,data,room)
    object_low,object_high=geom_bounds(model,data,objects)
    separation=np.maximum(np.maximum(room_low[None]-object_high[:,None],object_low[:,None]-room_high[None]),0.)
    planes=model.geom_type[room]==mj.mjtGeom.mjGEOM_PLANE
    return np.argwhere((np.linalg.norm(separation,axis=-1)<.06)|planes[None])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
    p.add_argument('--anchor-time',type=float,help='Explicit measured safe acquisition when no retained-grasp annotation exists')
    a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());checked=json.loads(a.audit.read_text())
    assert raw['complete'] and checked['complete']
    case,=[c for c in raw['cases'] if c['clip']==a.clip and c['data']==a.case_data]
    assert digest(a.probe/case['data'])==case['data_sha256']==checked['raw_data_sha256']
    assert digest(a.probe/'report.json')==checked['raw_report_sha256']
    handoff_input=None
    if not checked['task_motion_screen_passed']:
        from .refinement_evidence import supported_handoff_input
        with np.load(a.audit.parent/'support_contact_masks.npz') as z:masks={k:z[k].copy() for k in z.files}
        with np.load(a.probe/case['data']) as z:
            np.testing.assert_array_equal(z['time'],masks['time'])
            handoff_input=supported_handoff_input(checked,z['time'],z['object_pose_wxyz'],z['reference_object'],masks)
    bundle=json.loads(Path(raw['assets_path']).read_text());refs=Path(bundle['reference_dir'])
    c=next(c for c in json.loads((refs/'manifest.json').read_text())['clips'] if c['clip']==a.clip)
    assert digest(refs/c['reference'])==c['reference_sha256']==case['reference_sha256']
    model=RegisteredModel(refs,c);clock,Q,O,names=model.load();n=len(clock);size=3*n
    if a.anchor_time is None:anchor=c['retained_native_grasp']['anchor_frame']
    else:
        anchor=int(np.argmin(abs(clock-a.anchor_time)));assert abs(clock[anchor]-a.anchor_time)<1e-7
        with np.load(a.probe/case['data']) as z:
            k=int(np.argmin(abs(z['time']-a.anchor_time)));assert abs(z['time'][k]-a.anchor_time)<1e-6
            force=np.linalg.norm(z['object_robot_force'][k],axis=-1)
            for side in c['active_hands']:assert force[[j for j,b in enumerate(raw['robot_contact_filter_bodies']) if b.startswith(side+'_hand_')]].sum()>.1
            hand=np.array([any(b.startswith(s+'_hand_') or b in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands']) for b in raw['robot_contact_filter_bodies']])
            depth=np.maximum(0.,-z['native_contact_min_separation'][k]);assert depth[hand].max()<=.003 and depth[~hand].max()<=.001
            assert z['object_pose_wxyz'][k,2]-z['object_pose_wxyz'][0,2]>.01
            assert np.linalg.norm(z['object_pose_wxyz'][k,:3]-z['reference_object'][k,:3])<.05
    base_margin=min(.02,float(checked['metrics']['carry_max_object_error_m'])+.002)
    extent=next(v['extent'] for v in bundle['clips'] if v['clip']==a.clip)
    radius=.5*np.linalg.norm(extent)
    angles=(Rotation.from_quat(O[-1,[4,5,6,3]]).inv()*Rotation.from_quat(O[:,[4,5,6,3]])).magnitude()
    position_remaining=np.linalg.norm(O[:,:3]-O[-1,:3],axis=1)
    remaining=np.sqrt(position_remaining**2+(radius*angles)**2)
    # Distinguish unsupported transport from intentional sustained support.
    # Placement can include a short supported slide/rotation before the final
    # pose, so final-pose distance alone is an incorrect hover constraint.
    mask_file=a.audit.parent/'support_contact_masks.npz'
    with np.load(mask_file) as z:stamps=z['time'].copy();support=z['reference_support'].copy()
    with np.load(a.probe/case['data']) as z:
        np.testing.assert_array_equal(stamps,z['time']);height=z['reference_object'][:,2]-z['reference_object'][0,2]
    supported=support&(stamps>clock[anchor])&(height>.5*float(height.max()))
    width=max(1,int(round(.2/np.median(np.diff(stamps)))))
    runs=np.flatnonzero(np.convolve(supported.astype(int),np.ones(width,dtype=int),'valid')==width)
    handoff=float(stamps[runs[0]]) if len(runs) else None
    fade=np.ones(n)
    if handoff is not None:
        u=np.clip((clock-(handoff-.5))/.5,0.,1.);fade=1-u**3*(10+u*(-15+6*u))
    # Preserve the source resting contact (31 micrometers in the measured
    # input) within a 0.1-mm numerical support tolerance. The unsupported
    # carried path retains the full positive tracking-error buffer. Native
    # hand/non-hand qualification limits are unchanged.
    support_tolerance=.0001
    margin=base_margin*fade-support_tolerance*(1-fade);margin[:anchor+1]=0.
    fixed=(np.arange(n)<=anchor)|(remaining<1e-7)
    lower=np.full((n,3),-.03);upper=np.full((n,3),.03);lower[fixed]=0.;upper[fixed]=0.
    I=sp.eye(size,format='csc');D=sp.kron(sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n)),sp.eye(3),format='csc')
    D2=sp.kron(sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n)),sp.eye(3),format='csc')
    H=(I+2*D.T@D+100*D2.T@D2).tocsc()
    linear=sp.vstack([I,D,D2],format='csc');lo=np.r_[lower.ravel(),np.full(3*(n-1),-.1/30),np.full(3*(n-2),-.75/900)];hi=np.r_[upper.ravel(),np.full(3*(n-1),.1/30),np.full(3*(n-2),.75/900)]
    room=np.array([g for g,k in enumerate(model.kinds) if k=='room' and model.enabled(g)])
    objects=np.array(model.object_geoms);assert len(room) and len(objects)
    # Retargeting changes the arms, but the pelvis/legs remain immutable.
    # A room-only query can route a carried crate into a hip even while all
    # tabletop clearances pass. Include those invariant support-body shapes.
    def support_body(g):
        body=model.m.body(model.m.geom_bodyid[g]).name
        return body=='pelvis' or body.startswith('pelvis_') or any(k in body for k in ['hip_','knee_','ankle_'])
    support_body_geoms=np.array([g for g,k in enumerate(model.kinds) if k=='robot' and model.enabled(g) and support_body(g)],dtype=int)
    obstacles=np.r_[room,support_body_geoms]
    body_margin=base_margin*(np.clip((clock-clock[anchor])/.4,0.,1.)**3*(10+np.clip((clock-clock[anchor])/.4,0.,1.)*(-15+6*np.clip((clock-clock[anchor])/.4,0.,1.))))
    model.pose(Q[0],O[0],names,collisions=False);room_bounds=geom_bounds(model.m,model.d,room)
    def query(delta,jac=False):
        rows=[];values=[];worst=0.;smallest=1.;pairs=0;violations=[]
        for i in range(anchor+1,n):
            pose=O[i].copy();pose[:3]+=delta[i];model.pose(Q[i],pose,names,collisions=False)
            # The reconstruction object is a mocap body. MuJoCo suppresses
            # its static/static contacts with the room, even with a margin.
            # Use conservative AABB broad phase plus explicit signed-distance
            # queries, rather than mistaking an empty contact list for clearance.
            body_bounds=geom_bounds(model.m,model.d,support_body_geoms)
            bounds=tuple(np.concatenate([r,b],axis=0) for r,b in zip(room_bounds,body_bounds))
            for aidx,bidx in broad_phase_pairs(model.m,model.d,objects,obstacles,bounds):
                ga,gb=int(objects[aidx]),int(obstacles[bidx]);points=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,ga,gb,1.,points)
                if gap>.06:continue
                requested=margin[i] if bidx<len(room) else body_margin[i]
                smallest=min(smallest,float(gap));worst=max(worst,float(requested-gap));pairs+=1
                if requested-gap>1e-5:
                    violations.append(dict(frame=i,time_s=float(clock[i]),gap_m=float(gap),requested_margin_m=float(requested),deficit_m=float(requested-gap),object_geom=model.m.geom(ga).name,room_geom=model.m.geom(gb).name,obstacle_category='room' if bidx<len(room) else 'fixed_support_body'))
                if not jac:continue
                if abs(gap)>1e-9:gradient=-model.R@((points[3:]-points[:3])/gap)
                else:raise ValueError('Degenerate zero-distance witness requires a nonzero clearance seed')
                row=sp.csc_matrix((gradient,(np.zeros(3,dtype=int),3*i+np.arange(3))),shape=(1,size))
                rows.append(row);values.append(float(requested-gap+gradient@delta[i]))
        A=sp.vstack(rows,format='csc') if rows else sp.csc_matrix((0,size))
        return A,np.array(values),dict(maximum_clearance_violation_m=max(0.,worst),minimum_queried_gap_m=smallest,nearby_object_room_pairs=pairs,worst_deficits=sorted(violations,key=lambda v:v['deficit_m'],reverse=True)[:8])
    delta=np.zeros((n,3));history=[];before=query(delta)[2]
    assert before['nearby_object_room_pairs']>0,'A carried-object room query must inspect actual nearby geometry'
    print('OBJECT_CLEARANCE_INPUT',before,flush=True)
    for iteration in range(12):
        A,b,prior=query(delta,True)
        solver=osqp.OSQP();solver.setup(P=H,q=np.zeros(size),A=sp.vstack([linear,A],format='csc'),l=np.r_[lo,b],u=np.r_[hi,np.full(len(b),np.inf)],verbose=False,eps_abs=1e-8,eps_rel=1e-8,max_iter=30000,polishing=True)
        fit=solver.solve()
        if fit.x is None or fit.info.status_val not in (1,2):
            a.output.mkdir(parents=True,exist_ok=False)
            (a.output/'report.json').write_text(json.dumps(dict(complete=False,diagnostic_complete=True,accepted=False,training_gate_passed=False,proposal_exported=False,solver_status=fit.info.status,before=before,failed_iteration=iteration,query=prior),indent=2))
            raise ValueError(('Object clearance QP failed; diagnostic receipt saved',fit.info.status))
        proposed=fit.x.reshape(n,3);proposed[fixed]=0.;after=query(proposed)[2]
        history.append(dict(iteration=iteration,status=fit.info.status,before=prior,after=after));delta=proposed
        print('OBJECT_CLEARANCE',iteration,after,flush=True)
        if after['maximum_clearance_violation_m']<2e-5:break
    result=O.copy();result[:,:3]+=delta;np.testing.assert_array_equal(result[fixed],O[fixed]);np.testing.assert_array_equal(result[:,3:],O[:,3:])
    a.output.mkdir(parents=True,exist_ok=False);file=a.output/'object_path.npz';np.savez(file,time=clock,object_pose_wxyz=result,original_object_pose_wxyz=O,position_correction_world_m=delta)
    report=dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,clip=a.clip,source_reference_sha256=c['reference_sha256'],source_native_sha256=case['data_sha256'],source_audit_sha256=digest(a.audit),object_path_sha256=digest(file),anchor_frame=anchor,maximum_position_change_m=float(np.linalg.norm(delta,axis=1).max()),maximum_correction_speed_m_s=float(abs(np.diff(delta,axis=0)*30).max()),clearance_margin_m=base_margin,supported_contact_query_tolerance_m=support_tolerance,native_qualification_limits_unchanged=True,position_bound_per_axis_m=.03,source_orientation_prefix_endpoint_and_scene_unchanged=True,before=before,after=after,history=history,requires_retargeted_grasp_and_fresh_native_replay=True)
    report.update(reference_sustained_support_start_s=handoff,support_mask_sha256=digest(mask_file),support_transition_duration_s=.5)
    report['input_supported_handoff']=handoff_input
    report['fixed_support_body_obstacles']=[model.m.geom(g).name for g in support_body_geoms]
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print('OBJECT_PATH_PROPOSAL',a.clip,report['maximum_position_change_m'],flush=True)


if __name__=='__main__':main()
