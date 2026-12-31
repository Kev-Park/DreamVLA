"""Find a coherent XY stance proposal after attributed arm/body obstruction.

Keep world object/scene/grasp targets fixed. A coherent XY initial placement
and bounded foot spacing are proposed; feet then remain planted. Whole-body IK and exact
geometry guide the proposal only; full trajectory and native pickup checks are
mandatory. No motion references or qualification are exported here.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .reference_diagnostics import RegisteredModel, digest
from .supported_carry_clearance import SupportedCarryProblem


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['assets','worker','checkpoint','output']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--seed-proposal',type=Path,help='Reconstruct and attribute a previously tested initial-stance basin')
    p.add_argument('--witness-fit',type=Path,help='Completed failed full-motion fit supplying additional temporal collision witnesses')
    a=p.parse_args()
    receipt=json.loads(a.checkpoint.with_suffix('.json').read_text())
    c=copy.deepcopy(receipt['reference_metadata'])
    refs=Path(json.loads(a.assets.read_text())['reference_dir'])
    authoritative=next(v for v in json.loads((refs/'manifest.json').read_text())['clips'] if v['clip']==c['clip'])
    np.testing.assert_equal(c['capture_inputs'],authoritative['capture_inputs'])
    for key in ['planning_joint_adjacency','native_cooked_hand_collision']:
        if key in authoritative:c[key]=copy.deepcopy(authoritative[key])
    model=RegisteredModel(refs,c);clock,_,objects,names=model.load()
    with np.load(a.worker/'states'/(c['clip']+'_candidate.npz')) as z:parent=z['qpos'].copy()
    with np.load(c['grasp_motion_targets']['path']) as z:parent[:,36:]=z['finger_physical_target']
    with np.load(a.checkpoint) as z:state=z['qpos'].copy();np.testing.assert_array_equal(clock,z['time'])
    checksum=digest(a.checkpoint);assert checksum==receipt['state_sha256']
    P=SupportedCarryProblem(model,parent,objects,names,1,None,a.output.parent,parent.copy())
    # A feasibility diagnostic must distinguish a physical obstruction from
    # an arbitrary narrow retarget-pelvis box. Feet, wrists and native joints
    # still constrain the posture; this larger proposal envelope is never
    # silently inherited by the full trajectory fitter.
    P.low[:,:3]=parent[:,:3]-.20
    P.high[:,:3]=parent[:,:3]+.20
    P.add_collisions(state);P.bad_intervals(state)
    severe=sorted(P.actionable_bad,key=P.actionable_bad.get,reverse=True)
    selected=[]
    for i in severe:
        if all(abs(i-j)>12 for j in selected):selected.append(i)
        if len(selected)>=5:break
    arrival=c['grasp_motion_targets'];metadata=json.loads(Path(arrival['metadata']).read_text())
    selected=sorted(set(selected+[metadata['wrist_arrival_frame'], metadata['grasp_frame']]))
    witness=None
    if a.witness_fit:
        failed=json.loads((a.witness_fit/'report.json').read_text());assert failed['complete']
        assert failed['supported_grasp_fit']['source_worker_report_sha256']==digest(a.worker/'report.json')
        with np.load(a.witness_fit/'states'/(c['clip']+'_candidate.npz')) as z:
            np.testing.assert_array_equal(clock,z['time']);np.testing.assert_array_equal(objects,z['object_pose_wxyz']);extra=z['qpos'].copy()
        P.add_collisions(extra);P.bad_intervals(extra)
        added=[]
        for i in sorted(P.actionable_bad,key=P.actionable_bad.get,reverse=True):
            if all(abs(i-j)>3 for j in added):added.append(i)
            if len(added)>=8:break
        selected=sorted(set(selected+added));witness=dict(report_sha256=digest(a.witness_fit/'report.json'),frames=added)
    selected=[i for i in selected if 0<i<len(state)-1]
    n=len(selected);k=P.k;assert n and P.actionable_depth>.001
    # Use all discovered collision pairs at all sampled poses. New contacts
    # remain discoverable by the subsequent independent full-scene audit.
    pairs=sorted(P.pairs)
    targets=[]
    for i in selected:
        target=dict(P.anchor)
        if P.requires_grasp_frame(i):target.update(P.source_wrists(i,0.))
        targets.append(target)
    feet=sorted(P.anchor);assert len(feet)==2
    shared=6  # root XY plus one XY initial support displacement per foot
    seed=np.r_[np.zeros(shared),state[np.ix_(selected,P.indices)].ravel()]
    lower=np.r_[np.full(shared,-.12),P.low[selected].ravel()]
    upper=np.r_[np.full(shared,.12),P.high[selected].ravel()]
    lower[:2]=-.25;upper[:2]=.25
    root_basis=model.R.T[:,:2]

    def residual(v,jac=False):
        rows=[];offset=np.r_[v[:2],0.];total=len(v)
        for slot,i in enumerate(selected):
            q=state[i].copy();q[P.indices]=v[shared+slot*k:shared+(slot+1)*k];q[:3]+=offset
            model.pose(q,objects[i],names,collisions=False)
            def block(J,global_J):
                out=np.zeros((len(J),total));out[:,:2]=global_J
                out[:,shared+slot*k:shared+(slot+1)*k]=J;return out
            for body,(position,basis) in targets[slot].items():
                planted=body in P.anchor
                target=position+(root_basis@v[:2] if planted else 0.)
                foot_columns=None
                if planted:
                    foot_columns=slice(2+2*feet.index(body),4+2*feet.index(body))
                    target=target+root_basis@v[foot_columns]
                if jac:
                    A,B=P.spatial(body)
                    position_row=block(1000*A,np.zeros((3,2)) if planted else 1000*root_basis)
                    if planted:position_row[:,foot_columns]=-1000*root_basis
                    rows.extend([position_row,block(-100*B,np.zeros((3,2)))])
                else:
                    rows.extend([1000*(model.d.xpos[body]-target),
                                 100*Rotation.from_matrix(basis@model.d.xmat[body].reshape(3,3).T).as_rotvec()])
            for ga,gb in pairs:
                if not P.pair_controllable(ga,gb,i):continue
                gap,gradient=P.gap_gradient(ga,gb)
                if jac:
                    rows.append(block((3000*gradient if gap<.0005 else np.zeros(k))[None,:],
                                      (3000*gradient[:2] if gap<.0005 else np.zeros(2))[None,:]))
                else:rows.append(np.array([3000*min(0.,gap-.0005)]))
            weight=np.r_[np.full(3,1.),np.full(29,.03)]
            if jac:rows.append(block(np.diag(weight),np.zeros((k,2))))
            else:rows.append(weight*(v[shared+slot*k:shared+(slot+1)*k]-seed[shared+slot*k:shared+(slot+1)*k]))
        if jac:
            row=np.zeros((shared,total));row[:,:shared]=np.eye(shared)*.1;rows.append(row)
            return np.vstack(rows)
        rows.append(.1*v[:shared]);return np.concatenate(rows)

    # Starting inside a concave carried object can trap a local posture solve.
    # Try a small, deterministic set of coherent stance basins rather than
    # asking the same local window to escape its initial contact topology.
    model.pose(state[severe[0]],objects[severe[0]],names)
    hits=[contact for contact in model.d.contact
          if P.pair_controllable(int(contact.geom1),int(contact.geom2),severe[0])]
    worst=min(hits,key=lambda contact:contact.dist)
    _,g=P.gap_gradient(int(worst.geom1),int(worst.geom2))
    direction=g[:2]/max(1e-10,np.linalg.norm(g[:2]))
    across=np.array([-direction[1],direction[0]])
    # Also test a different leg-posture branch. A crouched retarget can put a
    # knee inside the lifted object; translating that same crouch repeatedly
    # need not find the nearby upright, supported solution. This changes only
    # the optimizer's initial guess, never its wrist/foot targets or objective.
    upright=seed.copy()
    for slot,i in enumerate(selected):
        if P.actionable_bad.get(i,0.)<.01:continue
        first=shared+slot*k
        upright[first+2]=parent[-1,2]
        for j,coordinate in enumerate(P.indices):
            if coordinate>=7 and any(token in names[coordinate-7] for token in ['hip_','knee_','ankle_']):
                upright[first+j]=parent[-1,coordinate]
    starts=[('upright_leg_seed',upright)]
    for j,offset in enumerate([np.zeros(2),.1*direction,.1*across,-.1*across]):
        guess=seed.copy();guess[:2]=offset;starts.append(('placement_'+str(j),guess))
    if a.seed_proposal:
        old=json.loads(a.seed_proposal.read_text())
        assert old['clip']==c['clip'] and old['source_worker_report_sha256']==digest(a.worker/'report.json')
        guess=seed.copy();guess[:2]=old['initial_root_translation_world_m'][:2]
        for j,body in enumerate(feet):guess[2+2*j:4+2*j]=old['support_displacement_world_m'][model.m.body(body).name][:2]
        if old.get('fitted_sample_variables'):
            previous=np.array(old['fitted_sample_variables']);frames=np.array(old['sample_frames'])
            for slot,i in enumerate(selected):
                if frames[0]<=i<=frames[-1]:
                    guess[shared+slot*k:shared+(slot+1)*k]=[np.interp(i,frames,previous[:,j]) for j in range(k)]
        starts=[('attributed_stance_seed',guess)]
    fits=[];attempts=[]
    for label,guess in starts:
        point=np.clip(guess,lower,upper);discovery=[]
        for sweep in range(8):
            attempt=least_squares(residual,point,jac=lambda v:residual(v,True),
                                  bounds=(lower,upper),max_nfev=200,ftol=1e-9,xtol=1e-9,gtol=1e-9)
            point=attempt.x;added=set();maximum=0.
            for slot,i in enumerate(selected):
                row=state[i].copy();row[P.indices]=point[shared+slot*k:shared+(slot+1)*k];row[:2]+=point[:2]
                model.pose(row,objects[i],names)
                for contact in model.d.contact:
                    ga,gb=int(contact.geom1),int(contact.geom2)
                    if contact.dist>=-1e-6 or not P.pair_controllable(ga,gb,i):continue
                    maximum=max(maximum,float(-contact.dist))
                    if (ga,gb) not in pairs:added.add((ga,gb))
            discovery.append(dict(sweep=sweep,new_pairs=len(added),maximum_sampled_body_collision_m=maximum))
            print('STANCE_DISCOVERY',label,sweep,len(added),maximum,flush=True)
            if not added:break
            pairs=sorted(set(pairs)|added)
        score=float(np.linalg.norm(residual(attempt.x)));fits.append((score,attempt))
        attempts.append(dict(label=label,initial_offset_world_xy_m=guess[:2].tolist(),residual_norm=score,
                             status=int(attempt.status),evaluations=attempt.nfev,full_scene_discovery=discovery))
        print('STANCE_BASIN',label,guess[:2].tolist(),score,flush=True)
        if score<.1:break
    # Every basin is ranked against the final discovered pair set, including
    # constraints discovered after an earlier basin had finished.
    _,fit=min(fits,key=lambda item:float(np.linalg.norm(residual(item[1].x))))
    # Attribute remaining residuals before deciding whether a stance is useful.
    sample_checks=[]
    for slot,i in enumerate(selected):
        row=state[i].copy();row[P.indices]=fit.x[shared+slot*k:shared+(slot+1)*k]
        row[:2]+=fit.x[:2];model.pose(row,objects[i],names)
        gaps=[]
        for contact in model.d.contact:
            ga,gb=int(contact.geom1),int(contact.geom2)
            if contact.dist<0 and P.pair_controllable(ga,gb,i):
                gaps.append(dict(depth_m=-float(contact.dist),geoms=[model.m.geom(g).name for g in [ga,gb]]))
        task=[]
        for body,(position,basis) in targets[slot].items():
            if body in P.anchor:
                j=feet.index(body);position=position+root_basis@(fit.x[:2]+fit.x[2+2*j:4+2*j])
            task.append(dict(body=model.m.body(body).name,position_error_m=float(np.linalg.norm(model.d.xpos[body]-position)),
                             orientation_error_rad=float(Rotation.from_matrix(basis@model.d.xmat[body].reshape(3,3).T).magnitude())))
        sample_checks.append(dict(frame=i,targets=task,worst_contacts=sorted(gaps,key=lambda v:v['depth_m'],reverse=True)[:3]))
    evidence=dict(complete=True,method=__doc__,source_checkpoint_sha256=checksum,
                  source_worker_report_sha256=digest(a.worker/'report.json'),
                  clip=c['clip'],sample_frames=selected,initial_root_translation_world_m=[*fit.x[:2],0.],
                  support_displacement_world_m={model.m.body(body).name:[*fit.x[2+2*j:4+2*j],0.] for j,body in enumerate(feet)},
                  bound_per_axis_m=.25,support_bound_per_axis_m=.12,optimizer_status=int(fit.status),evaluations=fit.nfev,
                  diagnostic_pelvis_envelope_m=.20,
                  basin_attempts=attempts,
                  initialization_proposal_sha256=digest(a.seed_proposal) if a.seed_proposal else None,
                  additional_temporal_witnesses=witness,
                  fitted_sample_variables=fit.x[shared:].reshape(n,k).tolist(),
                  variable_coordinates=P.indices.tolist(),
                  joint_names=list(names),
                  before_residual_norm=float(np.linalg.norm(residual(seed))),
                  after_residual_norm=float(np.linalg.norm(residual(fit.x))),
                  sample_residual_maximum=float(abs(residual(fit.x)).max()),
                  sample_checks=sample_checks,
                  sampled_body_collision_maximum_m=max((hit['depth_m'] for s in sample_checks for hit in s['worst_contacts']),default=0.),
                  sampled_collision_scope='Independent full scene query, body-controllable pairs only; hand/finger and dense inter-frame checks remain mandatory downstream',
                  references_exported=False,accepted=False,training_gate_passed=False)
    a.output.write_text(json.dumps(evidence,indent=2))
    print('STANCE_PROPOSAL',c['clip'],evidence['initial_root_translation_world_m'],
          evidence['before_residual_norm'],evidence['after_residual_norm'],flush=True)


if __name__=='__main__':main()
