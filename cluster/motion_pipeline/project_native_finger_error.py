"""Local finger-target correction conditioned on an exact native replay.

Keep body, wrist paths, independent object track and clock bitwise unchanged.
Project only measured penetrations in a replay-conditioned finger response model,
regularizing correction magnitude, velocity and acceleration. The measured
response is a local prediction: new native physics and paired video remain
mandatory. In particular, nominal clearance never implies acquisition.
"""
import argparse, copy, json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import mujoco as mj
import osqp
from .reference_diagnostics import RegisteredModel, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ['probe', 'output']:
        p.add_argument('--' + field, type=Path, required=True)
    p.add_argument('--clip', required=True)
    p.add_argument('--case-data', required=True)
    a = p.parse_args()
    report = json.loads((a.probe / 'report.json').read_text())
    assert report['complete'] and report['object_pose_writes_after_initialization'] == 0
    case, = [c for c in report['cases'] if c['clip'] == a.clip and c['data'] == a.case_data]
    data_path = a.probe / a.case_data
    assert digest(data_path) == case['data_sha256']
    assert case['profile'].get('playback_rate', 1.) == 1.
    source_assets = Path(report['assets_path'])
    assert digest(source_assets) == report['assets_sha256']
    bundle = json.loads(source_assets.read_text()); refs = Path(bundle['reference_dir'])
    manifest = json.loads((refs / 'manifest.json').read_text())
    clip, = [c for c in manifest['clips'] if c['clip'] == a.clip]
    assert clip['reference_sha256'] == case['reference_sha256']
    model = RegisteredModel(refs, clip); clock, Q, O, names = model.load()
    with np.load(data_path) as z:
        data = {k: z[k].copy() for k in ['time', 'qpos', 'object_pose_wxyz']}
    n = len(clock); size = 14*n
    joints = np.array([model.m.joint(s).id for s in names[29:]])
    dofs = model.m.jnt_dofadr[joints]
    D = sp.kron(sp.diags([-np.ones(n-1), np.ones(n-1)], [0, 1], shape=(n-1, n)), sp.eye(14), format='csc')
    D2 = sp.kron(sp.diags([np.ones(n-2), -2*np.ones(n-2), np.ones(n-2)], [0, 1, 2], shape=(n-2, n)), sp.eye(14), format='csc')
    H = sp.eye(size, format='csc') + 8*D.T@D + 80*D2.T@D2
    I = sp.eye(size, format='csc')
    lower = np.maximum(-.45, model.m.jnt_range[joints, 0][None, :] - Q[:, 36:]).ravel()
    upper = np.minimum(.45, model.m.jnt_range[joints, 1][None, :] - Q[:, 36:]).ravel()
    # Do not introduce a boundary step. Only the finger response is variable.
    lower[:14] = upper[:14] = 0.
    base = Q[:, 36:].ravel()
    hard_A = sp.vstack([I, D, D2], format='csc')
    hard_l = np.r_[lower, -2.6/30-D@base, -80/900-D2@base]
    hard_u = np.r_[upper, 2.6/30-D@base, 80/900-D2@base]
    delta = np.zeros((n, 14)); history = []
    # Native 200-Hz samples every other tick; independent final audits use the
    # whole replay. New nearby pairs are discovered on every SQP round.
    samples = np.flatnonzero(data['time'] <= clock[-1]+1e-8)[::2]
    def gather(values):
        row_ids=[]; col_ids=[]; coefficients=[]; limits=[]; worst=0.; immutable=[]
        for sample in samples:
            stamp = float(data['time'][sample]); i = min(max(int(np.searchsorted(clock, stamp, side='right')-1), 0), n-2)
            u = float(np.clip((stamp-clock[i])/(clock[i+1]-clock[i]), 0, 1))
            change = (1-u)*values[i]+u*values[i+1]
            q = data['qpos'][sample].copy(); q[36:] += change
            model.pose(q, data['object_pose_wxyz'][sample], names)
            pairs = {(int(c.geom1), int(c.geom2)) for c in model.d.contact if c.dist < .001}
            for ga, gb in pairs:
                kinds = [model.kinds[g] for g in [ga, gb]]
                if 'robot' not in kinds: continue
                bodies = [int(model.m.geom_bodyid[g]) for g in [ga,gb]]
                body_names = [model.m.body(b).name for b in bodies]
                if not any('_hand_' in b for b in body_names): continue
                intended = 'object' in kinds and any(any(b.startswith(s+'_hand_') for s in clip['active_hands']) for b in body_names)
                # Aim below the unchanged independent 3mm/1mm gates. Never
                # require a new contact or treat geometric contact as load.
                margin = -.001 if intended else .00015
                points = np.zeros(6); gap = mj.mj_geomDistance(model.m, model.d, ga, gb, .02, points)
                if gap > margin+.001: continue
                normal = (points[3:]-points[:3])/gap if abs(gap)>1e-9 else model.d.geom_xpos[gb]-model.d.geom_xpos[ga]
                normal /= max(np.linalg.norm(normal), 1e-12)
                if normal@(model.d.geom_xpos[gb]-model.d.geom_xpos[ga]) < 0: normal = -normal
                jac=[]
                for body, point in zip(bodies, [points[:3], points[3:]]):
                    jp=np.zeros((3,model.m.nv));jr=jp.copy();mj.mj_jac(model.m,model.d,jp,jr,point,body);jac.append(jp[:,dofs])
                grad = normal@(jac[1]-jac[0]); violation=max(0.,float(margin-gap)); worst=max(worst,violation)
                if np.linalg.norm(grad)<1e-8:
                    if violation>1e-6: immutable.append(dict(time_s=stamp,bodies=body_names,depth_m=float(-gap)))
                    continue
                row=len(limits)
                for knot, weight in [(i,1-u),(i+1,u)]:
                    for j in np.flatnonzero(abs(grad)>1e-10):
                        row_ids.append(row);col_ids.append(14*knot+int(j));coefficients.append(float(weight*grad[j]*100))
                limits.append(float((margin-gap+grad@change)*100))
        A=sp.csc_matrix((coefficients,(row_ids,col_ids)),shape=(len(limits),size))
        return A,np.array(limits),worst,immutable
    initial = gather(delta)[2]
    for iteration in range(10):
        G,before,worst,immutable = gather(delta); m=G.shape[0]
        if not m or worst<1e-5: break
        # Elastic restoration is optimization bookkeeping only. Nonzero exact
        # geometry or immutable contacts remain failures in the report.
        A=sp.vstack([sp.hstack([hard_A,sp.csc_matrix((hard_A.shape[0],m))]),sp.hstack([G,sp.eye(m)]),sp.hstack([sp.csc_matrix((m,size)),sp.eye(m)])],format='csc')
        solver=osqp.OSQP();solver.setup(P=sp.block_diag([H,sp.eye(m)*1000],format='csc'),q=np.r_[np.zeros(size),np.ones(m)*1000],A=A,l=np.r_[hard_l,before,np.zeros(m)],u=np.r_[hard_u,np.full(m,np.inf),np.full(m,np.inf)],verbose=False,max_iter=25000,eps_abs=1e-6,eps_rel=1e-6,polishing=True)
        fit=solver.solve();entry=dict(iteration=iteration,status=fit.info.status,before_penetration_excess_m=worst,rows=m,immutable=immutable[:10])
        if fit.x is None or fit.info.status_val not in [1,2,7]:history.append(entry);break
        proposal=fit.x[:size].reshape(n,14);best=None
        for alpha in [1.,.5,.25]:
            trial=delta+alpha*(proposal-delta);after=gather(trial)[2]
            if after < worst-1e-7:best=(trial,after,alpha);break
        entry['accepted']=best is not None
        if best:delta,entry['after_penetration_excess_m'],entry['alpha']=best
        history.append(entry);print('FINGER_RESTORATION',entry,flush=True)
        if best is None:break
    final=gather(delta);candidate=Q.copy();candidate[:,36:]+=delta
    np.testing.assert_array_equal(candidate[:,:36],Q[:,:36])
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();new=copy.deepcopy(manifest)
    for c in new['clips']:
        dest=outrefs/c['reference']
        if c['clip']!=a.clip:dest.symlink_to((refs/c['reference']).resolve());continue
        with np.load(refs/c['reference']) as z:arrays={k:z[k].copy() for k in z.files}
        arrays['finger_joint_positions']=candidate[:,36:];np.savez(dest,**arrays);c['reference_sha256']=digest(dest)
        c['native_finger_projection']=dict(source_data=str(data_path.resolve()),source_data_sha256=digest(data_path),source_reference_sha256=clip['reference_sha256'],scope=__doc__,maximum_target_change_rad=float(abs(delta).max()),local_response_prediction_only=True)
        if c.get('native_tracking_clearance'):c.setdefault('superseded_tracking_scenarios',[]).append(c.pop('native_tracking_clearance'))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    result=dict(complete=True,accepted=False,training_gate_passed=False,clip=a.clip,method=__doc__,initial_penetration_excess_m=initial,predicted_final_penetration_excess_m=final[2],immutable_contacts=final[3],maximum_target_change_rad=float(abs(delta).max()),history=history,body_root_object_clock_unchanged=True,requires_fresh_native_replay=True)
    (a.output/'report.json').write_text(json.dumps(result,indent=2));np.savez(a.output/'finger_correction.npz',time=clock,delta=delta)
    print('FINGER_PROJECTION_COMPLETE',result['predicted_final_penetration_excess_m'],flush=True)


if __name__=='__main__':main()
