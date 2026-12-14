"""Jointly correct adjacent hand poses implicated by an interpolated audit."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from fit_demo_dreamcontrol_hands import kin
from demo_box_separation import stable_contacts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    a = p.parse_args(); source = a.source.resolve()
    paths = [source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz',
                               'motion_adaptation_receipt.json', 'dense_collision_audit.json')]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    audit = json.loads(paths[-1].read_text())
    if not audit['full_sequence'] or not audit['finite']:
        raise ValueError('Full finite input audit required')
    frames = sorted({r['frame'] for r in audit['worst_pairs'].values()
                     if r['depth_m'] > .0001 and any('right_hand_' in b for b in r['bodies'])})
    m = mujoco.MjModel.from_xml_path(str(paths[0])); m.opt.disableflags = 0
    d = mujoco.MjData(m); values = dict(np.load(paths[1])); q = values['qpos']
    proposed = q.copy(); objects = np.load(paths[2])
    obj = m.body('demo_object').id; mc = int(m.body_mocapid[obj])
    joints = [j for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_')
              and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    qa = m.jnt_qposadr[joints]
    hand = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith('right_hand_')
            and m.geom_contype[g]]
    pairs = [(g, int(h)) for g in hand for h in np.flatnonzero(m.geom_bodyid == obj)]
    reports = []
    for f in frames:
        if f + 1 >= len(q): raise ValueError('Expected interpolated interior failure')
        active = [f, f+1]; seed = proposed[np.ix_(active, qa)].copy()
        lo = np.maximum(m.jnt_range[joints, 0], seed-.15).ravel()
        hi = np.minimum(m.jnt_range[joints, 1], seed+.15).ravel()
        def residual(x):
            poses = proposed.copy(); poses[np.ix_(active, qa)] = x.reshape(2, -1)
            gaps = []; contacts = []
            for start in range(max(0, f-1), min(len(q)-1, f+2)):
                velocity = np.zeros(m.nv)
                mujoco.mj_differentiatePos(m, velocity, 1., poses[start], poses[start+1])
                r = objects['quaternion_wxyz'][start]; s = objects['quaternion_wxyz'][start+1]
                s = s if r@s >= 0 else -s
                for fraction in (0., .25, .5, .75, 1.):
                    d.qpos[:] = poses[start]
                    mujoco.mj_integratePos(m, d.qpos, velocity, fraction)
                    d.mocap_pos[mc] = (1-fraction)*objects['position'][start]+fraction*objects['position'][start+1]
                    rot = (1-fraction)*r+fraction*s; d.mocap_quat[mc] = rot/np.linalg.norm(rot)
                    kin(m, d)
                    gaps.extend(max(.0001-mujoco.mj_geomDistance(m, d, g, h, .02, None), 0.)*1000
                                for g, h in pairs)
                    by_geom = {g: 0. for g in hand}
                    for c in stable_contacts(m, d):
                        for g in (int(c.geom1), int(c.geom2)):
                            if g in by_geom: by_geom[g] = max(by_geom[g], -float(c.dist)*1000)
                    contacts.extend(by_geom.values())
            delta = poses[:, qa]-proposed[:, qa]
            return np.r_[gaps, contacts, max(gaps)*np.sqrt(len(gaps)),
                         (x-seed.ravel())*.5, np.diff(delta[max(0,f-1):f+3], axis=0).ravel()*2]
        def jacobian(x):
            columns = []
            for j in range(len(x)):
                left = x.copy(); right = x.copy()
                left[j] = max(lo[j], x[j]-.001); right[j] = min(hi[j], x[j]+.001)
                columns.append((residual(right)-residual(left))/(right[j]-left[j]))
            return np.column_stack(columns)
        initial = np.clip(seed.ravel(), lo+.05*(hi-lo), hi-.05*(hi-lo))
        fit = least_squares(residual, initial, jac=jacobian, bounds=(lo, hi),
                            max_nfev=60, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        before = residual(seed.ravel()); after = residual(fit.x)
        improved = bool(after@after < before@before)
        if improved: proposed[np.ix_(active, qa)] = fit.x.reshape(2, -1)
        reports.append(dict(frame=f, success=bool(fit.success), evaluations=fit.nfev,
                            applied=improved, before_cost=float(before@before), after_cost=float(after@after)))
        print('PAIR_FIT', reports[-1], flush=True)
    unchanged = np.ones(m.nq, dtype=bool); unchanged[qa] = False
    if not np.array_equal(q[:, unchanged], proposed[:, unchanged]): raise ValueError('Non-hand mutation')
    body = []
    for f, pose in enumerate(proposed):
        d.qpos[:] = pose; d.mocap_pos[mc] = objects['position'][f]
        d.mocap_quat[mc] = objects['quaternion_wxyz'][f]
        mujoco.mj_kinematics(m, d); body.append(d.xpos.copy())
    for key in ('foot_contact', 'orientation_errors_radians', 'fit_errors_m'):
        if key in values: values['inherited_'+key] = values.pop(key)
    values.update(qpos=proposed, joint_positions=proposed[:, 7:], body_positions=np.asarray(body))
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != hashes[str(p)] for p in paths):
        raise ValueError('Inputs changed')
    a.destination.mkdir(parents=True, exist_ok=False)
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json',
                 'retarget_receipt.json','hand_model.json','manual_path_edits.json','environment','bottle_parameters.json'):
        if (source/name).exists(): (a.destination/name).symlink_to((source/name).resolve(), target_is_directory=(source/name).is_dir())
    np.savez(a.destination/'g1_motion.npz', **values)
    report = dict(candidate_only=True, accepted=False, input_sha256=hashes,
                  output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                  changed_joint_names=[m.joint(j).name for j in joints], fits=reports,
                  root_arms_object_track_unchanged=True,
                  objective='Joint adjacent-frame fit at audited hand failures; neighboring interval quarter samples; 100um clearance hinge*1000; max gap*sqrt(samples); offsets*.5 and offset differences*2; +/-0.15rad within physical limits.',
                  limitations=['Full collision and continuity audit and three-view video required.',
                               'No force closure, dynamics or semantic certification.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(report, indent=2))
    print('PAIR_FINGER_COMPLETE', flush=True)


if __name__ == '__main__': main()
