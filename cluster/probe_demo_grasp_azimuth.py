"""Probe bottle grasp azimuth with fixed feet and scene; no trajectory."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'anchor', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--frame', type=int, required=True)
    a = p.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz', 'contact_targets.json')]
    paths += [a.anchor/'pose_polish.json', a.anchor/'polished_pose.npz', Path(__file__)]
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    anchor = json.loads(paths[4].read_text())
    assert anchor['single_pose_checks_pass']
    for path, digest in anchor['input_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    cue = json.loads(paths[3].read_text()); frame = a.frame
    assert cue['contact_weight'][frame] >= .99
    original = np.load(paths[1])['qpos'][frame]
    grip = np.load(paths[5])['qpos']
    objects = np.load(paths[2]); relative = anchor['object_relative_wrist']
    rotation = Rotation.from_quat(objects['quaternion_wxyz'][frame][[1, 2, 3, 0]]).as_matrix()
    target = objects['position'][frame] + rotation @ relative['position']
    target_rotation = rotation @ relative['rotation']
    m = mujoco.MjModel.from_xml_path(str(paths[0])); d = mujoco.MjData(m)
    m.opt.disableflags = 0; m.opt.ccd_tolerance = 1e-10; m.opt.ccd_iterations = 200
    mc = m.body_mocapid[m.body('demo_object').id]
    wrist = m.body('right_wrist_yaw_link').id
    fingers = [m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name.startswith('right_hand_')]
    rows = []; a.output.mkdir(parents=True, exist_ok=False)
    for azimuth_deg in (-90., -60., -30., 0., 30., 60., 90.):
        with_torso=True
        spin=Rotation.from_euler('z',azimuth_deg,degrees=True).as_matrix()
        target=objects['position'][frame]+rotation@spin@relative['position']
        target_rotation=rotation@spin@relative['rotation']
        prefixes = ('right_shoulder_', 'right_elbow_', 'right_wrist_') + (('waist_',) if with_torso else ())
        joints = [j for j in range(m.njnt) if m.joint(j).name.startswith(prefixes)]
        qa = m.jnt_qposadr[joints]; limits = m.jnt_range[joints]
        for seed_name, seed in [('source', original), ('checked_anchor', grip)]:
            fixed = original.copy(); fixed[fingers] = grip[fingers]
            def state(x):
                d.qpos[:] = fixed; d.qpos[qa] = x
                d.mocap_pos[mc] = objects['position'][frame]
                d.mocap_quat[mc] = objects['quaternion_wxyz'][frame]
                kin(m, d)
                return d.xpos[wrist]-target, Rotation.from_matrix(d.xmat[wrist].reshape(3, 3) @ target_rotation.T).as_rotvec()
            def residual(x):
                position, angle = state(x)
                return np.r_[position*100, angle, (x-seed[qa])*1e-5]
            fit = least_squares(residual, np.clip(seed[qa], limits[:, 0], limits[:, 1]),
                                bounds=(limits[:, 0], limits[:, 1]), max_nfev=250,
                                ftol=1e-12, xtol=1e-12, gtol=1e-12)
            position, angle = state(fit.x)
            contacts = [dict(geom1=m.geom(int(c.geom1)).name, geom2=m.geom(int(c.geom2)).name,
                             penetration_m=float(-c.dist)) for c in stable_contacts(m, d) if c.dist < -1e-8]
            contacts.sort(key=lambda c: -c['penetration_m'])
            name = 'azimuth_'+str(azimuth_deg)+'_'+seed_name
            np.savez(a.output/(name+'.npz'), qpos=d.qpos.copy())
            rows.append(dict(name=name, azimuth_deg=azimuth_deg, solver_success=bool(fit.success), evaluations=fit.nfev,
                             position_error_m=float(np.linalg.norm(position)),
                             rotation_error_rad=float(np.linalg.norm(angle)),
                             max_penetration_m=max([0.]+[c['penetration_m'] for c in contacts]),
                             contacts=contacts, modified_joints=[m.joint(j).name for j in joints]))
            print(json.dumps({k:v for k,v in rows[-1].items() if k not in ('contacts','modified_joints')}),flush=True)
    report = dict(complete=True, accepted_trajectory=False, frame=frame, input_sha256=hashes,
                  trials=rows, limitations=['Pose-only diagnostic; IK ignores collisions during solve.',
                                           'No continuity, grasp force closure, support or visual acceptance is implied. Axial alternatives require separate contact audit.'])
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
