"""Select and independently recheck a passing placement diagnostic, not a motion."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from audit_demo_primitive_grasp import evaluate
from demo_box_separation import stable_contacts
from fit_demo_dreamcontrol_hands import kin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'probe', 'destination'): p.add_argument(name, type=Path)
    a = p.parse_args()
    report_path = a.probe/'reachability.json'
    pose_path = a.probe/'diagnostic_poses.npz'
    if report_path.exists():
        report = json.loads(report_path.read_text())
        saved = np.load(pose_path)
        assert len(saved['qpos']) == len(report['results'])
        if report.get('global_fit'):
            assert report['all_anchor_checks_pass']
            index = max(range(len(report['results'])), key=lambda i: report['results'][i]['frame'])
            row = report['results'][index]
        else:
            options = [(row['root_delta_norm_m'], index, row) for index, row in enumerate(report['results']) if row['endpoint_checks_pass']]
            _, index, row = min(options)
        frame = int(row['frame']); pose = saved['qpos'][index]
        selection = 'Passing final anchor for global fits; otherwise smallest passing tested placement'
    else:
        report_path = a.probe/'exact_grip_pose.json'
        pose_path = a.probe/'exact_grip_pose.npz'
        report = json.loads(report_path.read_text()); saved = np.load(pose_path)
        assert report['single_pose_checks_pass'] and not report['accepted_trajectory']
        pose = saved['qpos']; frame = int(saved['source_frame'])
        delta = pose[:3]-np.load(a.source/'g1_motion.npz')['qpos'][frame,:3]
        row = dict(frame=frame, root_delta_m=delta.tolist(), root_delta_norm_m=float(np.linalg.norm(delta)),
                   endpoint_checks_pass=True, provenance='Locally refined diagnostic grip')
        selection = 'Single locally refined grip, independently rechecked here'
    paths = [a.source/name for name in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    for path in paths:
        assert report['input_sha256'][str(path.resolve())] == hashlib.sha256(path.read_bytes()).hexdigest()
    original = np.load(paths[1])['qpos']; objects = np.load(paths[2])
    assert np.allclose(pose[:3]-original[frame,:3], row['root_delta_m'], atol=1e-10, rtol=0)
    m = mujoco.MjModel.from_xml_path(str(paths[0])); m.opt.disableflags = 0
    m.opt.ccd_tolerance = 1e-10; m.opt.ccd_iterations = 200
    d = mujoco.MjData(m); oid = m.body('demo_object').id; mc = m.body_mocapid[oid]
    d.qpos[:] = pose; d.mocap_pos[mc] = objects['position'][frame]; d.mocap_quat[mc] = objects['quaternion_wxyz'][frame]; kin(m,d)
    depth = max([0.]+[-float(c.dist) for c in stable_contacts(m,d)])
    support = evaluate(m,d,oid)
    assert depth <= 1e-8 and support['gravity_feasible']
    a.destination.mkdir(parents=True, exist_ok=False)
    np.savez(a.destination/'selected_pose.npz', qpos=pose, source_frame=frame)
    paths += [report_path, pose_path, Path(__file__)]
    receipt = dict(complete=True, single_pose_only=True, accepted_trajectory=False,
                   selection=selection, selected=row,
                   source_maximum_penetration_m=depth, static_gravity_feasible=bool(support['gravity_feasible']), support=support,
                   input_sha256={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths},
                   output_pose_sha256=hashlib.sha256((a.destination/'selected_pose.npz').read_bytes()).hexdigest(),
                   pending=['Detailed room collision and foot support', 'Visual review', 'One constant placement across full trajectory'])
    (a.destination/'selected_pose.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps({k:receipt[k] for k in ('complete','selected','source_maximum_penetration_m','static_gravity_feasible')}))


if __name__ == '__main__': main()
