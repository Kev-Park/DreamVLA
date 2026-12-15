"""Render an explicitly unaccepted diagnostic pose, including failed probes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'probe', 'destination'):
        p.add_argument(name, type=Path)
    p.add_argument('frame', type=int)
    a = p.parse_args()
    report_path = a.probe/'reachability.json'
    poses_path = a.probe/'diagnostic_poses.npz'
    report = json.loads(report_path.read_text())
    poses = np.load(poses_path)
    assert len(poses['qpos']) == len(report['results'])
    for name in ('scene.xml', 'g1_motion.npz', 'object_motion.npz'):
        path = (a.source/name).resolve()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == report['input_sha256'][str(path)]
    def rank(row):
        return (not row['endpoint_checks_pass'],
                max(row['penetration_m']*1000, row['wrist_error_m']*1000,
                    row['wrist_rotation_error_rad']*100,
                    max(0, row['torso_tilt_deg']-10)*10))
    candidates = [(rank(row), i) for i, row in enumerate(report['results']) if row['frame'] == a.frame]
    _, index = min(candidates)
    a.destination.mkdir(parents=True, exist_ok=False)
    pose_path = a.destination/'diagnostic_pose.npz'
    np.savez(pose_path, qpos=poses['qpos'][index], source_frame=a.frame)
    receipt = dict(accepted=False, diagnostic_only=True, selected_index=index,
                   selected=report['results'][index],
                   selection='Passing endpoint first, then smallest scaled geometric violation; not visual acceptance',
                   input_sha256={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (report_path, poses_path, Path(__file__))})
    (a.destination/'diagnostic_selection.json').write_text(json.dumps(receipt, indent=2))
    subprocess.run([sys.executable, str(Path(__file__).with_name('render_demo_pose_views.py')),
                    str(a.source), '--frame', str(a.frame), '--motion-file', str(pose_path),
                    '--destination', str(a.destination)], check=True)


if __name__ == '__main__':
    main()
