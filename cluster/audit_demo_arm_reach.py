"""Geometric reach bounds; proposed translations are diagnostics, not motions."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import minimize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'contact_targets.json')]
    m = mujoco.MjModel.from_xml_path(str(paths[0]))
    d = mujoco.MjData(m)
    q = np.load(paths[1])['qpos']
    cue = json.loads(paths[2].read_text())
    targets = np.asarray(cue['working_wrist_targets'])
    weights = np.asarray(cue['contact_weight'])
    assert targets.shape == (len(q), 3) and len(weights) == len(q)
    shoulder = m.body('right_shoulder_pitch_link').id
    body = m.body('right_wrist_yaw_link').id
    bound = 0.
    chain = []
    while body != shoulder:
        chain.append(body)
        bound += float(np.linalg.norm(m.body_pos[body]))
        body = int(m.body_parentid[body])
        assert body > 0
    chain.append(shoulder)
    joints = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in chain]
    assert all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in joints)
    assert max(np.linalg.norm(m.jnt_pos[j]) for j in joints) < 1e-12
    shoulders = []
    for frame in q:
        d.qpos[:] = frame
        mujoco.mj_kinematics(m, d)
        shoulders.append(d.xpos[shoulder].copy())
    delta = targets - shoulders
    distances = np.linalg.norm(delta, axis=1)
    selected = weights >= .9
    assert selected.any()
    # Horizontal constant translation only: preserve floor height. This is
    # necessary reach feasibility, not sufficient IK, collision or support.
    def slack(x):
        return bound - np.linalg.norm(delta[selected]-np.r_[x, 0.], axis=1)
    result = minimize(lambda x: float(x@x), np.zeros(2), method='SLSQP',
                      constraints=[{'type': 'ineq', 'fun': slack}],
                      options={'ftol': 1e-12, 'maxiter': 500})
    report = dict(complete=True, accepted_trajectory=False,
        input_sha256={str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
        chain_length_upper_bound_m=bound,
        frames=len(q), frames_outside_bound=int(np.sum(distances > bound+1e-9)),
        high_contact_frames=int(selected.sum()),
        high_contact_frames_outside_bound=int(np.sum((distances > bound+1e-9)&selected)),
        maximum_high_contact_excess_m=float(np.maximum(distances[selected]-bound, 0).max()),
        horizontal_translation_diagnostic=dict(translation_m=[*result.x.tolist(), 0.],
            solver_success=bool(result.success), message=str(result.message),
            minimum_bound_slack_m=float(slack(result.x).min())),
        rows=[dict(frame=i, contact_weight=float(weights[i]), distance_m=float(distances[i]),
                   excess_m=float(max(0., distances[i]-bound))) for i in range(len(q))],
        limitations=['An upper bound ignores joint limits, wrist orientation and obstacles.',
                    'Translation is not applied; source fidelity, foot support and collisions remain unchecked.'])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows', 'input_sha256')}))


if __name__ == '__main__':
    main()
