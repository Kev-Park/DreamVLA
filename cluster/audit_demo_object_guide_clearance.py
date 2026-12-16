"""Independent object/room narrow-phase audit of an internal guide at 120 Hz."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from fit_demo_dreamcontrol_hands import kin, belongs
from prepare_demo_crate_placement import object_scene_distances


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'guide', 'output'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    m = mujoco.MjModel.from_xml_path(str(a.source/'scene.xml')); d = mujoco.MjData(m)
    m.opt.disableflags = 0
    q = np.load(a.source/'g1_motion.npz')['qpos']; o = np.load(a.guide)
    assert len(q) == len(o['position'])
    obj = m.body('demo_object').id; pelvis = m.body('pelvis').id; mc = m.body_mocapid[obj]
    geoms = np.flatnonzero(m.geom_bodyid == obj)
    scene = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] != obj
                      and not belongs(m, int(m.geom_bodyid[g]), pelvis) and m.geom_contype[g]], dtype=int)
    rows = []
    for f in range(len(q)):
        for t in ([0., .25, .5, .75] if f+1 < len(q) else [0.]):
            j = min(f+1, len(q)-1); d.qpos[:] = q[f]
            d.mocap_pos[mc] = (1-t)*o['position'][f]+t*o['position'][j]
            qa, qb = o['quaternion_wxyz'][f], o['quaternion_wxyz'][j]
            if qa@qb < 0: qb = -qb
            quat = (1-t)*qa+t*qb; d.mocap_quat[mc] = quat/np.linalg.norm(quat); kin(m, d)
            gap, pair = object_scene_distances(m, d, geoms, scene)
            rows.append(dict(frame=f, fraction=t, penetration_m=max(0., -gap),
                             pair=[m.geom(g).name for g in pair] if pair else None))
    report = dict(complete=True, accepted_trajectory=False, samples=len(rows), sampling_hz=120,
        max_penetration_m=max(r['penetration_m'] for r in rows),
        samples_over_1mm=sum(r['penetration_m'] > .001 for r in rows),
        worst_samples=sorted(rows, key=lambda r: -r['penetration_m'])[:20],
        input_sha256={str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest()
                      for f in (a.source/'scene.xml', a.guide, Path(__file__))},
        limitations=['Object/scene only; robot, support, grasp and visual fidelity not certified.'])
    a.output.write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report))


if __name__ == '__main__':
    main()
