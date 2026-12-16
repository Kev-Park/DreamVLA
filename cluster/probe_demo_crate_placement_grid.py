"""Coarse horizontal-root placement diagnostic; never exports a trajectory."""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from fit_demo_dreamcontrol_hands import kin, belongs
from demo_box_separation import stable_contacts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'registration', 'output'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.registration, Path(__file__)]
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    proof = json.loads((paths[0].resolve().parent/'collision_scene_receipt.json').read_text())
    assert proof['output_scene_sha256'] == hashes[str(paths[0].resolve())]
    m = mujoco.MjModel.from_xml_path(str(paths[0])); d = mujoco.MjData(m)
    m.opt.disableflags = 0
    q = np.load(paths[1])['qpos']; objects = np.load(paths[2])
    rotation = np.asarray(json.loads(a.registration.read_text())['rigid_transform']['rotation'])
    assert np.allclose(rotation.T@rotation, np.eye(3), atol=1e-6)
    obj = m.body('demo_object').id; mc = m.body_mocapid[obj]
    pelvis = m.body('pelvis').id
    lower = {g for g in range(m.ngeom) if belongs(m, int(m.geom_bodyid[g]), pelvis)
             and any(t in m.body(int(m.geom_bodyid[g])).name for t in ('hip_', 'knee_', 'ankle_', 'pelvis'))}
    robot = {g for g in range(m.ngeom) if belongs(m, int(m.geom_bodyid[g]), pelvis)}
    frames = sorted(set(range(0, len(q), 10)) | {len(q)-1})
    rows = []
    for dx in (-.12, -.06, 0., .06, .12):
        for dy in (-.12, -.06, 0., .06, .12):
            local = rotation.T @ np.array([dx, dy, 0.])
            max_lower = max_all = 0.; worst = None
            for f in frames:
                d.qpos[:] = q[f]; d.qpos[:3] += local
                d.mocap_pos[mc] = objects['position'][f]
                d.mocap_quat[mc] = objects['quaternion_wxyz'][f]; kin(m, d)
                for c in stable_contacts(m, d):
                    g1, g2 = int(c.geom1), int(c.geom2)
                    if g1 not in robot and g2 not in robot:
                        continue
                    depth = max(0., -float(c.dist)); max_all = max(max_all, depth)
                    lower_object = ((g1 in lower and m.geom_bodyid[g2] == obj) or
                                    (g2 in lower and m.geom_bodyid[g1] == obj))
                    if lower_object and depth > max_lower:
                        max_lower = depth; worst = dict(frame=f, geoms=[m.geom(g1).name, m.geom(g2).name])
            row = dict(world_horizontal_translation_m=[dx, dy, 0.], local_translation_m=local.tolist(),
                       max_lower_body_object_overlap_m=max_lower, max_all_robot_overlap_m=max_all,
                       worst_lower_body_object=worst)
            rows.append(row); print(json.dumps(row), flush=True)
    for path, digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    report = dict(complete=True, accepted_trajectory=False, input_sha256=hashes,
                  sampled_frames=frames, trials=rows,
                  limitations=['Coarse grid, every tenth frame; no full or continuous collision certificate.',
                               'Arm reach, source fidelity and support quality are not optimized.',
                               'Scene and object paths unchanged; no motion candidate written.'])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
