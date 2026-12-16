"""Extract attributable physical contact candidates; never turn wrist pins into grasps."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from .spec import load, digest
from .runtime import make_problem, kinematics
from cluster.audit_demo_manifold_grasp import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args(); spec = load(a.spec)
    out = a.output.expanduser().resolve(); out.mkdir(parents=True, exist_ok=False)
    problem = make_problem(spec, out); m = problem['opt']; d = mujoco.MjData(m)
    oid = m.body(spec['object_body']).id
    feet = {m.body(n).id for n in ('left_ankle_roll_link', 'right_ankle_roll_link')}
    d.qpos[:] = problem['Q'][0]; kinematics(m, d)
    planes = []
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE and m.geom_contype[g]:
            planes.append(dict(name=m.geom(g).name, point=d.geom_xpos[g].tolist(),
                               normal=d.geom_xmat[g].reshape(3, 3)[:, 2].tolist()))
    rows = []
    # Every original frame, not only a visually favorable grasp template.
    for frame, q in enumerate(problem['Q']):
        d.qpos[:] = q; kinematics(m, d)
        grasp = evaluate(m, d, oid)
        for c in grasp['contacts']:
            bid = m.body(c['robot_body']).id; point = np.asarray(c['point'])
            c['robot_local_point'] = (d.xmat[bid].reshape(3, 3).T @ (point-d.xpos[bid])).tolist()
            c['object_local_point'] = (d.xmat[oid].reshape(3, 3).T @ (point-d.xpos[oid])).tolist()
            c['object_local_normal'] = (d.xmat[oid].reshape(3, 3).T @ np.asarray(c['normal'])).tolist()
        support = []
        for c in d.contact:
            ga, gb = int(c.geom1), int(c.geom2)
            ba, bb = int(m.geom_bodyid[ga]), int(m.geom_bodyid[gb])
            for moving, fixed, geom in ((ba, bb, ga), (bb, ba, gb)):
                if moving not in feet | {oid} or m.body_weldid[fixed] != 0:
                    continue
                point = c.pos.copy()
                support.append(dict(body=m.body(moving).name, geom=m.geom(geom).name,
                    other_geom=m.geom(gb if geom == ga else ga).name,
                    gap_m=float(c.dist), point=point.tolist(),
                    local_point=(d.xmat[moving].reshape(3, 3).T @ (point-d.xpos[moving])).tolist()))
        rows.append(dict(frame=frame, grasp=grasp, support=support))
    report = dict(input_sha256=problem['hashes'], source_spec_sha256=digest(a.spec),
        frames=len(rows), planes=planes,
        frames_with_verified_near_grasp=sum(bool(r['grasp']['contacts']) for r in rows),
        frames_with_static_gravity_support=sum(r['grasp']['gravity_feasible'] for r in rows),
        frames_with_both_feet_touching=sum(all(any(c['body']==m.body(b).name and abs(c['gap_m'])<=.001
            for c in r['support']) for b in feet) for r in rows),
        trajectory_solved=False, accepted=False,
        limitations=['Near-contact static force diagnostic, not loaded grasp or dynamic feasibility.',
                    'Contact schedule must be reconciled with source footage.',
                    'Missing contacts are not replaced by rigid wrist attachments.'], samples=rows)
    (out/'contact_evidence.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('samples','input_sha256')}), flush=True)


if __name__ == '__main__':
    main()
