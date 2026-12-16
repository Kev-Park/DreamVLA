"""Audit the installed embodiment's joint descriptors without inventing actuators."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from .spec import digest


def audit(scene, urdf):
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_xml_path(str(scene))
    descriptors = {j.get('name'): j for j in ET.parse(urdf).getroot().findall('joint')
                   if j.get('type') != 'fixed'}
    rows, problems = [], []
    for index in range(model.njnt):
        if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = model.joint(index).name
        if name not in descriptors or descriptors[name].find('limit') is None:
            problems.append(name+': missing descriptor'); continue
        limits = descriptors[name].find('limit').attrib
        effort, velocity = float(limits['effort']), float(limits['velocity'])
        position = [float(limits['lower']), float(limits['upper'])]
        consistent = bool(np.allclose(position, model.jnt_range[index], atol=1e-6, rtol=0))
        force = model.jnt_actfrcrange[index].tolist() if model.jnt_actfrclimited[index] else None
        if not consistent: problems.append(name+': position bounds differ')
        if effort <= 0 or velocity <= 0: problems.append(name+': nonpositive effort/velocity')
        if force is not None and max(abs(x) for x in force)>effort+1e-6:
            problems.append(name+': MJCF force exceeds URDF effort')
        rows.append(dict(name=name, position_range_rad=position, velocity_limit_rad_s=velocity,
                         mjcf_position_range_rad=model.jnt_range[index].tolist(),
                         maximum_position_bound_difference_rad=float(np.max(abs(np.asarray(position)-model.jnt_range[index]))),
                         urdf_symmetric_effort_nm=effort, mjcf_force_range_nm=force,
                         position_bounds_match=consistent))
    return dict(scene_sha256=digest(scene), urdf_sha256=digest(urdf),
                scene=str(scene), urdf=str(urdf), joints=rows, problems=problems,
                descriptor_consistent=not problems, actuator_count=int(model.nu),
                position_differences_rounding_only=bool(rows) and all(
                    j['maximum_position_bound_difference_rad'] <= 5e-6 for j in rows),
                dynamics_ready=False,
                limitations=['Descriptor audit only; no actuator model added.',
                             'Preserve asymmetric MJCF force bounds; do not silently symmetrize.',
                             'Registered gravity, inertial consistency and contact forces remain unaudited.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    urdf = Path(__file__).resolve().parents[2]/'Sim2Real/resources/robots/g1_description/g1_29dof_with_hand.urdf'
    result = audit(args.scene.resolve(), urdf)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({key: result[key] for key in ('descriptor_consistent','problems','dynamics_ready')}))
