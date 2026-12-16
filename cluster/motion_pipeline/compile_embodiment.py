"""Export the exact DreamControl-hand tree and audit AnyTO/MuJoCo kinematics.

No symmetry, stock G1 replacement, inferred actuator controller, or motion solve.
"""
import argparse
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .spec import load, digest
from .runtime import upstream, make_problem, kinematics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args();spec=load(args.spec);output=args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=False)
    upstream()
    from anyto.dynamics import RigidBodyTree
    problem=make_problem(spec,output);model=problem['model'];data=mujoco.MjData(model)
    xml=ET.parse(output/'optimization_scene.xml').getroot()
    world=xml.find('worldbody');body=copy.deepcopy(next(b for b in world.findall('body') if b.get('name')==spec['robot_root']))
    for item in list(world):world.remove(item)
    world.append(body)
    for tag in ('contact','equality','sensor','actuator','keyframe'):
        item=xml.find(tag)
        if item is not None:xml.remove(item)
    exported=output/'dynamics_robot.xml';ET.ElementTree(xml).write(exported,encoding='unicode')
    tree=RigidBodyTree(xml)
    root_id=model.body(spec['robot_root']).id;robot_bodies=[]
    for bid in range(1,model.nbody):
        ancestor=bid
        while ancestor and ancestor!=root_id:ancestor=int(model.body_parentid[ancestor])
        if ancestor==root_id:robot_bodies.append(bid)
    mass=float(model.body_mass[robot_bodies].sum())
    assert abs(tree.mass-mass)<1e-9
    maximum_position=maximum_rotation=maximum_com=0.
    for q in problem['values']['qpos']:
        tq=tree.neutral();tq[:3]=q[:3];tq[3:7]=q[[4,5,6,3]]
        for joint in tree.joints[1:]:tq[joint.idx_q]=q[model.jnt_qposadr[model.joint(joint.name).id]]
        data.qpos[:]=q;kinematics(model,data)
        _,_,rotations,positions=tree.frame_placements(tq)
        for bid in robot_bodies:
            fid=tree.get_frame_id(model.body(bid).name)
            maximum_position=max(maximum_position,float(np.max(abs(positions[fid]-data.xpos[bid]))))
            maximum_rotation=max(maximum_rotation,float(np.max(abs(rotations[fid]-data.xmat[bid].reshape(3,3)))))
        native_com=np.sum(model.body_mass[robot_bodies,None]*data.xipos[robot_bodies],axis=0)/mass
        maximum_com=max(maximum_com,float(np.max(abs(tree.center_of_mass(tq)-native_com))))
    assert max(maximum_position,maximum_rotation,maximum_com)<1e-8
    urdf=Path(__file__).resolve().parents[2]/'Sim2Real/resources/robots/g1_description/g1_29dof_with_hand.urdf'
    limits={j.get('name'):j.find('limit').attrib for j in ET.parse(urdf).getroot().findall('joint') if j.get('type')!='fixed'}
    names=[j.name for j in tree.joints[1:]]
    descriptor=dict(name='dreamcontrol_g1_exact',mjcf=str(exported),joints=names,
        effort_limits={n:float(limits[n]['effort']) for n in names},velocity_limits={n:float(limits[n]['velocity']) for n in names},
        armature={n:float(model.dof_armature[model.jnt_dofadr[model.joint(n).id]]) for n in names})
    force_ranges={n:model.jnt_actfrcrange[model.joint(n).id].tolist() for n in names if model.jnt_actfrclimited[model.joint(n).id]}
    (output/'robot_spec.json').write_text(json.dumps(descriptor,indent=2))
    (output/'required_force_ranges.json').write_text(json.dumps(force_ranges,indent=2))
    report=dict(kinematic_equivalence_passed=True,frames=len(problem['Q']),body_frames=len(robot_bodies),joints=len(names),
        nq=tree.nq,nv=tree.nv,robot_mass_kg=mass,maximum_position_difference_m=maximum_position,
        maximum_rotation_matrix_difference=maximum_rotation,maximum_com_difference_m=maximum_com,
        input_sha256=problem['hashes']|{str(urdf):digest(urdf)},export_sha256=digest(exported),
        symmetry_applied=False,dynamics_ready=False,trajectory_solved=False,
        pending=['Registered gravity transform','Inertia/dynamics cross-check','Asymmetric torque constraints',
                 'Foot and finger contact force specifications','Dense source fidelity and clearance constraints'])
    (output/'embodiment_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('input_sha256',)}))


if __name__=='__main__':main()
