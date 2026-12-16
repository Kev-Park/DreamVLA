"""Cross-check AnyTO mass matrices and inverse dynamics against MuJoCo."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .runtime import upstream
from .spec import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('embodiment',type=Path)
    parser.add_argument('motion',type=Path)
    parser.add_argument('--registration',type=Path)
    args=parser.parse_args();upstream()
    import casadi as ca
    from scipy.spatial.transform import Rotation
    from anyto.dynamics import RigidBodyTree,G
    root=args.embodiment.expanduser().resolve();xml=root/'dynamics_robot.xml'
    tree=RigidBodyTree(ET.parse(xml).getroot());m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m)
    rotation=np.eye(3);translation=np.zeros(3)
    if args.registration:
        registration=json.loads(args.registration.read_text())['rigid_transform']
        rotation=np.asarray(registration['rotation']);translation=np.asarray(registration['translation'])
        assert np.allclose(rotation.T@rotation,np.eye(3),atol=1e-8) and np.linalg.det(rotation)>0
    m.opt.gravity[:]=rotation.T@np.array([0,0,-G]);m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    basis=np.eye(tree.nv);basis[:3,:3]=rotation
    order=list(range(6))
    for j in tree.joints[1:]:
        mj=m.joint(j.name).id;order.append(int(m.jnt_dofadr[mj]));tree.set_armature(j.name,float(m.dof_armature[m.jnt_dofadr[mj]]))
    q=ca.SX.sym('q',tree.nq);v=ca.SX.sym('v',tree.nv);a=ca.SX.sym('a',tree.nv)
    mass=ca.Function('mass',[q],[tree.sx_crba(q)])
    inverse=ca.Function('inverse',[q,v,a],[tree.sx_rnea(q,v,a)])
    motion=np.load(args.motion)['qpos'];rng=np.random.default_rng(20261216);rows=[]
    for frame in np.linspace(0,len(motion)-1,7,dtype=int):
        native=motion[frame];tq=tree.neutral();tq[:3]=native[:3];tq[3:7]=native[[4,5,6,3]]
        tq[:3]=rotation@native[:3]+translation
        tq[3:7]=(Rotation.from_matrix(rotation)*Rotation.from_quat(native[[4,5,6,3]])).as_quat()
        for j in tree.joints[1:]:tq[j.idx_q]=native[m.jnt_qposadr[m.joint(j.name).id]]
        velocity=rng.normal(0,.2,tree.nv);acceleration=rng.normal(0,.5,tree.nv)
        d.qpos[:]=native;d.qvel[order]=basis.T@velocity;mujoco.mj_forward(m,d)
        matrix=np.zeros((m.nv,m.nv))
        mujoco.mj_fullM(m,matrix,d.qM)
        native_mass=basis@matrix[np.ix_(order,order)]@basis.T
        native_inverse=native_mass@acceleration+basis@d.qfrc_bias[order]
        mass_error=float(np.max(abs(np.asarray(mass(tq))-native_mass)))
        inverse_error=float(np.max(abs(np.asarray(inverse(tq,velocity,acceleration)).ravel()-native_inverse)))
        rows.append(dict(frame=int(frame),maximum_mass_matrix_error=mass_error,maximum_inverse_dynamics_error=inverse_error))
    report=dict(passed=max(r['maximum_mass_matrix_error'] for r in rows)<1e-7 and max(r['maximum_inverse_dynamics_error'] for r in rows)<1e-6,
        samples=rows,seed=20261216,model_sha256=digest(xml),motion_sha256=digest(args.motion),
        test_gravity=[0,0,-G],native_test_gravity=m.opt.gravity.tolist(),
        registration_sha256=digest(args.registration) if args.registration else None,
        registered_coordinate_equivalence_tested=bool(args.registration),physical_scene_gravity_validated=False,
        limitations=['Seven sampled poses with deterministic nonzero velocity/acceleration; not trajectory feasibility.',
                     'No contact-force, actuator-controller or scene-gravity validation.'])
    name='dynamics_registration_equivalence.json' if args.registration else 'dynamics_equivalence.json'
    with (root/name).open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report))
    if not report['passed']:raise ValueError('Dynamics equivalence failed')


if __name__=='__main__':main()
