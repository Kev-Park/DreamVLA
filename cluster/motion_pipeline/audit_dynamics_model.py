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
    args=parser.parse_args();upstream()
    import casadi as ca
    from anyto.dynamics import RigidBodyTree,G
    root=args.embodiment.expanduser().resolve();xml=root/'dynamics_robot.xml'
    tree=RigidBodyTree(ET.parse(xml).getroot());m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m)
    m.opt.gravity[:]=[0,0,-G];m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    order=list(range(6))
    for j in tree.joints[1:]:
        mj=m.joint(j.name).id;order.append(int(m.jnt_dofadr[mj]));tree.set_armature(j.name,float(m.dof_armature[m.jnt_dofadr[mj]]))
    q=ca.SX.sym('q',tree.nq);v=ca.SX.sym('v',tree.nv);a=ca.SX.sym('a',tree.nv)
    mass=ca.Function('mass',[q],[tree.sx_crba(q)])
    inverse=ca.Function('inverse',[q,v,a],[tree.sx_rnea(q,v,a)])
    motion=np.load(args.motion)['qpos'];rng=np.random.default_rng(20261216);rows=[]
    for frame in np.linspace(0,len(motion)-1,7,dtype=int):
        native=motion[frame];tq=tree.neutral();tq[:3]=native[:3];tq[3:7]=native[[4,5,6,3]]
        for j in tree.joints[1:]:tq[j.idx_q]=native[m.jnt_qposadr[m.joint(j.name).id]]
        velocity=rng.normal(0,.2,tree.nv);acceleration=rng.normal(0,.5,tree.nv)
        d.qpos[:]=native;d.qvel[order]=velocity;mujoco.mj_forward(m,d)
        matrix=np.zeros((m.nv,m.nv))
        # MuJoCo changed this binding in newer releases; inspect its declaration.
        if 'qM' in mujoco.mj_fullM.__doc__:mujoco.mj_fullM(m,matrix,d.qM)
        else:mujoco.mj_fullM(m,d,matrix)
        native_mass=matrix[np.ix_(order,order)]
        native_inverse=native_mass@acceleration+d.qfrc_bias[order]
        mass_error=float(np.max(abs(np.asarray(mass(tq))-native_mass)))
        inverse_error=float(np.max(abs(np.asarray(inverse(tq,velocity,acceleration)).ravel()-native_inverse)))
        rows.append(dict(frame=int(frame),maximum_mass_matrix_error=mass_error,maximum_inverse_dynamics_error=inverse_error))
    report=dict(passed=max(r['maximum_mass_matrix_error'] for r in rows)<1e-7 and max(r['maximum_inverse_dynamics_error'] for r in rows)<1e-6,
        samples=rows,seed=20261216,model_sha256=digest(xml),motion_sha256=digest(args.motion),
        test_gravity=[0,0,-G],physical_scene_gravity_validated=False,
        limitations=['Seven sampled poses with deterministic nonzero velocity/acceleration; not trajectory feasibility.',
                     'No contact-force, actuator-controller or scene-gravity validation.'])
    with (root/'dynamics_equivalence.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report))
    if not report['passed']:raise ValueError('Dynamics equivalence failed')


if __name__=='__main__':main()
