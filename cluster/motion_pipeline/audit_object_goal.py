"""Check symbolic image costs against an independent numerical projection."""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
from .runtime import upstream
from .motion_contacts import build_contact_model
from .audit_object_evidence import object_vertices
from .object_image_goal import add_goal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec',type=Path);p.add_argument('tracking',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();upstream()
    from anyto.unified.spec import MotionSpec,PhaseSpec
    from anyto.unified.compiler import compile_motion,pack_initial_guess
    import casadi as ca
    s=json.loads(a.spec.read_text());folder=Path(s['contacts']).expanduser()
    state=dict(np.load(Path(s['seed']).expanduser()));h=json.loads((folder/'contact_hypothesis.json').read_text())
    robot,obj,contacts,forces,bodies=build_contact_model(Path(s['embodiment']).expanduser(),folder,state,h)
    compiled=compile_motion(MotionSpec(name='object_projection_audit',bodies=bodies,
        phases=(PhaseSpec(name='hold',n=2,T=(1.,1.),contacts=tuple(contacts)),)))
    guess=[dict(T=1.,bodies={name:dict(Q=np.repeat(state[name],3,axis=1),V=np.zeros((r.nv,3)),A=np.zeros((r.nv,3)))
        for name,r in (('robot',robot),('object',obj))},contacts={name:dict(F=np.repeat(f,3,axis=1)) for name,f in forces.items()})]
    x=pack_initial_guess(compiled,guess,u_clip=1.)
    m=mujoco.MjModel.from_xml_path(str(folder/'optimization_scene.xml'))
    view=json.loads(Path(s['alignment']).expanduser().read_text())['registered_view'];camera=view['camera']
    start=len(compiled.nlp.blocks);receipt=add_goal(compiled.nlp,compiled,bodies[1],m,camera,a.tracking,180,210,30.,2)
    vertices=object_vertices(m);pose=state['object'][:,0]
    world=vertices@Rotation.from_quat(pose[3:7]).as_matrix().T+pose[:3]
    points=(world-np.asarray(camera['position']))@np.asarray(camera['camera_to_world_rotation'])
    uv=points@np.asarray(camera['intrinsics']).T;uv=uv[:,:2]/uv[:,2:]
    bounds=np.r_[-2*logsumexp(-uv/2,axis=0),2*logsumexp(uv/2,axis=0)]
    track=json.loads(a.tracking.read_text());errors=[]
    for frame,(fun,indices,lo,hi,cost,params) in enumerate(compiled.nlp.blocks[start:],start=180):
        box=np.asarray(track['boxes_xywh'][frame]);observed=np.r_[box[:2],box[:2]+box[2:]]
        residual=(bounds-observed)/30.
        expected=np.clip(track['confidence'][frame],0,1)*np.sum(2*(np.sqrt(1+residual**2)-1))/(4*31)
        actual=float(fun(x[indices]));errors.append(abs(expected-actual))
        sx=ca.SX.sym('z',indices.shape[0]);gradient=ca.Function('gradient',[sx],[ca.gradient(fun(sx),sx)])
        if not np.isfinite(np.asarray(gradient(x[indices]))).all():raise ValueError('Nonfinite image gradient')
    if max(errors)>1e-8:raise ValueError('Numerical/symbolic source projection mismatch')
    result=dict(passed=True,maximum_cost_difference=max(errors),frames=len(errors),finite_gradients=True,
                objective=receipt,motion_generated=False)
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
