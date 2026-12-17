"""Audit interpolated forces against the same unilateral/friction/hand-cap model."""
import argparse
import json
from pathlib import Path
import numpy as np
from .runtime import upstream
from .motion_contacts import build_contact_model
from .spec import digest


def evaluate(robot,obj,contacts,dense):
    import casadi as ca
    result={}
    for contact in contacts:
        if contact.kind=='coupled':
            owner='object';r=obj;fn=contact.cone_fn
        elif contact.kind=='surface':
            owner='robot';r=robot;fn=contact.surface_cone_fn
        else:
            raise ValueError('Unsupported force audit contact '+contact.kind)
        forces=dense['F'+contact.name]
        q=ca.SX.sym('q',r.nq);f=ca.SX.sym('f',forces.shape[1])
        function=ca.Function('cone',[q,f],[fn(q,f)])
        values=np.asarray(function.map(len(forces))(dense['Q'+owner].T,forces.T))
        if not np.isfinite(values).all():raise ValueError('Nonfinite interpolated contact cone')
        row,sample=np.unravel_index(np.argmin(values),values.shape)
        result[contact.name]=dict(maximum_force_constraint_violation_N=float(max(0,-values[row,sample])),
                                 worst_sample=int(sample),worst_time_s=float(dense['t'][sample]),
                                 cone_row=int(row),checked_values=int(values.size))
    result['joint_velocity']=dict(maximum_native_limit_violation_rad_s=float(
        np.maximum(abs(dense['Vrobot'][:,robot.iv])-robot.w_max,0).max()))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec',type=Path);p.add_argument('candidate',type=Path)
    a=p.parse_args();upstream();s=json.loads(a.spec.read_text())
    folder=Path(s['contacts']).expanduser();seed=Path(s['seed']).expanduser()
    state=dict(np.load(seed));h=json.loads((folder/'contact_hypothesis.json').read_text())
    robot,obj,contacts,forces,bodies=build_contact_model(Path(s['embodiment']).expanduser(),folder,state,h)
    path=a.candidate/'dense_motion.npz';dense=dict(np.load(path))
    result=dict(purpose='Dense force-cone and velocity audit',metrics=evaluate(robot,obj,contacts,dense),
                input_sha256={str(path):digest(path),str(seed):digest(seed)},
                limitations=['Checks this hypothesized friction and force-cap model, not measured hardware grip.',
                             'Dense sampling is not a continuous-time certificate.'])
    output=a.candidate/'contact_force_audit.json'
    if output.exists():raise FileExistsError(output)
    output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
