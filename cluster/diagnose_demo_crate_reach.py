"""Diagnostic only: unconstrained arm IK distinguishes reach from collision trapping."""
import json
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin

b=Path.home()/'kevin/eval_videos'
for clip,frame in [(5,110),(6,85)]:
    src=b/f'demo_reconstruction_v12_crate_front_seeds/clip{clip:02d}'
    m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));d=mujoco.MjData(m)
    q=np.load(src/'g1_motion.npz')['qpos'][frame].copy()
    obj=np.load(src/'object_motion.npz');d.mocap_pos[0]=obj['position'][frame];d.mocap_quat[0]=obj['quaternion_wxyz'][frame]
    R=Rotation.from_quat(obj['quaternion_wxyz'][frame,[1,2,3,0]]).as_matrix()
    dims=np.array(json.loads((src/'scene_parameters.json').read_text())['object']['dimensions'])
    offset=np.array(json.loads((b/'demo_dreamcontrol_grasp_geometry2/rail_enclosure_axisz.json').read_text())['best']['object_center_in_wrist'])
    result=[]
    for name,side in [('right',-1),('left',1)]:
        ids=[j for j in range(m.njnt) if (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) or '').startswith(name+'_') and any(x in mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for x in ['shoulder','elbow','wrist'])]
        adr=m.jnt_qposadr[ids];w=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,name+'_wrist_yaw_link')
        off=offset*np.array([1,-1 if side==1 else 1,1]);target=d.mocap_pos[0]+R@np.array([side*.07,dims[1]/2,dims[2]/2-.009])
        desired=R@np.column_stack(([0,0,-1],[0,side,0],[side,0,0]))
        def residual(x,rot):
            d.qpos[:]=q;d.qpos[adr]=x;kin(m,d)
            return np.r_[100*(d.xpos[w]+d.xmat[w].reshape(3,3)@off-target),rot*Rotation.from_matrix(desired@d.xmat[w].reshape(3,3).T).as_rotvec()]
        for rot in [0,8]:
            fit=least_squares(residual,np.clip(q[adr],m.jnt_range[ids,0]+1e-8,m.jnt_range[ids,1]-1e-8),args=(rot,),bounds=(m.jnt_range[ids,0],m.jnt_range[ids,1]),max_nfev=200)
            residual(fit.x,rot)
            contacts=sorted([{'a':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,c.geom1),'b':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,c.geom2),'depth':float(-c.dist)} for c in d.contact if c.dist<0],key=lambda c:-c['depth'])[:8]
            result.append(dict(hand=name,rotation_weight=rot,error_m=float(np.linalg.norm(residual(fit.x,rot)[:3])/100),angles=fit.x.tolist(),target=target.tolist(),contacts=contacts))
    print(json.dumps(dict(clip=clip,frame=frame,diagnostic_only=True,results=result)),flush=True)
