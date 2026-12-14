"""Check whether independently selected shortest arcs create target jumps."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from fit_demo_dreamcontrol_hands import kin

p = argparse.ArgumentParser(description=__doc__)
for key in ('source', 'grasp', 'orbit', 'destination'):
    p.add_argument(key, type=Path)
a = p.parse_args()
m = mujoco.MjModel.from_xml_path(str(a.source/'scene.xml')); d = mujoco.MjData(m)
q = np.load(a.source/'g1_motion.npz')['qpos']; objects = np.load(a.source/'object_motion.npz')
held = np.load(a.grasp/'polished_pose.npz')['qpos']
local = json.loads((a.grasp/'pose_polish.json').read_text())['object_relative_wrist']
orbit = sorted(json.loads((a.orbit/'reachability.json').read_text())['rows'], key=lambda r: r['frame'])
angles = np.interp(np.arange(len(q)), [r['frame'] for r in orbit], np.unwrap([r['grasp_axis_rotation_radians'] for r in orbit]))
oid=m.body('demo_object').id; mc=int(m.body_mocapid[oid]); wrist=m.body('right_wrist_yaw_link').id
hand=[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(int(m.geom_bodyid[g])).name.startswith('right_hand_')]
obj=[g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g]==oid]
d.qpos[:]=held; kin(m,d)
reach=max(np.linalg.norm(d.geom_xpos[g]-d.xpos[wrist])+m.geom_rbound[g] for g in hand)
rows=[]; positions=[]; rotations=[]
for f, pose in enumerate(q):
    d.qpos[:]=pose; d.mocap_pos[mc]=objects['position'][f]; d.mocap_quat[mc]=objects['quaternion_wxyz'][f]; kin(m,d)
    gap=min(mujoco.mj_geomDistance(m,d,g,h,.5,None) for g in hand for h in obj)
    t=np.clip(1-max(gap,0)/reach,0,1); w=t*t*(3-2*t)
    R=d.xmat[oid].reshape(3,3); base=R@np.asarray(local['position'])+d.xpos[oid]; goal_R=R@np.asarray(local['rotation'])
    first,last=[d.geom_xpos[m.geom(f'fitted_bottle_frustum_{i}').id].copy() for i in (0,39)]
    center=(first+last)/2; axis=last-first; axis/=np.linalg.norm(axis)
    turn=Rotation.from_rotvec(axis*angles[f]).as_matrix(); base=center+turn@(base-center); goal_R=turn@goal_R
    start=d.xpos[wrist].copy(); old_R=d.xmat[wrist].reshape(3,3).copy()
    v0=start-center; v1=base-center; z0=v0@axis; z1=v1@axis; r0=v0-axis*z0; r1=v1-axis*z1
    angle=np.arctan2(axis@np.cross(r0,r1),r0@r1)
    radial=Rotation.from_rotvec(axis*angle*w).apply(r0/max(np.linalg.norm(r0),1e-9))*((1-w)*np.linalg.norm(r0)+w*np.linalg.norm(r1))
    target=center+radial+axis*((1-w)*z0+w*z1)
    target_R=Slerp([0,1],Rotation.from_matrix([old_R,goal_R]))([w]).as_matrix()[0]
    rows.append(dict(frame=f,weight=float(w),cylindrical_arc_rad=float(angle),
                     relative_rotvec=Rotation.from_matrix(goal_R@old_R.T).as_rotvec().tolist(),
                     target_position_step_m=None if not positions else float(np.linalg.norm(target-positions[-1])),
                     target_rotation_step_deg=None if not rotations else float(np.rad2deg(Rotation.from_matrix(target_R@rotations[-1].T).magnitude()))))
    positions.append(target); rotations.append(target_R)
a.destination.parent.mkdir(parents=True,exist_ok=True)
if a.destination.exists(): raise FileExistsError(a.destination)
a.destination.write_text(json.dumps(dict(complete=True, source=str(a.source), motion_modified=False, rows=rows),indent=2))
print(json.dumps(sorted(rows[1:],key=lambda r:-r['target_rotation_step_deg'])[:8]),flush=True)
