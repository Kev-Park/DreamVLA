"""Source-timed floor-to-table object paths, retaining the existing scene/robot.

These are seeds, not accepted robot motions. Test each near-edge route against
all collidable environment geometry before fitting the articulated robot.
"""
import argparse, json, shutil
from pathlib import Path
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import belongs, kin, write


def object_scene_distances(m, d, obj, scene):
    """Direct narrow phase: do not depend on static-body contact filtering."""
    worst = 0.; pair = None
    for g in obj:
        delta = d.geom_xpos[scene] - d.geom_xpos[g]
        radius = m.geom_rbound[scene] + m.geom_rbound[g]
        possible = (np.sum(delta*delta, axis=1) <= radius*radius) | (m.geom_type[scene] == mujoco.mjtGeom.mjGEOM_PLANE)
        for h in scene[possible]:
            gap = mujoco.mj_geomDistance(m, d, int(g), int(h), .001, None)
            if gap < worst: worst, pair = float(gap), [int(g), int(h)]
    return worst, pair


def prepare(src, evidence, dst, axis):
    dst.mkdir(parents=True, exist_ok=False)
    for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
        if (src/name).exists(): shutil.copy2(src/name,dst/name)
    (dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
    shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
    m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));d=mujoco.MjData(m)
    o=dict(np.load(src/'object_motion.npz'));q=np.load(src/'g1_motion.npz')['qpos']
    d.qpos[:]=q[0];d.mocap_pos[0]=o['position'][0];d.mocap_quat[0]=o['quaternion_wxyz'][0];kin(m,d)
    oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
    obj=np.flatnonzero(m.geom_bodyid==oid)
    scene=np.array([g for g in range(m.ngeom) if m.geom_bodyid[g]!=oid and not belongs(m,int(m.geom_bodyid[g]),pelvis) and m.geom_contype[g]],dtype=int)
    table=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'table_top')
    R=d.geom_xmat[table].reshape(3,3).copy();center=d.geom_xpos[table].copy();half=m.geom_size[table].copy()
    # Exact support of the existing box-built crate in table coordinates.
    vertices=[]
    for g in obj:
        if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX: raise ValueError('Expected box-built parametric crate')
        corners=np.array(np.meshgrid(*[[-1,1]]*3)).reshape(3,-1).T*m.geom_size[g]
        vertices.extend(corners@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.mocap_pos[0])
    vertices=np.asarray(vertices);local=vertices@R;start=o['position'][0].copy()
    final=np.median(np.load(evidence/'object_motion.npz')['position'][-15:],axis=0)
    lf=(final-center)@R
    # Put the entire bottom footprint onto the table, with 1 cm edge clearance.
    lf[:2]=np.clip(lf[:2],-half[:2]-local[:,:2].min(0)+.01,half[:2]-local[:,:2].max(0)-.01)
    lf[2]=half[2]-local[:,2].min()+.0002
    final=center+R@lf
    ls=(start-center)@R;sign=1 if ls[axis]>=0 else -1
    edge=ls.copy();edge[axis]=sign*(half[axis]+.02)-(local[:,axis].min() if sign>0 else local[:,axis].max())
    outside=center+R@edge
    high_z=final[2]+.035
    clip=int(src.name.removeprefix('clip'))
    times=[0,132,148,180,210,234,len(q)-1] if clip==5 else [0,104,120,166,198,222,len(q)-1]
    points=np.array([start,start,outside,[*outside[:2],high_z],[*final[:2],high_z],final,final])
    # PCHIP is shape preserving; the lift stays outside the table until its
    # bottom clears the tabletop. Dense direct-distance audit remains mandatory.
    o['position']=PchipInterpolator(times,points,axis=0)(np.arange(len(q)))
    o['quaternion_wxyz'][:]=o['quaternion_wxyz'][0]
    np.savez(dst/'object_motion.npz',**o)
    settings=json.loads((src/'manual_path_edits.json').read_text())
    settings.update(source_task='floor pickup, tabletop placement, release',release_start=264 if clip==5 else 222,release_end=282 if clip==5 else 240,placement_frame=234 if clip==5 else 222,object_waypoint_frames=times,object_waypoints=points.tolist(),placement_route_axis=axis)
    settings.pop('front_carry_correction',None)
    write(dst/'manual_path_edits.json',settings)
    # Warm-start the tabletop fit from the earlier bilateral grasp, not the
    # unoptimized frames left in the one-frame floor-pickup pilot export.
    grasp_seed=src.parents[1]/'demo_reconstruction_v12_crate_front_carry_pilot2'/src.name/'g1_motion.npz'
    if grasp_seed.exists():
        motion=dict(np.load(src/'g1_motion.npz'));motion['qpos']=motion['qpos'].copy()
        motion['qpos'][settings['contact_frame']+1:settings['release_start']+1]=np.load(grasp_seed)['qpos'][-1]
        source_model=mujoco.MjModel.from_xml_path(str(evidence/'scene.xml'))
        observed=np.load(evidence/'g1_motion.npz')['qpos']
        for j in range(1,source_model.njnt):
            name=mujoco.mj_id2name(source_model,mujoco.mjtObj.mjOBJ_JOINT,j)
            if not any(part in name for part in ['shoulder','elbow','wrist','waist']):continue
            target=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,name)
            motion['qpos'][settings['contact_frame']+1:,m.jnt_qposadr[target]]=observed[settings['contact_frame']+1:,source_model.jnt_qposadr[j]]
        np.savez(dst/'g1_motion.npz',**motion)
    worst=0.;failure=None
    for f in range(4*(len(q)-1)+1):
        t=f/4;lo=int(t);hi=min(lo+1,len(q)-1);u=t-lo
        d.mocap_pos[0]=(1-u)*o['position'][lo]+u*o['position'][hi];kin(m,d)
        gap,pair=object_scene_distances(m,d,obj,scene)
        if gap<worst:worst=gap;failure=dict(frame=t,pair=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) for g in pair])
    receipt=dict(max_penetration_m=-worst,worst=failure,sampling_hz=120,object_environment_only=True,robot_not_refitted=True,table_support_height_m=float(final[2]+vertices[:,2].min()),table_top_m=float(center[2]+half[2]),keyframes=times,points=points.tolist())
    write(dst/'object_scene_audit.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('evidence',type=Path);p.add_argument('destination',type=Path);p.add_argument('--axis',type=int,choices=[0,1],required=True);a=p.parse_args()
    prepare(a.source,a.evidence,a.destination,a.axis)
