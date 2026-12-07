"""Save source-frame projections to distinguish timing/depth/contact errors."""
import argparse,json
from pathlib import Path
import cv2,numpy as np,mujoco
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);a=p.parse_args()
src=a.source.resolve();out=a.destination.resolve();out.mkdir(parents=True,exist_ok=False)
h=np.load(src/'human_parameters.npz');o=np.load(src/'object_motion.npz');meta=json.loads((src/'retarget_receipt.json').read_text());f=a.frame
K=h['K_fullimg'][f];R=np.array(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];origin=np.array(meta['camera_position'])
camera=lambda world:(world-origin)@R/scale
def project(points):
    homogeneous=np.asarray(points)@K.T
    return homogeneous[...,:2]/homogeneous[...,2:]
cap=cv2.VideoCapture(str(Path.home()/'kevin/incoming/demo_vid'/(src.name+'.mov')));cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,frame=cap.read();cap.release()
if not ok:raise RuntimeError('Missing source frame')
cv2.imwrite(str(out/'source.png'),frame)
wrists=h['incam_joints_smpl24'][f,[20,21]];wrist_pixels=project(wrists);center=camera(o['position'][f]);center_pixel=project(center)
model=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));data=mujoco.MjData(model);data.mocap_pos[0]=o['position'][f];data.mocap_quat[0]=o['quaternion_wxyz'][f];mujoco.mj_kinematics(model,data)
oid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
for g in range(model.ngeom):
    if model.geom_bodyid[g]!=oid or model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_CYLINDER:continue
    theta=np.linspace(0,2*np.pi,33);s=model.geom_size[g]
    for z in [-s[1],s[1]]:
        points=np.column_stack([s[0]*np.cos(theta),s[0]*np.sin(theta),np.full(len(theta),z)])@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        pixel=np.rint(project(camera(points))).astype(np.int32);cv2.polylines(frame,[pixel],True,(255,180,0),2)
for label,point,color in [('left wrist',wrist_pixels[0],(0,255,0)),('right wrist',wrist_pixels[1],(0,0,255)),('object route',center_pixel,(255,180,0))]:
    pt=tuple(np.rint(point).astype(int));cv2.circle(frame,pt,6,color,-1);cv2.putText(frame,label,(pt[0]+8,pt[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
cv2.imwrite(str(out/'source_projection.png'),frame)
report=dict(frame=f,source=str(src),left_right_wrist_pixels=wrist_pixels.tolist(),object_center_pixel=center_pixel.tolist(),object_center_in_camera=center.tolist(),left_right_wrists_in_camera=wrists.tolist(),right_wrist_minus_object_camera_m=((wrists[1]-center)*scale).tolist(),scope='Projection diagnostic only; wrists are joint centers, not fingertips or contact proof.')
(out/'alignment.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
