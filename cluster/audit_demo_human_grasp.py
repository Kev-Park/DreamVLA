"""Check corrected human fingertip contact with the bottle's actual colliders."""
import argparse, json, os, sys
from pathlib import Path
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from demo_human_surface import load_surface

p = argparse.ArgumentParser()
p.add_argument('folder', type=Path)
p.add_argument('surface_correction', type=Path)
a = p.parse_args()
src, path = a.folder.resolve(), a.surface_correction.resolve()
correction = np.load(path)
frame = int(correction['source_frame'])
root = Path.home()/'kevin/GVHMR'
os.chdir(root)
sys.path.insert(0, str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
torch.set_num_threads(1)
model = load_surface(SmplxLite().eval(), src)
h = np.load(src/'human_parameters.npz')
model.other_default_pose = torch.tensor(h['incam_other_pose'][frame:frame+1])
with torch.no_grad():
    reference = model(**{key: torch.tensor(h['incam_'+key][frame:frame+1])
                         for key in ['body_pose', 'betas', 'global_orient', 'transl']})[0].numpy()
if not np.array_equal(model.faces, correction['faces']) or not np.allclose(reference, correction['reference_vertices'], atol=1e-6, rtol=0):
    raise ValueError('Correction does not match this exact pose')
meta = json.loads((src/'retarget_receipt.json').read_text())
world = (reference+correction['offset'])@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
objects = np.load(src/'object_motion.npz')
rotation = Rotation.from_quat(objects['quaternion_wxyz'][frame,[1,2,3,0]]).as_matrix()
local = (world-objects['position'][frame])@rotation
m = mujoco.MjModel.from_xml_path(str(src/'scene.xml'))
oid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'demo_object')
geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == oid and m.geom_contype[g]]
if not geoms or any(m.geom_type[g] != mujoco.mjtGeom.mjGEOM_CYLINDER for g in geoms):
    raise ValueError('This audit requires the bottle body/cap cylinders')
distances = []
for g in geoms:
    rotation = Rotation.from_quat(m.geom_quat[g,[1,2,3,0]]).as_matrix()
    q = (local-m.geom_pos[g])@rotation
    v = np.column_stack([np.linalg.norm(q[:,:2],axis=1)-m.geom_size[g,0], np.abs(q[:,2])-m.geom_size[g,1]])
    distances.append(np.linalg.norm(np.maximum(v,0),axis=1)+np.minimum(v.max(axis=1),0))
sdf = np.min(distances,axis=0)
labels = model.lbs_weights.argmax(1).numpy()
hand = (labels == 21)|(labels >= 40)
digits = []
for name, joint in [('index',42),('middle',45),('thumb',54)]:
    values = sdf[labels == joint]
    digits.append(dict(digit=name, minimum_absolute_gap_m=float(np.abs(values).min()),
                       vertices_within_2mm=int((np.abs(values)<=.002).sum())))
penetration = float(np.maximum(-sdf[hand],0).max())
report = dict(frame=frame, source=str(src), correction=str(path), digits=digits,
              maximum_hand_object_penetration_m=penetration,
              contact_geometry_pass=penetration<=1e-8 and all(d['minimum_absolute_gap_m']<=.005 for d in digits),
              scope='Corrected skin vertices against bottle/cap. Contact proximity only; no human force-closure or dynamic certificate.')
(path.parent/'human_grasp_contact_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
