"""Replace the outward reach detour with a descending under-edge hand guide."""
import argparse
import json
import shutil
from pathlib import Path
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from fit_demo_dreamcontrol_hands import kin, write

p=argparse.ArgumentParser()
p.add_argument('source',type=Path)
p.add_argument('destination',type=Path)
a=p.parse_args();src=a.source;dst=a.destination
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
    if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True)
shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
s=json.loads((src/'manual_path_edits.json').read_text())
q=np.load(src/'g1_motion.npz')['qpos'];o=np.load(src/'object_motion.npz')
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));d=mujoco.MjData(m)
w=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'right_wrist_yaw_link')
contact=int(s.get('contact_frame',140));start=int(s.get('approach_start',90))-35
d.qpos[:]=q[start];kin(m,d)
initial=d.xpos[w]+d.xmat[w].reshape(3,3)@np.array([.15,.09,0])
goal=o['position'][contact]+[0,0,.04]
# First lower the hand, then move toward the demonstrated object below the
# tabletop. No lateral outward bump and no scene/object displacement.
middle=initial*.75+goal*.25;middle[2]=min(.38,initial[2])
times=[0,start,start+(contact-start)*.45,contact,len(q)-1]
points=[initial,initial,middle,goal,o['position'][-1]+[0,0,.04]]
guide=PchipInterpolator(times,points,axis=0)(np.arange(len(q)))
np.savez(dst/'approach_guide.npz',grip_position=guide)
s.update(repair_start_frame=start,repair_end_frame=contact+21,
         right_wrist_table_edge_detour_m=0.,
         approach_correction='Lower hand before advancing beneath the edge; preserve object and scene; rejoin previous carry',
         review_status='Unvalidated under-table candidate')
write(dst/'manual_path_edits.json',s)
print(json.dumps(dict(start=start,contact=contact,guide_waypoints=points),default=lambda x:x.tolist()),flush=True)
