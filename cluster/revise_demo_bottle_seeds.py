"""Apply reviewed numerical support clearance and a neutral floor-reach arm seed."""
import shutil
from pathlib import Path
import json
import mujoco
import numpy as np
from fit_demo_dreamcontrol_hands import kin, write

B=Path.home()/'kevin/eval_videos'
for clip in [1,2,4]:
    source=B/f'demo_reconstruction_v12_{"bottles3" if clip<3 else "bottle_seeds"}/clip{clip:02d}'
    destination=B/f'demo_reconstruction_v12_bottle_seed_revision/clip{clip:02d}'
    destination.mkdir(parents=True,exist_ok=False)
    for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
        shutil.copy2(source/name,destination/name)
    (destination/'environment').symlink_to((source/'environment').resolve(),target_is_directory=True)
    shutil.copy2(source.parent/'shared_scene.json',destination.parent/'shared_scene.json')
    receipt=json.loads((destination/'manual_path_edits.json').read_text())
    if clip<3:
        objects=dict(np.load(destination/'object_motion.npz'));objects['position'][:,2]+=.0005;np.savez(destination/'object_motion.npz',**objects)
        receipt['numerical_tangent_clearance_m']=.0005
    else:
        motion=dict(np.load(destination/'g1_motion.npz'));q=motion['qpos'].copy();m=mujoco.MjModel.from_xml_path(str(destination/'scene.xml'));d=mujoco.MjData(m)
        for joints,values in [(range(16,23),[.03,.35,0,.30,0,0,0]),(range(30,37),[.1,-.35,0,.30,0,0,0])]:
            for j,value in zip(joints,values):q[:,m.jnt_qposadr[j]]=value
        positions=[]
        for pose in q:d.qpos[:]=pose;kin(m,d);positions.append(d.xpos.copy())
        motion.update(qpos=q,joint_positions=q[:,7:],body_positions=np.array(positions));np.savez(destination/'g1_motion.npz',**motion)
        receipt['neutral_arm_initialization']=True
    write(destination/'manual_path_edits.json',receipt)
    print('REVISED_SEED',clip,flush=True)
