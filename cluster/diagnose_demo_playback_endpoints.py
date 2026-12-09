"""Localize endpoint intersection failures without changing acceptance tests."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch,mujoco,ipctk
from demo_human_surface import load_surface
from demo_static_scene_mesh import static_box_surface

p=argparse.ArgumentParser(description=__doc__);p.add_argument('playback',type=Path);a=p.parse_args()
folder=a.playback.resolve();receipt=json.loads((folder/'playback_progress.json').read_text());src=Path(receipt['source'])
torch.set_num_threads(1);ipctk.set_num_threads(1)
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);h=np.load(src/'human_parameters.npz')
scene=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));state=mujoco.MjData(scene);mujoco.mj_kinematics(scene,state)
meta=json.loads((src/'retarget_receipt.json').read_text());rows=[]
def mesh(v,f):
    edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
    return ipctk.CollisionMesh(v,edges,f.astype(np.int32))
for row in receipt['transitions']:
    frame=row['frame'];z=np.load(folder/f'transition_{frame:04d}.npz');faces=z['faces'];model.other_default_pose=torch.tensor(h['incam_other_pose'][frame-1:frame+1])
    with torch.no_grad():base=model(**{k:torch.tensor(h['incam_'+k][frame-1:frame+1]) for k in ['body_pose','betas','global_orient','transl']}).numpy().astype(float)
    ends=base+z['offsets'][[0,-1]];n=len(base[0]);sv,sf,names=static_box_surface(scene,state,meta,ends)
    for index,v in enumerate(ends):
        self_mesh=mesh(v,faces);self_bad=bool(ipctk.has_intersections(self_mesh,v));boxes={};regions={}
        if self_bad:
            labels=model.lbs_weights.argmax(1).numpy()
            left=(labels==20)|((labels>=25)&(labels<40));right=(labels==21)|(labels>=40)
            groups=[('left_hand',left),('right_hand',right),('torso',np.isin(labels,[0,3,6,9])),
                    ('left_shoulder',np.isin(labels,[13,16])),('right_shoulder',np.isin(labels,[14,17])),
                    ('left_elbow',labels==18),('right_elbow',labels==19),
                    ('legs',np.isin(labels,[1,2,4,5,7,8,10,11])),('head_neck',np.isin(labels,[12,15,22,23,24]))]
            for label,mask in groups:
                self_mesh.can_collide=lambda u,w:bool(mask[u] or mask[w])
                regions[label]=bool(ipctk.has_intersections(self_mesh,v))
        for i,name in enumerate(names):
            verts=sv[i*8:(i+1)*8];select=np.all((sf>=i*8)&(sf<(i+1)*8),axis=1);bf=sf[select]-i*8
            joined=np.vstack([v,verts]);joined_faces=np.vstack([faces,bf+n]);m=mesh(joined,joined_faces)
            m.can_collide=lambda u,w:(u<n)!=(w<n)
            boxes[name]=bool(ipctk.has_intersections(m,joined))
        result=dict(frame=frame-1+index,self_intersection=self_bad,self_regions_involved=regions,static_box_intersections=boxes)
        rows.append(result);print(json.dumps(result),flush=True)
(folder/'endpoint_localization.json').write_text(json.dumps(dict(endpoints=rows,diagnostic_only=True,acceptance_gates_changed=False),indent=2))
