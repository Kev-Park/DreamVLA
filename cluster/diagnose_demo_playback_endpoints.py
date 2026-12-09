"""Localize endpoint intersection failures without changing acceptance tests."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch,mujoco,ipctk
from demo_human_surface import load_surface
from demo_static_scene_mesh import static_box_surface

p=argparse.ArgumentParser(description=__doc__);p.add_argument('playback',type=Path);p.add_argument('--segment',type=int);a=p.parse_args()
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
    if a.segment is None:
        ends=base+z['offsets'][[0,-1]];locations=np.array([frame-1.,frame])
    else:
        i=a.segment
        if not 0<=i<len(z['fractions'])-1:raise ValueError('Invalid segment')
        times=z['fractions'][i:i+2];nodes=(1-times[:,None,None])*base[0]+times[:,None,None]*base[1]+z['offsets'][i:i+2]
        fractions=np.array([0.,.82,.85,.9,.95,1.]);ends=(1-fractions[:,None,None])*nodes[0]+fractions[:,None,None]*nodes[1]
        locations=frame-1+(1-fractions)*times[0]+fractions*times[1]
    n=len(base[0]);sv,sf,names=static_box_surface(scene,state,meta,ends)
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
        features=[];candidate_count=0;hit_count=0
        if self_bad:
            edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0).astype(np.int32)
            broad=ipctk.HashGrid();broad.build(v,edges,faces.astype(np.int32));candidates=broad.detect_edge_face_candidates();candidate_count=len(candidates)
            for candidate in candidates:
                edge=edges[candidate.edge_id];face=faces[candidate.face_id]
                if np.intersect1d(edge,face).size:continue
                hit,u,w,t=ipctk.edge_triangle_intersection(*v[edge],*v[face])
                if not hit:continue
                hit_count+=1
                if len(features)<50:
                    ids=np.concatenate([edge,face]);features.append(dict(edge_id=int(candidate.edge_id),face_id=int(candidate.face_id),vertex_ids=ids.tolist(),joint_labels=labels[ids].tolist(),positions=v[ids].tolist(),barycentric=[float(x) if np.isfinite(x) else None for x in [u,w,t]],triangle_area=float(np.linalg.norm(np.cross(v[face[1]]-v[face[0]],v[face[2]]-v[face[0]]))/2)))
        result=dict(frame=float(locations[index]),self_intersection=self_bad,self_regions_involved=regions,static_box_intersections=boxes,edge_face_candidates=candidate_count,edge_face_intersections=hit_count,blocking_features=features)
        rows.append(result);print(json.dumps(result),flush=True)
name='endpoint_localization.json' if a.segment is None else f'segment_{a.segment:04d}_sample_localization.json'
(folder/name).write_text(json.dumps(dict(endpoints=rows,diagnostic_only=True,acceptance_gates_changed=False),indent=2))
