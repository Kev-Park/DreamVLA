"""Non-adjacent SMPL-X surface triangle intersection audit, not a dynamics test."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from fit_demo_dreamcontrol_hands import write

def crossing(a,b):
    hit=np.zeros(len(a),dtype=bool)
    for source,target in [(a,b),(b,a)]:
        e1=target[:,1]-target[:,0];e2=target[:,2]-target[:,0]
        for k in range(3):
            origin=source[:,k];direction=source[:,(k+1)%3]-origin
            h=np.cross(direction,e2);det=np.einsum('ij,ij->i',e1,h);valid=np.abs(det)>1e-12
            inv=np.divide(1.,det,out=np.zeros_like(det),where=valid);s=origin-target[:,0]
            u=np.einsum('ij,ij->i',s,h)*inv;q=np.cross(s,e1)
            v=np.einsum('ij,ij->i',direction,q)*inv;t=np.einsum('ij,ij->i',e2,q)*inv
            hit|=valid&(u>1e-6)&(v>1e-6)&(u+v<1-1e-6)&(t>1e-6)&(t<1-1e-6)
    return hit

def run(folder,stride,neutral=False):
    torch.set_num_threads(1);g=Path.home()/'kevin/GVHMR';os.chdir(g);sys.path.insert(0,str(g))
    from hmr4d.utils.body_model.smplx_lite import SmplxLite
    model=SmplxLite().eval();faces=np.array(model.faces);labels=model.lbs_weights.argmax(1).numpy();h=np.load(folder/'human_parameters.npz');rows=[]
    for f in ([0] if neutral else range(0,len(h['incam_body_pose']),stride)):
        if not neutral and 'incam_other_pose' in h:model.other_default_pose=torch.tensor(h['incam_other_pose'][f:f+1])
        params={k:torch.tensor(h['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']}
        if neutral:
            for key in ['body_pose','global_orient','transl']:params[key]=torch.zeros_like(params[key])
        with torch.no_grad():vertices=model(**params).numpy()[0]
        triangles=vertices[faces];centers=triangles.mean(1);radius=np.linalg.norm(triangles-centers[:,None,:],axis=2).max(1)
        pairs=cKDTree(centers).query_pairs(2*radius.max(),output_type='ndarray');i,j=pairs.T
        keep=np.linalg.norm(centers[i]-centers[j],axis=1)<=radius[i]+radius[j]
        keep&=~(faces[i,:,None]==faces[j,None,:]).any((1,2));i,j=i[keep],j[keep]
        lo=triangles.min(1);hi=triangles.max(1);keep=((hi[i]>=lo[j])&(hi[j]>=lo[i])).all(1);i,j=i[keep],j[keep]
        hit=crossing(triangles[i],triangles[j]);i,j=i[hit],j[hit]
        regions={}
        for a,b in zip(i,j):
            key='-'.join(map(str,sorted([int(np.bincount(labels[faces[a]]).argmax()),int(np.bincount(labels[faces[b]]).argmax())])));regions[key]=regions.get(key,0)+1
        row=dict(frame=f,intersecting_nonadjacent_triangle_pairs=len(i),joint_regions=regions,example_faces=np.column_stack([i,j])[:12].tolist());rows.append(row)
        if f%(stride*10)==0 or len(i):print(json.dumps(row),flush=True)
    write(folder/('human_neutral_self_audit.json' if neutral else 'human_self_intersection_audit.json'),dict(stride=stride,frames_checked=len(rows),frames_with_intersections=sum(r['intersecting_nonadjacent_triangle_pairs']>0 for r in rows),samples=rows,scope='Non-coplanar triangle crossings between non-adjacent SMPL-X faces. Shared-vertex pairs excluded. All anatomy, including eyes and mouth, reported; no continuous-time guarantee.'))
    print('HUMAN_SELF_AUDIT_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--stride',type=int,default=1);p.add_argument('--neutral',action='store_true');a=p.parse_args();run(a.folder.resolve(),a.stride,a.neutral)
