"""Non-adjacent SMPL-X surface triangle intersection audit, not a dynamics test."""
import argparse,hashlib,json,os,sys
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

def run(folder,stride,neutral=False,surface_correction=None,output_folder=None):
    inputs=[folder/'human_parameters.npz',Path(__file__).resolve()]
    inputs += [folder/name for name in ['human_surface_model.npz','human_surface_settings.json'] if (folder/name).exists()]
    if surface_correction is not None:inputs.append(surface_correction)
    input_hashes={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in inputs}
    torch.set_num_threads(1);g=Path.home()/'kevin/GVHMR';os.chdir(g);sys.path.insert(0,str(g))
    from hmr4d.utils.body_model.smplx_lite import SmplxLite
    from demo_human_surface import load_surface
    model=load_surface(SmplxLite().eval(),folder);faces=np.array(model.faces);labels=model.lbs_weights.argmax(1).numpy();h=np.load(folder/'human_parameters.npz');rows=[]
    correction=np.load(surface_correction) if surface_correction else None
    if correction is not None and neutral:raise ValueError('Neutral and corrected-pose audits are mutually exclusive')
    selected=[int(correction['source_frame'])] if correction is not None else ([0] if neutral else range(0,len(h['incam_body_pose']),stride))
    for f in selected:
        if not neutral and 'incam_other_pose' in h:model.other_default_pose=torch.tensor(h['incam_other_pose'][f:f+1])
        params={k:torch.tensor(h['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']}
        if neutral:
            for key in ['body_pose','global_orient','transl']:params[key]=torch.zeros_like(params[key])
        with torch.no_grad():vertices=model(**params).numpy()[0]
        if correction is not None:
            if not np.array_equal(faces,correction['faces']) or not np.allclose(vertices,correction['reference_vertices'],atol=1e-6,rtol=0):raise ValueError('Correction does not match exact parametric pose')
            vertices=vertices+correction['offset']
        from repair_demo_rest_surface import intersections
        pairs=intersections(vertices,faces);i,j=pairs.T
        regions={}
        for a,b in zip(i,j):
            key='-'.join(map(str,sorted([int(np.bincount(labels[faces[a]]).argmax()),int(np.bincount(labels[faces[b]]).argmax())])));regions[key]=regions.get(key,0)+1
        row=dict(frame=f,intersecting_nonadjacent_triangle_pairs=len(i),joint_regions=regions,example_faces=np.column_stack([i,j])[:12].tolist());rows.append(row)
        if f%(stride*10)==0 or len(i):print(json.dumps(row),flush=True)
    output=surface_correction.parent if surface_correction else folder
    if output_folder is not None:
        output=output_folder.resolve();output.mkdir(parents=True,exist_ok=True)
    for q in inputs:
        if q != Path(__file__).resolve() and hashlib.sha256(q.read_bytes()).hexdigest()!=input_hashes[str(q)]:
            raise RuntimeError('Audit input changed during execution; no result accepted')
    write(output/('human_neutral_self_audit.json' if neutral else 'human_self_intersection_audit.json'),dict(stride=stride,frames_checked=len(rows),surface_correction=str(surface_correction) if surface_correction else None,frames_with_intersections=sum(r['intersecting_nonadjacent_triangle_pairs']>0 for r in rows),samples=rows,scope='Non-coplanar triangle crossings between non-adjacent SMPL-X faces. Shared-vertex pairs excluded. All anatomy, including eyes and mouth, reported; no continuous-time guarantee.'))
    write(output/'human_self_audit_provenance.json',dict(source=str(folder),
        input_sha256=input_hashes,
        source_modified=False,stride=stride,frames_checked=len(rows)))
    print('HUMAN_SELF_AUDIT_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--stride',type=int,default=1);p.add_argument('--neutral',action='store_true');p.add_argument('--surface-correction',type=Path);p.add_argument('--output-folder',type=Path);a=p.parse_args();run(a.folder.resolve(),a.stride,a.neutral,a.surface_correction.resolve() if a.surface_correction else None,a.output_folder)
