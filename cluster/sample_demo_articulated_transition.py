"""Evaluate an articulated human transition with unchanged recorded endpoints.

Joint rotations follow geodesics; root translation, shape and corrective offsets
are interpolated. Samples retain parametric poses as the authority. Surface
playback is only an evaluation cache and must pass independent collision tests.
No learned model, fitting objective or original recording is changed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from demo_human_surface import load_surface

p=argparse.ArgumentParser(description=__doc__)
for name in ['source','sequence','destination']:p.add_argument(name,type=Path)
p.add_argument('--frame',type=int,required=True)
a=p.parse_args();src=a.source.resolve();seq=a.sequence.resolve();f=a.frame
h=np.load(src/'human_parameters.npz');z=np.load(seq)
if not 0<f<min(len(h['incam_body_pose']),len(z['frames'])):raise ValueError('Invalid frame')
if not np.array_equal(z['frames'],np.arange(len(z['frames']))):raise ValueError('Invalid sequence layout')
times=np.linspace(0,1,33);poses={}
for coord in ['incam','global']:
    for name in ['body_pose','other_pose','global_orient','transl','betas']:
        key=coord+'_'+name;endpoints=h[key][f-1:f+1]
        if name in ['body_pose','other_pose','global_orient']:
            start=Rotation.from_rotvec(endpoints[0].reshape(-1,3));end=Rotation.from_rotvec(endpoints[1].reshape(-1,3))
            delta=(end*start.inv()).as_rotvec()
            values=np.stack([(Rotation.from_rotvec(delta*t)*start).as_rotvec().reshape(endpoints.shape[1:]) for t in times])
        else:values=(1-times.reshape((-1,)+(1,)*(endpoints.ndim-1)))*endpoints[0]+times.reshape((-1,)+(1,)*(endpoints.ndim-1))*endpoints[1]
        values=values.astype(endpoints.dtype);values[0]=endpoints[0];values[-1]=endpoints[1];poses[key]=values
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src)
if not np.array_equal(model.faces,z['faces']):raise ValueError('Changed surface topology')
with torch.no_grad():
    model.other_default_pose=torch.tensor(h['incam_other_pose'][f-1:f+1])
    base=model(**{k:torch.tensor(h['incam_'+k][f-1:f+1]) for k in ['body_pose','betas','global_orient','transl']}).numpy().astype(float)
    model.other_default_pose=torch.tensor(poses['incam_other_pose'])
    vertices=model(**{k:torch.tensor(poses['incam_'+k]) for k in ['body_pose','betas','global_orient','transl']}).numpy().astype(float)
vertices[0]=base[0];vertices[-1]=base[1]
corrections=(1-times[:,None,None])*z['offsets'][f-1]+times[:,None,None]*z['offsets'][f]
positions=vertices+corrections
baseline=(1-times[:,None,None])*base[0]+times[:,None,None]*base[1]
offsets=positions-baseline;offsets[0]=z['offsets'][f-1];offsets[-1]=z['offsets'][f]
maximum=float(np.linalg.norm(offsets,axis=-1).max())
# Record the distinct quantities before applying the existing acceptance gate.
# Articulation curvature is not a corrective displacement from the posed model.
diagnostic=dict(frame=f,maximum_deviation_from_linear_surface_m=maximum,
    maximum_corrective_displacement_from_posed_model_m=float(np.linalg.norm(corrections,axis=-1).max()),
    maximum_natural_articulation_curvature_m=float(np.linalg.norm(vertices-baseline,axis=-1).max()),
    corrective_displacement_limit_m=.02)
print('ARTICULATED_DEFORMATION_DIAGNOSTIC',json.dumps(diagnostic),flush=True)
if not np.isfinite(positions).all() or diagnostic['maximum_corrective_displacement_from_posed_model_m']>.02:
    raise ValueError('Articulated candidate exceeds 20 mm corrective displacement bound')
a.destination.mkdir(parents=True,exist_ok=False)
np.savez(a.destination/f'transition_{f:04d}.npz',fractions=times,offsets=offsets,source_frames=np.array([f-1,f]),faces=z['faces'])
np.savez(a.destination/'parametric_transition.npz',fractions=times,source_frames=np.array([f-1,f]),**poses)
(a.destination/'playback_progress.json').write_text(json.dumps(dict(source=str(src),sequence=str(seq),candidate_only=True,
    independent_scene_and_ccd_reaudit_required=True,transitions=[dict(frame=f,nodes=len(times),endpoints_unchanged=True,max_offset_m=maximum)]),indent=2))
(a.destination/'articulated_transition_receipt.json').write_text(json.dumps(dict(frame=f,sample_count=len(times),
    interpolation='Per-joint shortest rotation geodesic; linear root translation, shape and endpoint surface corrections',
    parameter_endpoints_unchanged=True,source_files_modified=False,geometry_clearance_certified=False,
    maximum_deviation_from_linear_surface_m=maximum,
    input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [src/'human_parameters.npz',seq,src/'human_surface_model.npz',src/'human_surface_settings.json',Path(__file__)]}),indent=2))
print('ARTICULATED_TRANSITION_CANDIDATE',f,maximum,flush=True)
