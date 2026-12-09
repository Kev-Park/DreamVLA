"""Bind an unchanged human surface path to a partially revised trajectory.

Only the selected endpoint poses are reusable. Derived joint caches are not
inputs to surface playback and are explicitly excluded. Scene, object motion,
surface model, camera transform and timing must remain identical. No audit is
inherited and this makes no claim about the robot trajectory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
for name in ['playback','source','sequence','destination']:p.add_argument(name,type=Path)
a=p.parse_args();old=a.playback.resolve();src=a.source.resolve();seq=a.sequence.resolve()
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt_path=old/'playback_progress.json';receipt=json.loads(receipt_path.read_text())
previous=Path(receipt['source']);prior_path=Path(receipt['sequence'])
tracked=[receipt_path,prior_path,seq];hashes={}
for name in ['scene.xml','object_motion.npz','retarget_receipt.json','human_surface_model.npz','human_surface_settings.json']:
    left,right=previous/name,src/name
    if sha(left)!=sha(right):raise ValueError('Changed geometry input: '+name)
    tracked.extend([left,right]);hashes[name]=sha(right)
before,after=np.load(previous/'human_parameters.npz'),np.load(src/'human_parameters.npz')
tracked.extend([previous/'human_parameters.npz',src/'human_parameters.npz'])
count=len(before['incam_body_pose'])
required={'fps','K_fullimg'}|{coord+'_'+field for coord in ['incam','global'] for field in ['body_pose','global_orient','transl','betas','other_pose','joints_smpl24']}
if set(before.files)!=required or set(after.files)!=required:raise ValueError('Unknown human-parameter schema; requires explicit review')
if len(after['incam_body_pose'])!=count:raise ValueError('Changed timeline length')
cached={'incam_joints_smpl24','global_joints_smpl24'}
target,prior=np.load(seq),np.load(prior_path)
for z in [target,prior]:
    if not np.array_equal(z['frames'],np.arange(len(z['frames']))):raise ValueError('Noncontiguous sequence')
files={};frames=set();proof=[]
for row in receipt['transitions']:
    f=row['frame']
    if f in frames or not 0<f<min(count,len(target['frames']),len(prior['frames'])):raise ValueError('Invalid transition')
    frames.add(f)
    for key in required-cached:
        x,y=before[key],after[key]
        if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError('Changed parameter layout: '+key)
        if x.ndim and len(x)==count:x,y=x[f-1:f+1],y[f-1:f+1]
        if not np.array_equal(x,y):raise ValueError(f'Changed selected endpoint input: {key} frame{f}')
    path=old/f'transition_{f:04d}.npz'
    if path.exists():
        z=np.load(path);offsets=z['offsets'][[0,-1]];faces=z['faces'];t=z['fractions']
        if not np.array_equal(z['source_frames'],[f-1,f]):raise ValueError('Changed path frame identity')
        if len(t)!=row['nodes'] or t[0]!=0 or t[-1]!=1 or np.any(np.diff(t)<=0):raise ValueError('Invalid path timing')
        if not np.isfinite(z['offsets']).all() or np.linalg.norm(z['offsets'],axis=-1).max()>.02:raise ValueError('Invalid path displacement')
        files[path.name]=sha(path);tracked.append(path)
    else:
        if row['nodes']!=2:raise ValueError('Missing nonlinear path')
        offsets=prior['offsets'][f-1:f+1];faces=prior['faces']
    if not np.array_equal(faces,target['faces']):raise ValueError('Changed topology')
    if not np.allclose(offsets,target['offsets'][f-1:f+1],atol=1e-12,rtol=0):raise ValueError('Changed endpoint correction')
    proof.append(dict(frame=f,selected_pose_arrays_bitwise_equal=True,endpoint_tolerance_m=1e-12))
if not frames:raise ValueError('Empty playback')
parametric=old/'parametric_transition.npz'
if parametric.exists():
    poses=np.load(parametric)
    if len(frames)!=1:raise ValueError('A single parametric archive requires one transition')
    f=next(iter(frames));path=old/f'transition_{f:04d}.npz'
    if not path.exists():raise ValueError('Parametric archive requires its surface playback cache')
    cache=np.load(path)
    if not np.array_equal(poses['source_frames'],[f-1,f]) or not np.array_equal(poses['fractions'],cache['fractions']):
        raise ValueError('Parametric archive timeline mismatch')
    keys={coord+'_'+field for coord in ['incam','global'] for field in ['body_pose','other_pose','global_orient','transl','betas']}
    if set(poses.files)!=keys|{'source_frames','fractions'}:raise ValueError('Unknown parametric archive schema')
    for key in keys:
        values=poses[key]
        if len(values)!=len(poses['fractions']) or not np.isfinite(values).all():raise ValueError('Invalid parametric samples')
        if not np.array_equal(values[[0,-1]],after[key][f-1:f+1]):raise ValueError('Parametric archive endpoint mismatch: '+key)
    files[parametric.name]=sha(parametric);tracked.append(parametric)
snapshot={str(path):sha(path) for path in tracked}
a.destination.mkdir(parents=True,exist_ok=False)
for name in files:(a.destination/name).symlink_to(old/name)
# Do not carry old per-transition audit verdicts to the new source binding.
receipt=dict(source=str(src),sequence=str(seq),candidate_only=True,
    independent_scene_and_ccd_reaudit_required=True,
    transitions=[dict(frame=r['frame'],nodes=r['nodes']) for r in receipt['transitions']])
if any(sha(path)!=digest for path,digest in snapshot.items()):raise ValueError('Input changed during binding')
(a.destination/'playback_progress.json').write_text(json.dumps(receipt,indent=2))
(a.destination/'selected_rebind_provenance.json').write_text(json.dumps(dict(
    original_playback=str(old),input_sha256=snapshot,source_geometry_sha256=hashes,
    selected_frames=proof,excluded_derived_fields=sorted(cached),
    previous_audit_claims_reused=False,robot_motion_certified=False,motion_arrays_modified=False),indent=2))
print('SELECTED_PLAYBACK_REBOUND_REAUDIT_REQUIRED',sorted(frames),flush=True)
