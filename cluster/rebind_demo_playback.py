"""Reuse a playback path only across identical source geometry and endpoints.

All previous audit claims are discarded. Fresh independent audits must run on
the new source binding; no motion arrays are edited or copied unnecessarily.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
for name in ['playback','source','sequence','destination']:p.add_argument(name,type=Path)
a=p.parse_args();old=a.playback.resolve();src=a.source.resolve();seq=a.sequence.resolve()
receipt=json.loads((old/'playback_progress.json').read_text());previous=Path(receipt['source'])
hashes={}
for name in ['human_parameters.npz','scene.xml','object_motion.npz','retarget_receipt.json','human_surface_model.npz','human_surface_settings.json']:
    before=hashlib.sha256((previous/name).read_bytes()).hexdigest()
    after=hashlib.sha256((src/name).read_bytes()).hexdigest()
    if before!=after:raise ValueError('Changed source input: '+name)
    hashes[name]=after
target=np.load(seq);prior=np.load(receipt['sequence']);files={};seen=set()
if not np.array_equal(target['frames'],np.arange(len(target['frames']))):raise ValueError('Invalid target frame layout')
for row in receipt['transitions']:
    f=row['frame'];path=old/f'transition_{f:04d}.npz'
    if f in seen or not 0<f<len(target['frames']):raise ValueError('Invalid or duplicate transition')
    seen.add(f)
    if path.exists():
        z=np.load(path);offsets=z['offsets'][[0,-1]];faces=z['faces']
        if not np.array_equal(z['source_frames'],[f-1,f]):raise ValueError('Frame identity changed')
        if len(z['fractions'])!=row['nodes']:raise ValueError('Node count changed')
        files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        if row['nodes']!=2:raise ValueError('Missing nonlinear path')
        offsets=prior['offsets'][f-1:f+1];faces=prior['faces']
    if not np.array_equal(faces,target['faces']):raise ValueError('Changed topology')
    if not np.allclose(offsets,target['offsets'][f-1:f+1],atol=1e-12,rtol=0):raise ValueError('Changed endpoint corrections')
a.destination.mkdir(parents=True,exist_ok=False)
for name in files:(a.destination/name).symlink_to(old/name)
receipt.update(source=str(src),sequence=str(seq),candidate_only=True,
    independent_scene_and_ccd_reaudit_required=True)
(a.destination/'playback_progress.json').write_text(json.dumps(receipt,indent=2))
(a.destination/'rebind_provenance.json').write_text(json.dumps(dict(original_playback=str(old),
    original_receipt_sha256=hashlib.sha256((old/'playback_progress.json').read_bytes()).hexdigest(),
    target_sequence_sha256=hashlib.sha256(seq.read_bytes()).hexdigest(),source_input_sha256=hashes,
    transition_sha256=files,endpoint_roundoff_tolerance_m=1e-12,
    previous_audit_claims_reused=False,motion_arrays_modified=False),indent=2))
print('PLAYBACK_REBOUND_REAUDIT_REQUIRED',sorted(seen),flush=True)
