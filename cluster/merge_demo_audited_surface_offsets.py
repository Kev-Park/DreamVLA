"""Merge geometry-audited offsets with exactly unchanged source articulation.

This reuses discrete evidence only after source, surface and correction hashes
match. Continuous motion and contact semantics still require separate checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(fromfile_prefix_chars='@')
for name in ['source','sequence','destination']:p.add_argument(name,type=Path)
p.add_argument('--corrections',nargs='+',type=Path,required=True)
a=p.parse_args();src=a.source.resolve();seq=a.sequence.resolve();dst=a.destination.resolve()
cache={}
def sha(path):
    path=Path(path).resolve();stat=path.stat();identity=(stat.st_size,stat.st_mtime_ns)
    if path in cache:
        if cache[path][0]!=identity:raise ValueError(f'Input changed: {path}')
        return cache[path][1]
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if (path.stat().st_size,path.stat().st_mtime_ns)!=identity:raise ValueError('Input changed while reading')
    cache[path]=(identity,digest);return digest

sequence_sha=sha(seq);z=dict(np.load(seq));z['offsets']=z['offsets'].astype(np.float64)
if not np.array_equal(z['frames'],np.arange(len(z['frames']))):raise ValueError('Noncontiguous sequence')
rows=[]
for correction in a.corrections:
    cpath=correction.resolve();folder=cpath.parent;c=dict(np.load(cpath));frame=int(c['source_frame'])
    sa=json.loads((folder/'human_self_intersection_audit.json').read_text())
    sp=json.loads((folder/'human_self_audit_provenance.json').read_text())
    sc=json.loads((folder/'human_scene_mesh_audit.json').read_text())
    if sa['frames_checked']!=1 or sa['samples'][0]['frame']!=frame or sa['frames_with_intersections']:
        raise ValueError('Uncleared self geometry or frame mismatch')
    if sc['frames_checked']!=1 or sc['worst'] or sc['triangle_box_interior_overlaps'] or sc['triangle_cylinder_interior_overlaps'] or sc['unsupported_collision_geoms']:
        raise ValueError('Uncleared scene geometry')
    if Path(sc['source_folder']).resolve()!=src or Path(sp['source']).resolve()!=src:
        raise ValueError('Expected exactly the same source, not a different pose candidate')
    for name,digest in sc['input_sha256'].items():
        if sha(src/name)!=digest:raise ValueError('Scene input hash mismatch')
    for path,digest in sp['input_sha256'].items():
        if sha(path)!=digest:raise ValueError('Self input hash mismatch')
    if sc['correction_sha256'].get(str(cpath))!=sha(cpath):raise ValueError('Correction hash mismatch')
    if not 0<=frame<len(z['frames']) or not np.array_equal(c['faces'],z['faces']):raise ValueError('Frame/topology mismatch')
    if c['offset'].shape!=z['offsets'][frame].shape or not np.isfinite(c['offset']).all():raise ValueError('Invalid offsets')
    if np.linalg.norm(c['offset'],axis=-1).max()>.02:raise ValueError('Unchanged 2 cm surface displacement limit exceeded')
    z['offsets'][frame]=c['offset']
    rows.append(dict(frame=frame,correction=str(cpath),sha256=sha(cpath)))
frames=sorted(r['frame'] for r in rows)
if frames!=list(range(frames[0],frames[-1]+1)):raise ValueError('Expected unique contiguous frames')
for path in cache:sha(path)
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','human_parameters.npz','human_surface_model.npz','human_surface_settings.json','retarget_receipt.json','object_motion.npz','g1_motion.npz','hand_model.json','environment']:
    if (src/name).exists():(dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
np.savez(dst/'assembled_surface_sequence.npz',**z)
(dst/'assembly_receipt.json').write_text(json.dumps(dict(source=str(src),sequence_sha256=sequence_sha,
    frame_range=[frames[0],frames[-1]],inputs=rows,articulation_scene_and_timing_unchanged=True,
    candidate_only=True,discrete_geometry_evidence_reused=True,continuous_and_grasp_validation_complete=False),indent=2))
print('AUDITED_OFFSETS_MERGED',len(rows),flush=True)
