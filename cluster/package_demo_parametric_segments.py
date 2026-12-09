"""Package a contiguous audited subrange without claiming full-clip coverage."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('destination',type=Path);p.add_argument('segments',type=Path,nargs='+')
a=p.parse_args();cache={};records=[];identity=None
def sha(path):
    path=Path(path).resolve();s=path.stat();key=(s.st_size,s.st_mtime_ns)
    if path in cache:
        if cache[path][0]!=key:raise ValueError('Input changed: '+str(path))
        return cache[path][1]
    digest=hashlib.sha256(path.read_bytes()).hexdigest();cache[path]=(key,digest)
    if (path.stat().st_size,path.stat().st_mtime_ns)!=key:raise ValueError('Input changed while reading')
    return digest
for folder in a.segments:
    folder=folder.resolve();rp=folder/'playback_progress.json';receipt=json.loads(rp.read_text())
    current=(str(Path(receipt['source']).resolve()),str(Path(receipt['sequence']).resolve()))
    if identity is None:identity=current
    if current!=identity or len(receipt['transitions'])!=1:raise ValueError('Requires same-source single-transition segments')
    row=receipt['transitions'][0];f=int(row['frame']);path=folder/f'transition_{f:04d}.npz';pose=folder/'parametric_transition.npz'
    z=np.load(path);q=np.load(pose);seq=np.load(current[1]);h=np.load(Path(current[0])/'human_parameters.npz')
    if not np.array_equal(z['source_frames'],[f-1,f]) or not np.array_equal(q['source_frames'],z['source_frames']):raise ValueError('Frame mismatch')
    if not np.array_equal(q['fractions'],z['fractions']) or len(q['fractions'])!=row['nodes']:raise ValueError('Timeline mismatch')
    t=q['fractions']
    if t[0]!=0 or t[-1]!=1 or np.any(np.diff(t)<=0):raise ValueError('Invalid timeline')
    if not np.array_equal(z['faces'],seq['faces']) or not np.allclose(z['offsets'][[0,-1]],seq['offsets'][f-1:f+1],atol=1e-12,rtol=0):raise ValueError('Endpoint or topology mismatch')
    if not np.isfinite(z['offsets']).all() or np.linalg.norm(z['offsets'],axis=-1).max()>.02:raise ValueError('Invalid surface offset')
    keys={c+'_'+k for c in ['incam','global'] for k in ['body_pose','other_pose','global_orient','transl','betas']}
    if set(q.files)!=keys|{'source_frames','fractions'}:raise ValueError('Unknown pose schema')
    for key in keys:
        if not np.isfinite(q[key]).all() or len(q[key])!=len(t) or not np.array_equal(q[key][[0,-1]],h[key][f-1:f+1]):raise ValueError('Pose endpoint mismatch')
    audits={}
    for name in ['static_box_ccd_audit.json','object_translation_ccd_audit.json']:
        ap=folder/name;j=json.loads(ap.read_text())
        if not j.get('complete') or not j.get('passed') or [x['frame'] for x in j['transitions']]!=[f]:raise ValueError('Uncleared continuous audit')
        if str(Path(j['source']).resolve())!=current[0] or j['transitions'][0]['nodes']!=len(t):raise ValueError('Continuous audit source or coverage mismatch')
        for k,v in j.get('input_sha256',{}).items():
            if sha(k)!=v:raise ValueError('Stale continuous audit: '+k)
        audits[name]=sha(ap)
    ap=folder/'scene/human_scene_mesh_audit.json';s=json.loads(ap.read_text())
    if str(Path(s['source_folder']).resolve())!=current[0]:raise ValueError('Scene source mismatch')
    if Path(s['playback_source']).resolve()!=folder or s['frames_checked']!=len(t):raise ValueError('Scene audit coverage mismatch')
    if s['worst'] or s['triangle_box_interior_overlaps'] or s['triangle_cylinder_interior_overlaps'] or s['unsupported_collision_geoms']:raise ValueError('Uncleared scene')
    for k,v in s['input_sha256'].items():
        if sha(Path(current[0])/k)!=v:raise ValueError('Stale scene input')
    for k,v in s['correction_sha256'].items():
        if sha(k)!=v:raise ValueError('Stale scene correction')
    audits['scene/human_scene_mesh_audit.json']=sha(ap)
    records.append(dict(frame=f,folder=str(folder),surface_path=str(path),surface_sha256=sha(path),
        parametric_path=str(pose),parametric_sha256=sha(pose),receipt_sha256=sha(rp),audits=audits))
frames=sorted(x['frame'] for x in records)
if frames!=list(range(frames[0],frames[-1]+1)):raise ValueError('Duplicate or noncontiguous range')
for path in cache:sha(path)
a.destination.mkdir(parents=True,exist_ok=False)
for row in records:
    (a.destination/f"transition_{row['frame']:04d}.npz").symlink_to(row['surface_path'])
    (a.destination/f"parametric_{row['frame']:04d}.npz").symlink_to(row['parametric_path'])
(a.destination/'parametric_segment_manifest.json').write_text(json.dumps(dict(
    source=identity[0],sequence=identity[1],source_frame_range=[frames[0]-1,frames[-1]],records=records,
    representation='Parametric poses with separately audited surface corrections',
    full_clip_coverage=False,robot_motion_certified=False,task_semantics_certified=False,
    viewer_promoted=False,scope='Continuous self/static-box/conservative object checks and sampled broader scene checks for listed transitions only'),indent=2))
print('PARAMETRIC_SUBRANGE_PACKAGED',frames,flush=True)
