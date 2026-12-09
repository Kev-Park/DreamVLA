"""Compose audited keyframes into an isolated candidate and recheck endpoints.

No source, viewer, timing or object route changes. The generated linear-playback
manifest is an audit input, not a certificate or a parametric interpolation claim.
"""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(fromfile_prefix_chars='@')
for key in ['source','sequence','destination']:p.add_argument(key,type=Path)
p.add_argument('--corrections',type=Path,nargs='+',required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();h=dict(np.load(src/'human_parameters.npz'));seq=dict(np.load(a.sequence));records=[];pending=[]
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
for correction in a.corrections:
    correction=correction.resolve();parent=correction.parent
    sa=json.loads((parent/'human_self_intersection_audit.json').read_text());sc=json.loads((parent/'human_scene_mesh_audit.json').read_text());co=json.loads((parent/'human_grasp_contact_audit.json').read_text())
    if sa['frames_with_intersections'] or sc['worst'] or sc['triangle_box_interior_overlaps'] or sc['triangle_cylinder_interior_overlaps'] or not co['contact_geometry_pass']:raise ValueError(f'Uncleared input: {parent}')
    candidate=Path(sc['source_folder']);c=dict(np.load(correction));frame=int(c['source_frame'])
    if sa['frames_checked']!=1 or sc['frames_checked']!=1 or sa['samples'][0]['frame']!=frame or co['frame']!=frame:raise ValueError('Audit frame mismatch')
    for name,value in sc['input_sha256'].items():
        if sha(candidate/name)!=value:raise ValueError('Candidate changed since scene audit')
    for name in ['scene.xml','object_motion.npz','retarget_receipt.json']:
        if sha(candidate/name)!=sha(src/name):raise ValueError('Scene, calibration or object route mismatch')
    ch=dict(np.load(candidate/'human_parameters.npz'))
    if set(ch)!=set(h):raise ValueError('Parameter schema mismatch')
    for name,value in h.items():
        if ch[name].shape!=value.shape:raise ValueError('Parameter shape mismatch')
        if value.ndim and value.shape[0]==len(h['incam_body_pose']):value[frame]=ch[name][frame]
        elif not np.array_equal(value,ch[name]):raise ValueError('Non-temporal parameters differ')
    if not np.array_equal(c['faces'],seq['faces']):raise ValueError('Surface topology mismatch')
    seq['offsets'][frame]=c['offset'];pending.append((frame,c))
    records.append(dict(frame=frame,correction=str(correction),correction_sha256=sha(correction),candidate=str(candidate),parameters_sha256=sha(candidate/'human_parameters.npz')))
frames=sorted(r['frame'] for r in records)
if len(set(frames))!=len(frames) or frames!=list(range(frames[0],frames[-1]+1)):raise ValueError('Expected contiguous unique audited frames')
dst.mkdir(parents=True,exist_ok=False)
for item in src.iterdir():
    # Both files below are newly materialized outputs. Linking an existing
    # sequence here would make np.savez follow it and overwrite the source.
    if item.name in {'human_parameters.npz','assembled_surface_sequence.npz'} or item.name.endswith('_audit.json') or item.name.startswith('frame'):continue
    (dst/item.name).symlink_to(item.resolve(),target_is_directory=item.is_dir())
np.savez(dst/'human_parameters.npz',**h);np.savez(dst/'assembled_surface_sequence.npz',**seq)
receipt=dict(candidate_only=True,frame_range=[frames[0],frames[-1]],inputs=records,source=str(src),sequence_sha256=sha(a.sequence),timing_and_object_track_unchanged=True,continuous_audit_complete=False)
(dst/'assembly_receipt.json').write_text(json.dumps(receipt,indent=2))
scripts=Path(__file__).resolve().parent;rows=[]
for frame,c in sorted(pending):
    target=dst/f'frame{frame:04d}';target.mkdir();path=target/'surface_corrective.npz';np.savez(path,**c)
    for script,args in [('audit_demo_human_self.py',['--surface-correction',str(path)]),('audit_demo_human_scene_mesh.py',['--surface-correction',str(path)]),('audit_demo_human_grasp.py',[str(path)])]:
        subprocess.run([sys.executable,str(scripts/script),str(dst),*args],check=True)
    sa=json.loads((target/'human_self_intersection_audit.json').read_text());sc=json.loads((target/'human_scene_mesh_audit.json').read_text());co=json.loads((target/'human_grasp_contact_audit.json').read_text())
    passed=not(sa['frames_with_intersections'] or sc['worst'] or sc['triangle_box_interior_overlaps'] or sc['triangle_cylinder_interior_overlaps'] or not co['contact_geometry_pass'])
    rows.append(dict(frame=frame,passed=passed));(dst/'assembled_endpoint_audit.json').write_text(json.dumps(dict(complete=len(rows)==len(frames),frames=rows),indent=2))
    print('ASSEMBLED_ENDPOINT',frame,passed,flush=True)
if not all(r['passed'] for r in rows):raise RuntimeError('Merged endpoint failed audit')
playback=dst/'linear_playback';playback.mkdir()
(playback/'playback_progress.json').write_text(json.dumps(dict(source=str(dst),sequence=str(dst/'assembled_surface_sequence.npz'),transitions=[dict(frame=f,nodes=2) for f in frames[1:]],scope='Unmodified linear surface interpolation audit input only'),indent=2))
