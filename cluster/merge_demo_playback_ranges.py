"""Join complete audited human playback coverage, without changing trajectories."""
import argparse,json,hashlib,time,os
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('destination',type=Path);p.add_argument('--segment',nargs=3,action='append',required=True);a=p.parse_args()
out=a.destination.resolve();rows={};sources=[];common=None
for folder,first,last in a.segment:
 src=Path(folder).resolve();first,last=int(first),int(last)
 # Independent scene audits may live in a dedicated subdirectory so they
 # cannot overwrite the playback solver's receipts.
 audit_candidates=[src/'scene/human_scene_mesh_audit.json',src/'human_scene_mesh_audit.json']
 audit_path=next((q for q in audit_candidates if q.exists()),audit_candidates[0])
 while not audit_path.exists():
  active=False
  for proc in Path('/proc').glob('[0-9]*'):
   try:
    cmd=(proc/'cmdline').read_bytes().split(b'\0')
    if proc.stat().st_uid==os.getuid() and str(src).encode() in cmd and any(x.endswith((b'/audit_demo_human_scene_mesh.py',b'/repair_demo_human_playback.py')) for x in cmd):active=True
   except OSError:pass
  if not active:raise RuntimeError('Missing audit and no active auditor: '+str(src))
  print('WAITING_FOR_SCENE_AUDIT',src,flush=True);time.sleep(30)
  audit_path=next((q for q in audit_candidates if q.exists()),audit_candidates[0])
 audit=json.loads(audit_path.read_text());receipt=json.loads((src/'playback_progress.json').read_text())
 if 'triangle_cylinder_interior_overlaps' not in audit:raise ValueError('Scene audit predates triangle-cylinder checks; re-audit: '+str(src))
 if audit['worst'] or audit['triangle_box_interior_overlaps'] or audit['triangle_cylinder_interior_overlaps'] or audit['unsupported_collision_geoms']:raise ValueError('Scene audit did not pass: '+str(src))
 if Path(audit['playback_source']).resolve()!=src:raise ValueError('Scene audit provenance mismatch')
 identity=(receipt['source'],receipt['sequence'])
 if common is None:common=identity;seq=np.load(identity[1])
 if identity!=common:raise ValueError('Source or endpoint sequence mismatch')
 selected=[r for r in receipt['transitions'] if first<=r['frame']<=last]
 if [r['frame'] for r in selected]!=list(range(first,last+1)):raise ValueError('Incomplete range')
 for row in selected:
  f=row['frame']
  if f in rows or row['minimum_ccd_fraction']<1-1e-12 or not row['endpoints_unchanged'] or row['max_offset_m']>.02:raise ValueError('Duplicate or invalid transition')
  path=src/f'transition_{f:04d}.npz';sha=None
  if path.exists():
   z=np.load(path)
   if not np.array_equal(z['faces'],seq['faces']) or not np.allclose(z['offsets'][[0,-1]],seq['offsets'][f-1:f+1],atol=1e-7,rtol=0):raise ValueError('Changed endpoint/topology')
   sha=hashlib.sha256(path.read_bytes()).hexdigest()
  elif row['nodes']!=2:raise ValueError('Missing playback path')
  rows[f]=(row,path if path.exists() else None,sha)
 sources.append(dict(path=str(src),frames=[first,last],audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest()))
if sorted(rows)!=list(range(1,len(seq['frames']))):raise ValueError('Full trajectory coverage required')
out.mkdir(parents=True,exist_ok=False)
for f,(row,path,sha) in rows.items():
 if path is not None:(out/path.name).symlink_to(path)
(out/'playback_progress.json').write_text(json.dumps(dict(source=common[0],sequence=common[1],transitions=[rows[f][0] for f in sorted(rows)],candidate_only=True),indent=2))
(out/'merged_playback_audit.json').write_text(json.dumps(dict(full_frame_coverage=True,frame_count=len(seq['frames']),sources=sources,transition_sha256={str(f):v[2] for f,v in rows.items()},self_ccd_pass=True,sampled_scene_audits_pass=True,continuous_scene_collision_certified=False,visual_review_pending=True,viewer_promoted=False),indent=2))
print('FULL_HUMAN_PLAYBACK_ASSEMBLED_VISUAL_REVIEW_PENDING',flush=True)
