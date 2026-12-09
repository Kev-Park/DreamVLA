"""Expose unchanged linear segments for independent scene/CCD re-auditing.

Select only segments passing a completed self-continuity report. This manifest
does not promote a clip, certify scene clearance, or change any source arrays.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('audit',type=Path);p.add_argument('destination',type=Path)
a=p.parse_args();audit=json.loads(a.audit.read_text())
if not audit['complete']:raise ValueError('Continuity audit is still incomplete')
source=Path(audit['source']).resolve();sequence=Path(audit['sequence']).resolve()
z=np.load(sequence)
if not np.array_equal(z['frames'],np.arange(len(z['frames']))):raise ValueError('Invalid sequence frame layout')
seen={};rows=[]
for row in audit['frames']:
    frame=int(row['frame'])
    if frame in seen:raise ValueError('Duplicate frame in continuity report')
    seen[frame]=row
    if row.get('linear_segment_pass') is not True:continue
    if not 0<frame<len(z['frames']) or frame-1 not in seen:raise ValueError('Missing predecessor')
    if row['endpoint_intersection'] or seen[frame-1]['endpoint_intersection']:raise ValueError('Intersecting endpoint')
    maximum=float(np.linalg.norm(z['offsets'][frame-1:frame+1],axis=-1).max())
    if not np.isfinite(maximum) or maximum>.02:raise ValueError('Invalid surface displacement')
    rows.append(dict(frame=frame,nodes=2,max_offset_m=maximum,
        minimum_ccd_fraction=row['certified_linear_fraction'],endpoints_unchanged=True,
        scene_checked=False))
if not rows:raise ValueError('No previously clear segments to audit')
paths=[a.audit.resolve(),sequence,source/'human_parameters.npz',Path(__file__).resolve()]
receipt=dict(source=str(source),sequence=str(sequence),transitions=rows,
    candidate_only=True,independent_scene_and_ccd_reaudit_required=True,
    full_frame_coverage=False,input_sha256={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in paths})
a.destination.mkdir(parents=True,exist_ok=False)
(a.destination/'playback_progress.json').write_text(json.dumps(receipt,indent=2))
print('UNCHANGED_LINEAR_SEGMENTS_FOR_REAUDIT',len(rows),flush=True)
