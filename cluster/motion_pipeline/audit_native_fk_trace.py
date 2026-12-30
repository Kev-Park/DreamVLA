"""Check that recorded joint/root states reproduce measured native link poses.

An independent observation audit, not a manipulation-success test. It can expose
articulation state/transform inconsistency that would invalidate a geometric
collision report reconstructed from root/joint state alone.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','references','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--case-data',required=True);a=p.parse_args()
r=json.loads((a.probe/'report.json').read_text());assert r['complete']
c=next(x for x in r['cases'] if x['data']==a.case_data);file=a.probe/c['data'];assert digest(file)==c['data_sha256']
meta=next(x for x in json.loads((a.references/'manifest.json').read_text())['clips'] if x['clip']==c['clip']);assert meta['reference_sha256']==c['reference_sha256']
m=RegisteredModel(a.references,meta);z=np.load(file);names=z['joint_names'].tolist();rows=[]
for i in range(0,len(z['time']),10):
 m.pose(z['qpos'][i],z['object_pose_wxyz'][i],names,collisions=False)
 for j,n in enumerate(r['native_link_names']):
  try:b=m.m.body(n).id
  except KeyError:continue
  position=m.R@m.d.xpos[b]+m.t;basis=m.R@m.d.xmat[b].reshape(3,3);native=Rotation.from_quat(z['native_link_quaternion_wxyz'][i,j,[1,2,3,0]])
  rows.append(dict(time_s=float(z['time'][i]),body=n,position_error_m=float(np.linalg.norm(position-z['native_link_position'][i,j])),orientation_error_rad=float((Rotation.from_matrix(basis).inv()*native).magnitude())))
a.output.mkdir(parents=True,exist_ok=False);out=dict(complete=True,method=__doc__,case_data=a.case_data,raw_data_sha256=digest(file),raw_report_sha256=digest(a.probe/'report.json'),reference_sha256=c['reference_sha256'],samples=len(rows),maximum_position_error_m=max(x['position_error_m'] for x in rows),maximum_orientation_error_rad=max(x['orientation_error_rad'] for x in rows),worst=sorted(rows,key=lambda x:x['position_error_m'],reverse=True)[:30],policy_evaluated=False)
(a.output/'report.json').write_text(json.dumps(out,indent=2));print('NATIVE_FK_TRACE',out['maximum_position_error_m'],out['maximum_orientation_error_rad'],out['worst'][:3])
