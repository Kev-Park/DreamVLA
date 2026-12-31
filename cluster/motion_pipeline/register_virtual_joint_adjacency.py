"""Attribute virtual ankle-marker/own-foot adjacency in the planning model.

The production USD has no virtual marker prims. These jointless one-centimeter
spheres are not additional robot parts. Exclude only their own-foot self pairs;
retain their scene/object tests, all real meshes and every native physics shape.
No joint trajectory, object track, simulation geometry or policy is changed.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from pxr import Usd
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit

p=argparse.ArgumentParser(description=__doc__)
for k in ['worker','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',help='Select one clip from an existing multi-clip bundle; other references stay byte-identical')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
source=a.worker/'references';manifest=json.loads((source/'manifest.json').read_text())
assert a.clip or len(manifest['clips'])==1
c=next(v for v in manifest['clips'] if v['clip']==a.clip) if a.clip else manifest['clips'][0];m=RegisteredModel(source,c);clock,Q,O,names=m.load();native_file=Path(json.loads(Path(c['kinematic_calibration']['path']).read_text())['robot_usd']);stage=Usd.Stage.Open(str(native_file));prims=list(Usd.PrimRange(stage.GetDefaultPrim(),Usd.TraverseInstanceProxies()));pairs=[]
for side in ['left','right']:
 for k in [1,2]:
  name=f'{side}_ankle_intermediate_{k}_link'
  if name not in [m.m.body(b).name for b in range(m.m.nbody)]:continue
  native=[str(p.GetPath()) for p in prims if name in str(p.GetPath()).split('/')];assert not native
  pairs.append(dict(bodies=[name,side+'_ankle_roll_link'],native_marker_prims=native))
assert pairs
evidence=dict(complete=True,method=__doc__,source_scene=str(m.scene),source_scene_sha256=digest(m.scene),native_robot=str(native_file),native_robot_sha256=digest(native_file),virtual_marker_joint_pairs=pairs,native_physics_changed=False,visual_geometry_removed=False)
file=a.output/'joint_adjacency_evidence.json';file.write_text(json.dumps(evidence,indent=2));new=copy.deepcopy(manifest);next(v for v in new['clips'] if v['clip']==c['clip'])['planning_joint_adjacency']=dict(path=str(file.resolve()),sha256=digest(file));new['status']='Native-correspondence planning correction; pickup still pending'
for clip in new['clips']:(refs/clip['reference']).symlink_to((source/clip['reference']).resolve())
(refs/'manifest.json').write_text(json.dumps(new,indent=2));corrected=RegisteredModel(refs,next(v for v in new['clips'] if v['clip']==c['clip']));metrics={};cases=[]
for label,model in [('parent',m),('candidate',corrected)]:
 metrics[label]=audit(model,clock,Q,O,names,True);path=states/(c['clip']+'_'+label+'.npz');np.savez(path,time=clock,qpos=Q,object_pose_wxyz=O,joint_names=np.array(names));cases.append(dict(clip=c['clip'],label=label,motion=int(c['clip'][-2:]),data=path.name,data_sha256=digest(path),kinematic_calibration=c['kinematic_calibration'],termination=['Identical motion; virtual joint adjacency audited; pickup pending']))
old=json.loads((a.worker/'report.json').read_text());assert old['complete'];report=dict(old,accepted=False,executable=False,comparison_parent='initialization candidate',clips=[dict(clip=c['clip'],metrics=metrics)],planning_joint_adjacency=evidence,source_report_sha256=digest(a.worker/'report.json'))
(a.output/'report.json').write_text(json.dumps(report,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));print('JOINT_ADJACENCY_REGISTERED',c['clip'],metrics['parent']['collision_240hz']['maximum_depth_m'],metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)
if (a.worker/'bundle.json').exists():
 bundle=json.loads((a.worker/'bundle.json').read_text());bundle['reference_dir']=str(refs.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
