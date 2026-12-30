"""Recheck every saved isolated-grasp state, rather than ten selected samples.

This audits hand/object and hand/self only. Fixture body/room exclusions remain
explicit and cannot establish a valid task body pose or full pickup.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['search','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clips',nargs='+',required=True);a=p.parse_args()
report=a.search/'report.json';raw=json.loads(report.read_text());assert raw['complete'] and raw['search_complete'];assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256'];b=json.loads(assets.read_text());refs=Path(b['reference_dir']);m=json.loads((refs/'manifest.json').read_text());rows=[]
for name in a.clips:
    case,=[v for v in raw['cases'] if v['clip']==name];f=a.search/case['data'];assert digest(f)==case['data_sha256'];c=next(v for v in m['clips'] if v['clip']==name);model=RegisteredModel(refs,c)
    with np.load(f) as z:t=z['time'];Q=z['qpos'];O=z['object_pose_wxyz'];names=z['joint_names'].tolist()
    def hand(n):return '_hand_' in n or n.endswith('_wrist_yaw_link') or n.endswith('_rubber_hand')
    events=[];sampled=0
    for stamp,q,obj in zip(t,Q,O):
        if stamp<.2:continue
        sampled+=1;model.pose(q,obj,names)
        for hit in model.collisions():
            if (hit['category']=='object_robot' and any(hand(n) for n in hit['bodies'])) or (hit['category']=='robot_robot' and all(hand(n) for n in hit['bodies'])):events.append(dict(time_s=float(stamp),**hit))
    hd=max([0.]+[v['depth_m'] for v in events if v['category']=='object_robot']);sd=max([0.]+[v['depth_m'] for v in events if v['category']=='robot_robot'])
    rows.append(dict(clip=name,source_case_sha256=digest(f),sampled_states=sampled,saved_trace_hz=1/float(np.median(np.diff(t))),maximum_hand_object_depth_m=hd,maximum_hand_self_depth_m=sd,screen_passed=hd<=.003 and sd<=.001,worst=sorted(events,key=lambda v:v['depth_m'],reverse=True)[:10]))
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(complete=True,source_report_sha256=digest(report),method=__doc__,clips=rows),indent=2));print([(v['clip'],v['sampled_states'],v['maximum_hand_object_depth_m']*1000,v['maximum_hand_self_depth_m']*1000,v['screen_passed']) for v in rows],flush=True)
