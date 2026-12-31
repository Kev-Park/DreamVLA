"""Shadow-check recorded poses with exported native hand hulls; never alter a gate."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['search','cooked','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--case-data',required=True);a=p.parse_args();r=json.loads((a.search/'report.json').read_text());assert r['complete']
    acquisition='acquisition_cases' in r
    case,=[c for c in r['acquisition_cases'] if c['data']==a.case_data] if acquisition else [c for c in r['cases'] if c['data']==a.case_data]
    file=a.search/a.case_data;assert digest(file)==case['data_sha256'];assets=Path(r['assets_path']);assert digest(assets)==r['assets_sha256'];refs=Path(json.loads(assets.read_text())['reference_dir']);clip=copy.deepcopy(next(c for c in json.loads((refs/'manifest.json').read_text())['clips'] if c['clip']==case['clip']))
    clip['native_cooked_hand_collision']=dict(path=str(a.cooked.resolve()),sha256=digest(a.cooked));m=RegisteredModel(refs,clip)
    with np.load(file) as z:data={k:z[k].copy() for k in z.files}
    hands=set(row['body'] for row in json.loads(a.cooked.read_text())['rows']);depth=[];self_depth=[];pairs=[]
    for i in range(len(data['time'])):
        m.pose(data['qpos'][i],data['object_pose_wxyz'][i],data['joint_names'].tolist());hits=m.collisions()
        contacts=[h for h in hits if h['category']=='object_robot' and any(b in hands for b in h['bodies'])];depth.append(max([h['depth_m'] for h in contacts]+[0.]));pairs.append(max(contacts,key=lambda h:h['depth_m']) if contacts else None)
        self_depth.append(max([h['depth_m'] for h in hits if h['category']=='robot_robot' and all(b in hands for b in h['bodies'])]+[0.]))
    filters=r['object_contact_filter_bodies'] if acquisition else r['robot_contact_filter_bodies']
    take=np.array([n in hands for n in filters]);assert take.any()
    depth=np.array(depth);self_depth=np.array(self_depth);sdk=np.maximum(0.,-data['native_contact_min_separation'][:,take]).max(axis=1);i=int(depth.argmax());j=int(sdk.argmax());dt=np.diff(data['time']);velocity=np.diff(data['qpos'][:,7:],axis=0)/dt[:,None]
    a.output.mkdir(parents=True,exist_ok=False);np.savez(a.output/'depths.npz',time=data['time'],native_cooked_pose_hand_depth_m=depth,native_cooked_pose_self_depth_m=self_depth,recorded_sdk_depth_m=sdk)
    result=dict(complete=True,accepted=False,training_gate_passed=False,qualification_rule_unchanged=True,method=__doc__,scope=('Isolated acquisition/retention' if acquisition else 'Full recorded pickup')+', prescribed body; hand-only measurements exclude room/non-hand geometry. Not a full mechanical or free-body execution certificate.',source_native_report_sha256=digest(a.search/'report.json'),source_state_sha256=digest(file),native_cooked_hulls_sha256=digest(a.cooked),maximum_cooked_pose_hand_depth_m=float(depth.max()),maximum_cooked_pose_hand_self_depth_m=float(self_depth.max()),maximum_recorded_sdk_depth_m=float(sdk.max()),maximum_pose_depth_time_s=float(data['time'][i]),maximum_pose_depth_contact=pairs[i],sdk_peak_time_s=float(data['time'][j]),cooked_pose_depth_at_sdk_peak_m=float(depth[j]),maximum_joint_step_rad=float(abs(np.diff(data['qpos'][:,7:],axis=0)).max()),maximum_joint_velocity_rad_s=float(abs(velocity).max()),retained_fraction=case.get('retained_fraction'),required_hand_contact_fraction=case.get('required_hand_contact_fraction',case.get('both_required_hands_contact_fraction_during_lift')),sample_rate_hz=float(1/np.median(dt)))
    (a.output/'report.json').write_text(json.dumps(result,indent=2));print('COOKED_NATIVE_CONTACT_SHADOW',result['maximum_cooked_pose_hand_depth_m'],result['maximum_recorded_sdk_depth_m'],flush=True)


if __name__=='__main__':main()
