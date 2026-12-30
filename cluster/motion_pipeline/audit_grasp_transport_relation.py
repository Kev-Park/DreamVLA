"""Measure loaded wrist/object drift against an isolated safe-grasp witness."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','hold','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
case,=[c for c in raw['cases'] if c['clip']==a.clip and c['data']==a.case_data]
source=a.probe/case['data'];assert digest(source)==case['data_sha256']
hold=json.loads((a.hold/'report.json').read_text());assert hold['complete']
hc,=[c for c in hold['cases'] if c['clip']==a.clip]
assert hc['retained_fraction']>=.99 and hc['hand_geometry_screen_passed']
held=a.hold/hc['data'];assert digest(held)==hc['data_sha256']
b=json.loads(Path(raw['assets_path']).read_text());refs=Path(b['reference_dir'])
c=next(v for v in json.loads((refs/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
model=RegisteredModel(refs,c)
with np.load(held) as z:
    names=z['joint_names'].tolist();q=z['qpos'][-1];obj=z['object_pose_wxyz'][-1]
model.pose(q,obj,names,collisions=False);rotation=lambda poses:Rotation.from_quat(poses[..., [4,5,6,3]])
grip={};H=rotation(obj)
for side in c['active_hands']:
    wrist=model.m.body(side+'_wrist_yaw_link').id
    P=model.R@model.d.xpos[wrist]+model.t;B=Rotation.from_matrix(model.R@model.d.xmat[wrist].reshape(3,3))
    grip[side]=(H.inv().apply(P-obj[:3]),H.inv()*B)
rows={}
with np.load(source) as z:
    O=z['object_pose_wxyz'];R=rotation(O);t=z['time'];error=np.linalg.norm(O[:,:3]-z['reference_object'][:,:3],axis=-1)
    carry=(O[:,2]-O[0,2]>.08)&(error<.05)&(z['object_environment_contact_force'][:,2]<.1*c['mass_kg']*9.81)
    assert carry.any()
    for side,(position,orientation) in grip.items():
        j=raw['native_link_names'].index(side+'_wrist_yaw_link')
        P=R.inv().apply(z['native_link_position'][:,j]-O[:,:3]);W=Rotation.from_quat(z['native_link_quaternion_wxyz'][:,j][:,[1,2,3,0]])
        B=R.inv()*W;distance=np.linalg.norm(P-position,axis=-1);angle=(orientation.inv()*B).magnitude()
        first=np.flatnonzero(carry)[0]
        changing=np.linalg.norm(P-P[first],axis=-1)
        spin=(B[first].inv()*B).magnitude()
        rows[side]=dict(carry_samples=int(carry.sum()),first_unsupported_time_s=float(t[first]),isolated_position_object=position.tolist(),
            maximum_position_error_from_safe_grip_m=float(distance[carry].max()),median_position_error_from_safe_grip_m=float(np.median(distance[carry])),
            maximum_orientation_error_from_safe_grip_deg=float(np.rad2deg(angle[carry].max())),median_orientation_error_from_safe_grip_deg=float(np.rad2deg(np.median(angle[carry]))),
            maximum_drift_from_first_loaded_pose_m=float(changing[carry].max()),maximum_rotation_from_first_loaded_pose_deg=float(np.rad2deg(spin[carry].max())),
            time_of_maximum_position_error_s=float(t[np.flatnonzero(carry)[np.argmax(distance[carry])]]))
result=dict(complete=True,method=__doc__,clip=a.clip,source_case_sha256=digest(source),isolated_case_sha256=digest(held),hands=rows,not_a_pickup_approval=True,limitation='A stable isolated relation is a geometric/contact initialization, not proof that a fixed relation is feasible for the complete task.')
a.output.parent.mkdir(parents=True,exist_ok=True);assert not a.output.exists();a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
