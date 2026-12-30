"""Transfer only a measured isolated grip to a closely matching object.

Map measured contact-region centers between registered object bounds, preserving
the metric wrist-to-contact offset and hand shape. Refit the wrists by IK and
keep physical finger poses distinct from their tested motor commands. The
result is an isolated screening fixture: its body pose is not a motion or an
executable/support-valid robot reference. Recipient native validation is required.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest,object_frame_bounds

p=argparse.ArgumentParser(description=__doc__)
for k in ['search','target-assets','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--source-clip',required=True);p.add_argument('--target-clip',required=True);a=p.parse_args()
raw=json.loads((a.search/'report.json').read_text());assert raw['complete'] and raw['search_complete'];case=next(c for c in raw['cases'] if c['clip']==a.source_clip)
assert case['retained_fraction']>=.95 and case['hand_geometry_screen_passed']
file=a.search/case['data'];assert digest(file)==case['data_sha256'];source_assets=Path(raw['assets_path']);assert digest(source_assets)==raw['assets_sha256'];sb=json.loads(source_assets.read_text());sr=Path(sb['reference_dir']);sc=next(c for c in json.loads((sr/'manifest.json').read_text())['clips'] if c['clip']==a.source_clip)
with np.load(file) as z:
    q=z['qpos'][-1].copy();q[36:]=np.median(z['qpos'][-10:,36:],axis=0);obj=z['object_pose_wxyz'][-1].copy();command=z['finger_target'].copy();names=z['joint_names'].tolist()
b=json.loads(a.target_assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.target_clip)
assert sc['active_hands']==c['active_hands'] and sc['kinematic_calibration']==c['kinematic_calibration']
source=RegisteredModel(sr,sc);source.pose(q,obj,names);bounds=object_frame_bounds(source,obj);center=bounds.mean(0)
target=RegisteredModel(refs,c);clock,old,O,n=target.load();assert names==n;at=c['contact_interval'][0];target_obj=O[at].copy();target.pose(old[at],target_obj,names);new_bounds=object_frame_bounds(target,target_obj);new_center=new_bounds.mean(0);scale=(new_bounds[1]-new_bounds[0])/(bounds[1]-bounds[0]);assert abs(scale-1.).max()<.05,'Different geometry requires a new grasp search'
# A recipient acquisition frame can still rest on the global floor. The hold
# fixture withdraws its temporary plate, but the fall-catch floor remains.
# Raise the complete isolated pair, never the eventual task reference, so a
# retention test actually loads the hands after that plate withdraws.
original_target_obj=target_obj.copy()
initial_bottom=min(float(target.vertices(g)[:,2].min()) for g in target.object_geoms)
isolated_height_shift=max(0.,.5-initial_bottom);target_obj[2]+=isolated_height_shift
A=Rotation.from_quat(obj[[4,5,6,3]]);B=Rotation.from_quat(target_obj[[4,5,6,3]]);goals={};regions={}
for side in c['active_hands']:
    source.pose(q,obj,names);body=source.m.body(side+'_wrist_yaw_link').id;pw=source.R@source.d.xpos[body]+source.t;Bw=source.R@source.d.xmat[body].reshape(3,3);points=[]
    for digit in ['thumb','index','middle','palm']:
        gap=source.gaps(source.hands[side][digit])
        if gap['gap_m']<.004:points.append(A.inv().apply(np.array(gap['witness_world'][1])-obj[:3]))
    assert points,'No measured source contact region'
    contact=np.mean(points,axis=0);mapped=new_center+(contact-center)*scale;offset=A.inv().apply(pw-obj[:3])-contact
    goals[side]=(target_obj[:3]+B.apply(mapped+offset),B.as_matrix()@A.as_matrix().T@Bw);regions[side]=dict(source_contact_region_object=contact.tolist(),target_contact_region_object=mapped.tolist(),metric_wrist_offset_object=offset.tolist())
C=B*A.inv();q[:3]=target_obj[:3]+C.apply(q[:3]-obj[:3]);q[3:7]=(C*Rotation.from_quat(q[[4,5,6,3]])).as_quat()[[3,0,1,2]];ik={}
for side,(position,basis) in goals.items():
    cols=7+np.array([j for j,n in enumerate(names[:29]) if n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])]);joints=np.array([target.m.joint(names[j-7]).id for j in cols]);dofs=target.m.jnt_dofadr[joints];lo,hi=target.m.jnt_range[joints].T;prior=q[cols].copy();body=target.m.body(side+'_wrist_yaw_link').id;pgoal=target.R.T@(position-target.t);Bgoal=target.R.T@basis
    def value(v,jac=False):
        probe=q.copy();probe[cols]=v;target.pose(probe,target_obj,names,collisions=False)
        if jac:
            P,Aa=np.zeros((2,3,target.m.nv));mj.mj_jacBody(target.m,target.d,P,Aa,body);return np.vstack([1000*P[:,dofs],-100*Aa[:,dofs],.001*np.eye(len(v))])
        return np.r_[1000*(target.d.xpos[body]-pgoal),100*Rotation.from_matrix(Bgoal@target.d.xmat[body].reshape(3,3).T).as_rotvec(),.001*(v-prior)]
    fit=least_squares(value,np.clip(prior,lo+1e-9,hi-1e-9),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=100,ftol=1e-11,xtol=1e-11,gtol=1e-11);q[cols]=fit.x;value(fit.x);ik[side]=dict(position_error_m=float(np.linalg.norm(target.d.xpos[body]-pgoal)),orientation_error_rad=float(Rotation.from_matrix(Bgoal@target.d.xmat[body].reshape(3,3).T).magnitude()))
assert max(v['position_error_m'] for v in ik.values())<.0005
a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();new=copy.deepcopy(manifest)
evidence=dict(method=__doc__,source_search_report_sha256=digest(a.search/'report.json'),source_case_sha256=digest(file),source_object_bounds=bounds.tolist(),target_object_bounds=new_bounds.tolist(),bound_scale=scale.tolist(),contact_region_transfer=regions,ik=ik,isolated_world_height_shift_m=isolated_height_shift,recipient_source_object_pose_wxyz=original_target_obj.tolist(),initial_fixture_floor_clearance_m=initial_bottom+isolated_height_shift,task_reference_unchanged=True,requires_recipient_native_grasp_and_full_pickup_validation=True)
for v in new['clips']:
    f=refs/v['reference'];out=outrefs/v['reference']
    if v['clip']!=a.target_clip:out.symlink_to(f.resolve());continue
    with np.load(f) as z:data={k:z[k].copy() for k in z.files}
    assert 'finger_physical_joint_positions' not in data,'Use the physical planning source before motor export'
    count=len(data['time']);data.update(root_pose_wxyz=np.tile(q[:7],(count,1)),body_joint_positions=np.tile(q[7:36],(count,1)),finger_joint_positions=np.tile(q[36:],(count,1)),object_pose_wxyz=np.tile(target_obj,(count,1)));np.savez(out,**data);v.update(reference_sha256=digest(out),isolated_grip_transfer=evidence)
(outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b.pop('grasp_search_geometry',None);b['grasp_control_proposals']=[dict(clip=c['clip'],parameters=[0.]*8) for c in new['clips']];b['grasp_motor_reference_overrides']={a.target_clip:command.tolist()};b['grasp_search_robustness']=dict(method='Six-dimensional recipient load-disturbance screening');b['static_fixture_provenance']=dict(method=__doc__,screen_clip=a.target_clip,source_case_sha256=digest(file),body_support_validated=False);(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,isolated_grip_transfer=evidence),indent=2));print('ISOLATED_GRIP_TRANSFER',a.source_clip,a.target_clip,evidence,flush=True)
