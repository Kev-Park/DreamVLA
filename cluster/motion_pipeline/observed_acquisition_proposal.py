"""Export a safe loaded pose and observed OPEN acquisition as unqualified targets.

A failed prefix is retained as evidence, never inherited as a certificate. This
exchanges only object-relative wrists/fingers/commands. Donor root/body placement
does not become a task motion, and the all-six native training gate is unchanged.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest,object_frame_bounds


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['search','references','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case-data',required=True);a=p.parse_args()
    receipt=a.search/'report.json';r=json.loads(receipt.read_text())
    assert r['complete'] and r['search_complete'] and r['protocol']=='hold'
    case,=[c for c in r['acquisition_cases'] if c['data']==a.case_data]
    assert case['native_acquisition_initialized_open'] and case['retained_fraction']>=.95 and case['required_hand_contact_fraction']>=.98
    raw=a.search/a.case_data;assert digest(raw)==case['data_sha256']
    assets=Path(r['assets_path']);assert digest(assets)==r['assets_sha256']
    source_refs=Path(json.loads(assets.read_text())['reference_dir'])
    source=next(c for c in json.loads((source_refs/'manifest.json').read_text())['clips'] if c['clip']==case['clip'])
    sm=RegisteredModel(source_refs,source)
    target=next(c for c in json.loads((a.references/'manifest.json').read_text())['clips'] if c['clip']==case['clip'])
    tm=RegisteredModel(a.references,target);_,_,objects,names=tm.load()
    with np.load(raw) as z:data={k:z[k].copy() for k in z.files}
    np.testing.assert_array_equal(data['joint_names'],names)
    filters=r['object_contact_filter_bodies'];force=np.linalg.norm(data['object_hand_contact_force'],axis=-1)
    hand=lambda b:'_hand_' in b or b.endswith('_wrist_yaw_link')
    candidates=[]
    for i in np.flatnonzero(data['time']>=.5):
        if np.maximum(0.,-data['native_contact_min_separation'][i]).max()>.003:continue
        if np.linalg.norm(data['object_pose_wxyz'][i,:3]-data['expected_object_pose_wxyz'][i,:3])>.03:continue
        sm.pose(data['qpos'][i],data['object_pose_wxyz'][i],names);hits=sm.collisions()
        depth=max([0.]+[h['depth_m'] for h in hits if h['category']=='object_robot' and any(hand(b) for b in h['bodies'])])
        self_depth=max([0.]+[h['depth_m'] for h in hits if h['category']=='robot_robot' and all(hand(b) for b in h['bodies'])])
        if depth>.001 or self_depth>1e-6:continue
        digits={s:[d for d in ['thumb','index','middle','palm'] if force[i,[j for j,n in enumerate(filters) if (n==s+'_wrist_yaw_link' if d=='palm' else n.startswith(s+'_hand_'+d+'_'))]].sum()>.1 and sm.gaps(sm.hands[s][d])['gap_m']<=.003] for s in source['active_hands']}
        if not all(digits.values()):continue
        v=data['object_velocity'][i];candidates.append((float(np.linalg.norm(v[:3])+.05*np.linalg.norm(v[3:])),int(i),digits,depth))
    assert candidates,'No independently safe loaded state; no proposal exported'
    score,index,digits,depth=min(candidates,key=lambda c:c[0]);q=data['qpos'][index].copy();obj=data['object_pose_wxyz'][index]
    sm.pose(q,obj,names,collisions=False);tm.pose(q,objects[0],names,collisions=False)
    np.testing.assert_allclose(object_frame_bounds(sm,obj),object_frame_bounds(tm,objects[0]),atol=1e-6,rtol=0.,err_msg='This path transfer requires identical object geometry')
    A=Rotation.from_quat(obj[[4,5,6,3]]);B=Rotation.from_quat(objects[0,[4,5,6,3]]);C=B*A.inv()
    pose=q.copy();pose[:3]=objects[0,:3]+C.apply(q[:3]-obj[:3]);pose[3:7]=(C*Rotation.from_quat(q[[4,5,6,3]])).as_quat()[[3,0,1,2]]
    command=data['finger_target_applied'][-1].copy()
    requested=data['finger_command_reference'];movement=np.flatnonzero(abs(requested-requested[0]).max(axis=1)>1e-4);assert len(movement)
    first=max(0,int(movement[0])-2);ids=np.arange(first,index+1)
    wrist={}
    for side in source['active_hands']:
        points=[];rotations=[]
        body=sm.m.body(side+'_wrist_yaw_link').id
        for i in ids:
            sm.pose(data['qpos'][i],data['object_pose_wxyz'][i],names,collisions=False)
            O=Rotation.from_quat(data['object_pose_wxyz'][i,[4,5,6,3]])
            points.append(O.inv().apply(sm.R@sm.d.xpos[body]+sm.t-data['object_pose_wxyz'][i,:3]))
            rotations.append(O.inv().as_matrix()@sm.R@sm.d.xmat[body].reshape(3,3))
        wrist[side+'_position_object']=np.array(points);wrist[side+'_rotation_object']=np.array(rotations)
    a.output.mkdir(parents=True,exist_ok=False)
    state=a.output/(case['clip']+'.npz');np.savez(state,qpos=pose[None],object_pose_wxyz=objects[:1],finger_target=command,joint_names=np.array(names))
    path=a.output/'observed_acquisition.npz'
    np.savez(path,time=data['time'][ids]-data['time'][first],finger_physical=data['qpos'][ids,36:],finger_motor=data['finger_target_applied'][ids],**wrist)
    measured=dict(method='Safe selected loaded pose only; whole acquisition remains unqualified',maximum_nominal_load_contact_m=.001,observed_selected_pose_contact_m=depth,source_native_report=str(receipt.resolve()),source_native_report_sha256=digest(receipt),source_native_state=str(raw.resolve()),source_native_state_sha256=digest(raw),source_frame=index,source_static_only=False,final_native_hand_limit_m=.003,qualification_inherited=False)
    source_failed=not case['native_acquisition_hand_screen_passed']
    doc=dict(schema='geometric_grip_initialization_v1',clip=case['clip'],qualified=False,state_file=str(state.resolve()),state_sha256=digest(state),required_contact_digits=digits,measured_loaded_contact_reference=measured,
        source_native_report=str(receipt.resolve()),source_native_report_sha256=digest(receipt),source_native_state=str(raw.resolve()),source_native_state_sha256=digest(raw),source_frame=index,selection_score=score,
        source_full_acquisition_screen_failed=source_failed,source_full_acquisition_metrics=case,
        observed_acquisition_path=dict(path=str(path.resolve()),sha256=digest(path),duration_s=float(data['time'][index]-data['time'][first]),source_first_frame=first,source_last_frame=index,object_relative_wrists_only=True,donor_body_and_root_not_transferred=True,unqualified=True),
        scope=__doc__,full_pickup_validated=False,training_gate_passed=False)
    (a.output/(case['clip']+'.json')).write_text(json.dumps(doc,indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,proposal=doc),indent=2));print('OBSERVED_ACQUISITION_PROPOSAL',index,depth,source_failed,flush=True)


if __name__=='__main__':main()
