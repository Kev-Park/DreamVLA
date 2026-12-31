"""Recruit a nearby unengaged digit before relieving a loaded finger.

Use actual loaded-hand geometry to select a nearby auxiliary digit and its
most effective coordinate. Acquire auxiliary contact while still supported,
then test both signs of primary-digit relief after acquisition. Body, physical pose prior, scene,
object and native gains/limits remain unchanged. This is an unqualified
full-task search, not a force-control certificate or a policy modification.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess

import numpy as np

from .prepare_native_contact_command_bank import smooth, bounded_local_offset
from .reference_diagnostics import RegisteredModel, digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['probe','audit','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'] and not raw['disabled_colliders']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data]
    trace=a.probe/a.case_data;assert digest(trace)==case['data_sha256']
    audit=json.loads(a.audit.read_text());assert audit['task_motion_screen_passed'] and audit['raw_data_sha256']==digest(trace)
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256']
    bundle=json.loads(assets.read_text());refs=Path(bundle['reference_dir'])
    manifest=json.loads((refs/'manifest.json').read_text());assert digest(refs/'manifest.json')==raw['reference_manifest_sha256']
    clip=next(v for v in manifest['clips'] if v['clip']==a.clip)
    reference=refs/clip['reference'];assert digest(reference)==case['reference_sha256']==clip['reference_sha256']
    model=RegisteredModel(refs,clip);t,Q,O,names=model.load()
    with np.load(reference) as z:base=z['finger_joint_positions'].copy();finger_names=z['finger_joint_names'].tolist()
    with np.load(a.audit.parent/'support_contact_masks.npz') as z:carry=z['unsupported_carry']&~z['actual_support']&z['required_hand_contact']
    with np.load(trace) as z:
        stamps=z['time'].copy();depth=np.maximum(0.,-z['native_contact_min_separation'])
        hand=np.array([any(n.startswith(s+'_hand_') for s in clip['active_hands']) for n in raw['robot_contact_filter_bodies']])
        ranked=np.where(carry[:,None]&hand[None],depth,0.)
        frame,column=np.unravel_index(ranked.argmax(),ranked.shape);assert ranked[frame,column]>.003
        q=z['qpos'][frame].copy();obj=z['object_pose_wxyz'][frame].copy()
        forces=np.linalg.norm(z['object_robot_force'][frame],axis=-1)
        force_history=np.linalg.norm(z['object_robot_force'],axis=-1)
    body=raw['robot_contact_filter_bodies'][column];side,suffix=body.split('_hand_');primary=suffix.split('_')[0]
    nearby=[];gradient_records={}
    for digit in ['thumb','index','middle']:
        geoms=model.hands[side][digit];model.pose(q,obj,names,collisions=False)
        gap=model.gaps(geoms,distance_limit=1.)['gap_m'];grad=[]
        for j,n in enumerate(finger_names):
            if not n.startswith(side+'_hand_'+digit+'_'):continue
            v=q.copy();v[36+j]+=.0001;model.pose(v,obj,names,collisions=False)
            grad.append((j,(model.gaps(geoms,distance_limit=1.)['gap_m']-gap)/.0001))
        gradient_records[digit]=dict(gap_m=gap,joint_gap_gradients_m_per_rad={finger_names[j]:float(g) for j,g in grad})
        if digit==primary:primary_joint,primary_gradient=max(grad,key=lambda v:abs(v[1]))
        elif .001<gap<.015:
            load=float(forces[[j for j,n in enumerate(raw['robot_contact_filter_bodies']) if n.startswith(side+'_hand_'+digit+'_')]].sum())
            if load<.1:nearby.append((gap,digit,grad))
    assert nearby,'No nearby unloaded digit: use a new grasp topology instead of blind command offsets'
    gap,auxiliary,grad=min(nearby,key=lambda v:v[0]);aux_joint,aux_grad=max(grad,key=lambda v:abs(v[1]))
    assert abs(aux_grad)>.005 and abs(primary_gradient)>.005
    closing_sign=-float(np.sign(aux_grad))
    anchor=float(clip['retained_native_grasp']['anchor_time_s'])
    unsafe=carry&(depth[:,column]>.003);first=float(stamps[np.flatnonzero(unsafe)[0]])
    side_columns=[j for j,n in enumerate(raw['robot_contact_filter_bodies']) if n.startswith(side+'_hand_')]
    touch=force_history[:,side_columns].sum(-1)>.1
    width=max(1,int(round(.05/np.median(np.diff(stamps)))))
    runs=np.flatnonzero(np.convolve(touch.astype(int),np.ones(width,dtype=int),'valid')==width);assert len(runs)
    first_contact=float(stamps[runs[0]])
    begin=max(0.,first_contact-.6);primary_begin=max(anchor,first-.5)
    opening=clip['contact_release_evidence']['finger_opening_interval_frames'][0]/30
    assert primary_begin+.35<opening
    aux_weight=smooth((t-begin)/.4)*(1-smooth((t-opening)/.15))
    primary_weight=smooth((t-primary_begin)/.35)*(1-smooth((t-opening)/.15))
    limits=raw['finger_target_limits_rad'];np.testing.assert_array_equal(finger_names,limits['names'])
    lower,upper=np.array(limits['lower']),np.array(limits['upper'])
    grid=[(x,y) for x in [-.1,-.05,0.,.05,.1] for y in [0.,.05,.1,.15,.2,.3]]
    grid.append((0.,0.));baseline_slot=int(case['env_id'])//len(manifest['clips']);grid.insert(baseline_slot,(0.,0.));assert len(grid)==32
    a.output.mkdir(parents=True,exist_ok=False);bank=a.output/'motor_references';bank.mkdir();profiles=[];records=[]
    for i,(primary_delta,aux_amount) in enumerate(grid):
        values=bounded_local_offset(base,[aux_joint],[closing_sign],aux_amount,aux_weight,lower,upper)
        values=bounded_local_offset(values,[primary_joint],[float(np.sign(primary_delta))],abs(primary_delta),primary_weight,lower,upper)
        np.testing.assert_array_equal(values[t<=begin],base[t<=begin]);np.testing.assert_array_equal(values[t>=opening+.15],base[t>=opening+.15])
        rest=[j for j in range(14) if j not in [primary_joint,aux_joint]];np.testing.assert_array_equal(values[:,rest],base[:,rest])
        if primary_delta==0. and aux_amount==0.:path=reference.resolve()
        else:
            path=bank/f'variant{i}.npz';np.savez(path,time=t,finger_joint_positions=values,finger_joint_names=np.array(finger_names))
        spec=dict(path=str(path.resolve()),sha256=digest(path),label=f'share_{primary_delta}_{aux_amount}')
        profile=copy.deepcopy(case['profile']);assert profile.get('playback_rate',1.)==1. and not any(profile.get(k,0.) for k in ['diagnostic_body_feedback_gain','diagnostic_preload_scale'])
        profile.update(label=spec['label'],parameters=[0.]*8,finger_reference_variants={a.clip:spec});profiles.append(profile)
        records.append(dict(profile=i,primary_delta_rad=primary_delta,auxiliary_closing_delta_rad=aux_amount*closing_sign,reference=spec))
    bundle['pickup_probe']=dict(profiles=profiles,search_rounds=1);bundle.pop('full_pickup_validation',None)
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    evidence=dict(method=__doc__,source_native_path=str(trace.resolve()),source_native_sha256=digest(trace),source_audit_sha256=digest(a.audit),source_native_report_sha256=digest(a.probe/'report.json'),source_reference_sha256=digest(reference),
                  selected_primary_joint=finger_names[primary_joint],selected_auxiliary_joint=finger_names[aux_joint],auxiliary_closing_sign=closing_sign,
                  geometry_linearization=gradient_records,measured_source_time_s=float(stamps[frame]),first_measured_hand_contact_s=first_contact,auxiliary_onset_s=begin,primary_onset_s=primary_begin,commands_restored_by_s=opening+.15,
                  baseline_original_slot=baseline_slot,variants=records,requires_materialization_and_fresh_zero_residual_replay=True,
                  generator_sha256=digest(Path(__file__)),generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2))
    print('DIGIT_LOAD_SHARING_BANK',a.clip,primary,auxiliary,finger_names[aux_joint],closing_sign,flush=True)


if __name__=='__main__':main()
