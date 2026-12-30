"""Seed a preshape search with measured native grips as positive controls.

Transfer object-relative wrist frames and separate physical/motor finger states
only between identical native geometries. Preserve existing generated templates
and immutable task/fixture references. New native loading and full task retargeting
remain mandatory; a donor's task or body-pose acceptance is never inherited.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--searches',type=Path,nargs='+',required=True);p.add_argument('--clips',nargs='+',required=True);a=p.parse_args();assert len(a.searches)==len(a.clips)
b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());root=Path(b['grasp_search_geometry']['template_root']);selected={};provenance=[];settling=[]
for search,clip in zip(a.searches,a.clips):
    rp=search/'report.json';raw=json.loads(rp.read_text());assert raw['complete'] and raw['search_complete'];case,=[v for v in raw['cases'] if v['clip']==clip];assert case['retained_fraction']>=.95 and case['hand_geometry_screen_passed']
    settling.append(float(raw['hold_preload']['duration_s']))
    f=search/case['data'];assert digest(f)==case['data_sha256'];source_assets=Path(raw['assets_path']);assert digest(source_assets)==raw['assets_sha256'];sb=json.loads(source_assets.read_text());sr=Path(sb['reference_dir']);sc=next(v for v in json.loads((sr/'manifest.json').read_text())['clips'] if v['clip']==clip);c=next(v for v in manifest['clips'] if v['clip']==clip);assert sc['kinematic_calibration']==c['kinematic_calibration'] and sc['active_hands']==c['active_hands']
    sa=next(v for v in sb['clips'] if v['clip']==clip);ta=next(v for v in b['clips'] if v['clip']==clip);assert digest(sa['object'])==digest(ta['object']) and sa['mass_kg']==ta['mass_kg']
    with np.load(f) as z:held=z['qpos'][-1].copy();held[36:]=np.median(z['qpos'][-10:,36:],axis=0);obj=z['object_pose_wxyz'][-1].copy();motor=z['finger_target'].copy();names=z['joint_names'].tolist()
    source=RegisteredModel(sr,sc);source.pose(held,obj,names,collisions=False);A=Rotation.from_quat(obj[[4,5,6,3]]);target=RegisteredModel(refs,c);_,_,O,n=target.load();assert names==n;pose=O[sum(c['contact_interval'])//2];B=Rotation.from_quat(pose[[4,5,6,3]]);frames={}
    for side in c['active_hands']:
        body=source.m.body(side+'_wrist_yaw_link').id;position=source.R@source.d.xpos[body]+source.t;basis=source.R@source.d.xmat[body].reshape(3,3)
        frames[side]=dict(position=(pose[:3]+B.apply(A.inv().apply(position-obj[:3]))).tolist(),rotation=(B.as_matrix()@A.as_matrix().T@basis).tolist())
    record=dict(source_report=str(rp.resolve()),source_report_sha256=digest(rp),source_case_sha256=digest(f),source_hand_penetration_m=case['maximum_sampled_loaded_hand_penetration_m'],source_hand_self_penetration_m=case['maximum_sampled_hand_self_penetration_m'],body_support_validated=False,requires_recipient_native_validation=True)
    selected[clip]=dict(index=0,wrist_frames=frames,reference_fingers=held[36:].tolist(),motor_reference=motor.tolist(),measured_native_incumbent=record,diagnostics={s:dict(source='Measured native load-screen posture; new recipient validation required') for s in c['active_hands']});provenance.append(dict(clip=clip,**record))
a.output.mkdir(parents=True,exist_ok=False);templates=a.output/'templates';templates.mkdir()
for c in manifest['clips']:
    src=root/c['clip']/'templates.json';old=json.loads(src.read_text());assert old['complete'] and old['source_sha256']==c['reference_sha256'];folder=templates/c['clip'];folder.mkdir()
    if c['clip'] not in selected:(folder/'templates.json').symlink_to(src.resolve());continue
    pool=[selected[c['clip']]]+copy.deepcopy(old['templates'][:7])
    for i,v in enumerate(pool):v['index']=i
    old.update(templates=pool,source_template_report_sha256=digest(src),measured_native_incumbent=selected[c['clip']]['measured_native_incumbent']);(folder/'templates.json').write_text(json.dumps(old,indent=2))
assert max(settling)-min(settling)<1e-8,'Positive controls need matching isolated settling protocols'
b['grasp_acquisition_settle_seconds']=settling[0];b['grasp_search_geometry']['template_root']=str(templates.resolve());b['measured_grip_positive_controls']=provenance;(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,measured_grip_positive_controls=provenance,positive_control_settle_seconds=settling[0]),indent=2));print('MEASURED_GRIP_TEMPLATES',a.clips,flush=True)
