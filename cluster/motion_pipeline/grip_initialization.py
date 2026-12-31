"""Read an explicitly unqualified geometric grasp initialization.

This exchanges a pose and motor proposal, never a native retention certificate.
The ordinary complete-motion physics gate must independently validate it.
"""
import json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def read(path, names, clip):
    path=Path(path);doc=json.loads(path.read_text())
    assert doc['schema']=='geometric_grip_initialization_v1' and doc['clip']==clip
    assert doc['qualified'] is False
    file=Path(doc['state_file']);assert file.is_absolute() and digest(file)==doc['state_sha256']
    with np.load(file,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['joint_names'],names)
        q=z['qpos'].copy();obj=z['object_pose_wxyz'].copy();command=z['finger_target'].copy()
    assert q.shape==(1,7+len(names)) and obj.shape==(1,7) and command.shape==(14,)
    assert all(np.isfinite(v).all() for v in [q,obj,command])
    np.testing.assert_allclose(np.linalg.norm(q[:,3:7],axis=1),1.,atol=1.e-5)
    np.testing.assert_allclose(np.linalg.norm(obj[:,3:7],axis=1),1.,atol=1.e-5)
    case=dict(data=str(file),data_sha256=digest(file),source_kind='unqualified_geometric_initialization',
              qualified=False,required_contact_digits=doc['required_contact_digits'])
    return doc,case,q[0],obj[0],q[0,36:].copy(),command


def main():
    """Extract one attributed unsupported native pose as a NEW hypothesis."""
    import argparse
    from scipy.spatial.transform import Rotation
    from .reference_diagnostics import RegisteredModel,object_frame_bounds
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['native-search','references','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--case-data',required=True);p.add_argument('--clip',required=True)
    p.add_argument('--target-clips',nargs='+',required=True);a=p.parse_args()
    report_file=a.native_search/'report.json';r=json.loads(report_file.read_text())
    assert r['complete'] and r['search_complete'] and r['protocol']=='hold'
    assert not r.get('prescribed_body_constraint_diagnostic')
    assert r['articulation_kinematics_flushed_before_step']
    cases=r['cases']+r.get('archived_hypotheses',[])
    rows=[v for v in cases if v['clip']==a.clip and v['data']==a.case_data];assert rows
    case=rows[0];file=a.native_search/case['data'];assert digest(file)==case['data_sha256']
    assets=Path(r['assets_path']);assert digest(assets)==r['assets_sha256']
    src_refs=Path(json.loads(assets.read_text())['reference_dir'])
    source=next(c for c in json.loads((src_refs/'manifest.json').read_text())['clips'] if c['clip']==a.clip)
    model=RegisteredModel(src_refs,source)
    with np.load(file,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
    names=data['joint_names'].tolist();parts=r['object_contact_filter_bodies']
    force=np.linalg.norm(data['object_hand_contact_force'],axis=-1);options=[]
    for i in np.flatnonzero(data['time']>=.5):
        drop=max(0.,float(data['expected_object_pose_wxyz'][i,2]-data['object_pose_wxyz'][i,2]))
        if drop>=.1 or r['initial_fixture_floor_clearance_m'][a.clip]-drop<=.15:continue
        model.pose(data['qpos'][i],data['object_pose_wxyz'][i],names)
        hits=model.collisions();hand=lambda b:'_hand_' in b or b.endswith('_wrist_yaw_link')
        if max([0.]+[h['depth_m'] for h in hits if h['category']=='object_robot' and any(hand(b) for b in h['bodies'])])>.003:continue
        if max([0.]+[h['depth_m'] for h in hits if h['category']=='robot_robot' and all(hand(b) for b in h['bodies'])])>.001:continue
        digits={}
        for side in source['active_hands']:
            digits[side]=[]
            for digit in ['thumb','index','middle','palm']:
                ids=[j for j,n in enumerate(parts) if (n==side+'_wrist_yaw_link' if digit=='palm' else n.startswith(side+'_hand_'+digit+'_'))]
                if ids and force[i,ids].sum()>.1 and model.gaps(model.hands[side][digit])['gap_m']<=.003:digits[side].append(digit)
        if not all(digits.values()):continue
        v=data['object_velocity'][i];score=float(np.linalg.norm(v[:3])+.05*np.linalg.norm(v[3:]))
        options.append((score,i,digits))
    if not options:raise ValueError('No attributed unsupported two-hand near-contact state within existing geometry limits; no hypothesis exported')
    score,i,digits=min(options,key=lambda v:v[0]);q=data['qpos'][i];obj=data['object_pose_wxyz'][i]
    model.pose(q,obj,names,collisions=False);Rs=Rotation.from_quat(obj[[4,5,6,3]])
    source_anchor=obj[:3]+Rs.apply(object_frame_bounds(model,obj).mean(0))
    manifest=json.loads((a.references/'manifest.json').read_text());a.output.mkdir(parents=True,exist_ok=False);results=[]
    for name in a.target_clips:
        target=next(c for c in manifest['clips'] if c['clip']==name);m=RegisteredModel(a.references,target)
        _,Q,O,target_names=m.load();assert target_names==names;m.pose(Q[0],O[0],names,collisions=False)
        Rt=Rotation.from_quat(O[0,[4,5,6,3]]);C=Rt*Rs.inv();anchor=O[0,:3]+Rt.apply(object_frame_bounds(m,O[0]).mean(0))
        pose=q.copy();pose[:3]=anchor+C.apply(q[:3]-source_anchor);pose[3:7]=(C*Rotation.from_quat(q[[4,5,6,3]])).as_quat()[[3,0,1,2]]
        state=a.output/(name+'.npz');np.savez(state,qpos=pose[None],object_pose_wxyz=O[:1],finger_target=data['finger_target'],joint_names=np.array(names))
        doc=dict(schema='geometric_grip_initialization_v1',clip=name,qualified=False,state_file=str(state.resolve()),state_sha256=digest(state),required_contact_digits=digits,
            source_native_report=str(report_file.resolve()),source_native_report_sha256=digest(report_file),source_native_state=str(file.resolve()),source_native_state_sha256=digest(file),source_frame=int(i),source_time_s=float(data['time'][i]),
            selection_score=score,source_retention_fraction=case['retained_fraction'],scope='Observed unsupported pose only, not an equilibrium/retention certificate. Object-geometry-center transfer; new body fitting and ordinary full-motion native qualification required.')
        out=a.output/(name+'.json');out.write_text(json.dumps(doc,indent=2));read(out,names,name);results.append(doc)
    template_bundle=None
    source_bundle=json.loads(assets.read_text())
    if Path(source_bundle['reference_dir']).resolve()==a.references.resolve() and source_bundle.get('grasp_search_geometry',{}).get('template_root'):
        import copy
        root=a.output/'templates';root.mkdir();oldroot=Path(source_bundle['grasp_search_geometry']['template_root'])
        for target in manifest['clips']:
            folder=root/target['clip'];folder.mkdir();oldfile=oldroot/target['clip']/'templates.json'
            if target['clip'] not in a.target_clips:
                (folder/'templates.json').symlink_to(oldfile.resolve());continue
            packet,_,pose,object_pose,physical,motor=read(a.output/(target['clip']+'.json'),names,target['clip'])
            m=RegisteredModel(a.references,target);m.pose(pose,object_pose,names,collisions=False);frames={}
            for side in target['active_hands']:
                body=m.m.body(side+'_wrist_yaw_link').id;frames[side]=dict(position=(m.R@m.d.xpos[body]+m.t).tolist(),rotation=(m.R@m.d.xmat[body].reshape(3,3)).tolist())
            pool=json.loads(oldfile.read_text());assert pool['source_sha256']==target['reference_sha256']
            proposal=dict(index=1,wrist_frames=frames,reference_fingers=physical.tolist(),motor_reference=motor.tolist(),
                loaded_contact_hypothesis=dict(method='Observed unsupported native pose proposed as a new initialization; no retention certificate inherited',source_initialization=str(a.output/(target['clip']+'.json')),source_initialization_sha256=digest(a.output/(target['clip']+'.json')),native_validated=False))
            pool['templates']=[copy.deepcopy(pool['templates'][0]),proposal]
            (folder/'templates.json').write_text(json.dumps(pool,indent=2))
        source_bundle['grasp_search_geometry']['template_root']=str(root.resolve())
        for key in ['grasp_search_robustness','grasp_transport_load','grasp_exact_profiles','grasp_validate_templates_only','grasp_validate_incumbent_only']:source_bundle.pop(key,None)
        source_bundle['grasp_proposal_validation_only']=True
        source_bundle['grasp_exact_profiles']={c['clip']:[([0.]*12+[float(i>0)]) if c['clip'] in a.target_clips else [0.]*13 for i in range(8)] for c in manifest['clips']}
        template_bundle=a.output/'bundle.json';template_bundle.write_text(json.dumps(source_bundle,indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,source_pass_inherited=False,proposals=results,template_bundle=str(template_bundle) if template_bundle else None),indent=2))
    print('OBSERVED_GRIP_INITIALIZATIONS',data['time'][i],score,digits,flush=True)


if __name__=='__main__':main()
