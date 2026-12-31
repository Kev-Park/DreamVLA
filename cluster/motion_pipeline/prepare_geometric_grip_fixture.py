"""Screen attributed geometric grips beside an unchanged native positive control.

Transfer only object-relative wrists and separate physical/motor finger poses.
No recipient retention, body support or full-motion result is inherited.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .grip_initialization import read
from .reference_diagnostics import RegisteredModel,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--grips',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--search-motors',action='store_true',help='Run the existing fourteen-target native search around each geometric proposal; prior positive-control screen remains separate')
    a=p.parse_args();bundle=json.loads(a.assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    a.output.mkdir(parents=True,exist_ok=False);root=a.output/'templates';root.mkdir();selected={};evidence=[]
    for packet in a.grips:
        doc=json.loads(packet.read_text());name=doc['clip'];assert name not in selected
        c=next(v for v in manifest['clips'] if v['clip']==name);model=RegisteredModel(refs,c);_,_,objects,names=model.load()
        doc,_,q,obj,physical,motor=read(packet,names,name)
        report=Path(doc['source_native_report']);assert digest(report)==doc['source_native_report_sha256']
        original=json.loads(report.read_text());assert not original.get('prescribed_body_constraint_diagnostic')
        parent_assets=Path(original['assets_path']);assert digest(parent_assets)==original['assets_sha256'];parent=json.loads(parent_assets.read_text())
        source=next(v for v in parent['clips'] if v['clip']==name);target=next(v for v in bundle['clips'] if v['clip']==name)
        assert digest(source['object'])==digest(target['object']) and source['mass_kg']==target['mass_kg']
        model.pose(q,obj,names,collisions=False);pose=objects[sum(c['contact_interval'])//2];A=Rotation.from_quat(obj[[4,5,6,3]]);B=Rotation.from_quat(pose[[4,5,6,3]]);frames={}
        for side in c['active_hands']:
            body=model.m.body(side+'_wrist_yaw_link').id;position=model.R@model.d.xpos[body]+model.t;basis=model.R@model.d.xmat[body].reshape(3,3)
            frames[side]=dict(position=(pose[:3]+B.apply(A.inv().apply(position-obj[:3]))).tolist(),rotation=(B.as_matrix()@A.as_matrix().T@basis).tolist())
        record=dict(method=__doc__,source_initialization=str(packet.resolve()),source_initialization_sha256=digest(packet),native_validated=False,body_pose_transferred=False)
        selected[name]=dict(index=1,wrist_frames=frames,reference_fingers=physical.tolist(),motor_reference=motor.tolist(),loaded_contact_hypothesis=record);evidence.append(dict(clip=name,**record))
    oldroot=Path(bundle['grasp_search_geometry']['template_root'])
    for c in manifest['clips']:
        folder=root/c['clip'];folder.mkdir();file=oldroot/c['clip']/'templates.json'
        if c['clip'] not in selected:(folder/'templates.json').symlink_to(file.resolve());continue
        pool=json.loads(file.read_text());assert pool['source_sha256']==c['reference_sha256']
        if a.search_motors:
            proposal=copy.deepcopy(selected[c['clip']]);proposal['index']=0
            # A new physical finger posture cannot generally use the donor's
            # absolute motor coordinates. Infer preload around this exact clear
            # posture with the existing bounded native search, rather than
            # centering a small search outside its attainable contact range.
            proposal['loaded_contact_hypothesis']['motor_search_seed']=dict(method='Clear physical finger posture; native search must infer load-bearing motor offsets',previous_absolute_motor_reference=proposal['motor_reference'],qualification_inherited=False)
            proposal['motor_reference']=list(proposal['reference_fingers'])
            pool['templates']=[proposal]
        else:pool['templates']=[copy.deepcopy(pool['templates'][0]),selected[c['clip']]]
        (folder/'templates.json').write_text(json.dumps(pool,indent=2))
    bundle['grasp_search_geometry']['template_root']=str(root.resolve())
    for key in ['grasp_search_robustness','grasp_transport_load','grasp_motor_reference_search','grasp_validate_templates_only','grasp_validate_incumbent_only']:bundle.pop(key,None)
    if a.search_motors:
        for key in ['grasp_proposal_validation_only','grasp_exact_profiles']:bundle.pop(key,None)
        bundle['grasp_motor_reference_search']=True
    else:
        bundle['grasp_proposal_validation_only']=True
        bundle['grasp_exact_profiles']={c['clip']:[([0.]*12+[float(0 if i==0 else 1)]) if c['clip'] in selected else [0.]*13 for i in range(8)] for c in manifest['clips']}
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2));print('GEOMETRIC_GRIP_FIXTURE_READY',sorted(selected),flush=True)


if __name__=='__main__':main()
