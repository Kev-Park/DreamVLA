"""Measure disturbance response about the settled loaded grasp frame.

A supported fixture's initial object frame is not its gravity-loaded equilibrium.
Separate that small static registration from subsequent wrist-relative motion.
Preserve the original trace and score, reject remote/dropped equilibria, and
produce a grip hypothesis only. Full pickup/visual/geometry gates stay unchanged.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['search','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',help='Select an immutable archived hypothesis instead of the global score incumbent');a=p.parse_args();source=a.search/'report.json';raw=json.loads(source.read_text())
    assert raw['complete'] and raw['search_complete'] and raw.get('grasp_robustness_screen')
    assert not raw.get('prescribed_body_constraint_diagnostic'),'Artificial body-lock diagnostic is not a qualified motion seed'
    if a.case_data:
        options=raw['cases']+raw.get('archived_hypotheses',[]);chosen=[v for v in options if v['clip']==a.clip and v['data']==a.case_data];assert chosen
        case=chosen[0];assert all(v['data_sha256']==case['data_sha256'] for v in chosen)
        raw['cases']=[case if v['clip']==a.clip else v for v in raw['cases']]
    else:case,=[v for v in raw['cases'] if v['clip']==a.clip]
    file=a.search/case['data'];assert digest(file)==case['data_sha256']
    assert case['hand_geometry_screen_passed'],'Registration cannot excuse a penetrative grip'
    with np.load(file) as z:t=z['time'];root=z['qpos'][:,:7];obj=z['object_pose_wxyz']
    R=Rotation.from_quat(root[:,[4,5,6,3]]);A=Rotation.from_quat(obj[:,[4,5,6,3]])
    relative=R.inv().apply(obj[:,:3]-root[:,:3]);rotation=R.inv()*A;tail=t>=t[-1]-.2;free=t>=.2;assert tail.sum()>=5
    center=relative[tail].mean(0);basis=rotation[tail].mean();initial=int(np.argmin(abs(t)))
    translation_bias=float(np.linalg.norm(center-relative[initial]));rotation_bias=float((basis.inv()*rotation[initial]).magnitude())
    assert translation_bias<.02 and rotation_bias<.25,'Do not register a dropped or remote object'
    position=np.linalg.norm(relative-center,axis=1);angle=(basis.inv()*rotation).magnitude()
    assert position[tail].max()<.003 and angle[tail].max()<.02,'Loaded terminal grasp is not settled'
    retained=float(((position[free]<.01)&(angle[free]<.08)).mean())
    observed_digits=None
    with np.load(file) as z:
        if 'object_hand_contact_force' in z:
            stable=free&(position<.01)&(angle<.08);assert stable.any();forces=np.linalg.norm(z['object_hand_contact_force'][stable],axis=-1).mean(0);parts=raw['object_contact_filter_bodies'];observed_digits={s:[] for s in ['left','right']}
            for side in observed_digits:
                for digit in ['thumb','index','middle','palm']:
                    ids=[j for j,name in enumerate(parts) if (name==side+'_wrist_yaw_link' if digit=='palm' else name.startswith(side+'_hand_'+digit+'_'))]
                    if float(forces[ids].sum())>.1:observed_digits[side].append(digit)
    result=dict(method=__doc__,source_search_report=str(source.resolve()),source_search_report_sha256=digest(source),source_case_sha256=digest(file),static_registration_translation_m=translation_bias,static_registration_rotation_rad=rotation_bias,maximum_response_position_error_m=float(position[free].max()),maximum_response_orientation_error_rad=float(angle[free].max()),relative_retained_fraction=retained,original_retained_fraction=case['retained_fraction'],original_screen_preserved=True,full_pickup_validated=False)
    a.output.mkdir(parents=True,exist_ok=False);out=copy.deepcopy(raw)
    for c in out['cases']:
        path=a.search/c['data'];assert digest(path)==c['data_sha256'];(a.output/c['data']).symlink_to(path.resolve())
        if c['clip']==a.clip:
            c['original_retained_fraction']=c['retained_fraction'];c['retained_fraction']=retained;c['loaded_equilibrium_registration']=result
            c['measured_grip_geometry']=dict(valid=bool(retained>=.95 and c['hand_geometry_screen_passed']),source_case_sha256=c['data_sha256'],maximum_sampled_hand_object_penetration_m=c['maximum_sampled_loaded_hand_penetration_m'],maximum_sampled_hand_self_penetration_m=c.get('maximum_sampled_hand_self_penetration_m'),scope='Measured native hand/object grip only. The original proposal IK and non-hand body/room failures remain in geometry and must not be inherited as a valid body pose. New body retargeting and full-scene pickup remain mandatory.')
            if observed_digits:
                c['required_contact_digits']=observed_digits
                c['contact_digit_evidence']='Mean SDK filtered normal forces over stable unsupported native grasp samples; palm maps to the actual wrist_yaw rigid body. This guides contact topology only.'
    out.update(accepted=False,training_gate_passed=False,source_registration=result)
    (a.output/'report.json').write_text(json.dumps(out,indent=2));print('REGISTERED_GRASP_RESPONSE',a.clip,result,flush=True)


if __name__=='__main__':main()
