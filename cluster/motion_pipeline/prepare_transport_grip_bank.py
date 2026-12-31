"""Transfer a bounded isolated motor refinement into full-task reference proposals.

Apply only the measured change from its exact native incumbent, never the
isolated body placement. Cross bounded gain and source-attributed acquisition/
load timings. Retain the full-task reference and controls as an exact baseline.
Full-scene native replay, materialization and new zero-action replay are required.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','audit','search','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'];case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];assert digest(a.probe/case['data'])==case['data_sha256']
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256'];bundle=json.loads(assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());assert digest(refs/'manifest.json')==raw['reference_manifest_sha256'];c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    sr=json.loads((a.search/'report.json').read_text());assert sr['complete'] and sr['offline_motor_reference_search'];best,=[v for v in sr['cases'] if v['clip']==a.clip];baseline,=[v for v in sr['baseline_cases'] if v['clip']==a.clip]
    assert best['retained_fraction']>=.95 and best['hand_geometry_screen_passed']
    commands=[]
    for row in [best,baseline]:
        path=a.search/row['data'];assert digest(path)==row['data_sha256']
        with np.load(path) as z:commands.append(z['finger_target'].copy());np.testing.assert_array_equal(z['joint_names'],np.array(raw['joint_names']))
    sa=Path(sr['assets_path']);assert digest(sa)==sr['assets_sha256'];sd=json.loads(sa.read_text());asset=next(v for v in sd['clips'] if v['clip']==a.clip);assert digest(asset['object'])==case['object_asset_sha256']
    baseline_binding=None
    if sr.get('motor_search_initialization'):
        # The search's zero offset is a physical-pose command, whereas the
        # full task already contains donor preload. Transfer the improvement
        # from that exact donor, not the entire preload a second time.
        templates=Path(sd['grasp_search_geometry']['template_root'])/a.clip/'templates.json'
        seed=json.loads(templates.read_text())['templates'][0]['loaded_contact_hypothesis']
        packet=Path(seed['source_initialization']);assert digest(packet)==seed['source_initialization_sha256']
        doc=json.loads(packet.read_text());state=Path(doc['state_file']);assert digest(state)==doc['state_sha256']==c['finger_motor_reference']['source_static_data_sha256']
        with np.load(state) as z:commands[1]=z['finger_target'].copy()
        np.testing.assert_array_equal(commands[1],seed['motor_search_seed']['previous_absolute_motor_reference'])
        baseline_binding=dict(kind='Exact donor commands already baked in the full task',packet_sha256=digest(packet),state_sha256=digest(state),search_zero_is_physical_pose_only=True)
    change=commands[0]-commands[1];assert abs(change).max()<=.15001
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    audit=json.loads(a.audit.read_text());assert audit['raw_data_sha256']==case['data_sha256']
    from .refinement_evidence import carry_input
    input_evidence=carry_input(audit)
    with np.load(a.audit.parent/'support_contact_masks.npz') as z:lift=float(z['time'][z['unsupported_carry']][0])
    contact=c['contact_interval'][0]/30;timings=[('closure',contact-.65,contact),('post_contact',contact+.1,contact+.5),('pre_lift',lift-.5,lift),('load_transfer',lift,lift+.35),('carry',lift+.35,lift+.7)]
    t=data['time'];base=data['finger_joint_positions'];release=c.get('contact_release_evidence');tail=np.ones(len(t))
    if release:
        first,last=np.array(release['finger_opening_interval_frames'])/30;tail=1-smooth((t-first)/(last-first))
    a.output.mkdir(parents=True,exist_ok=False);bank=a.output/'motor_references';bank.mkdir();profiles=[];records=[];recipes=[('baseline',0.,0.,1.)]+[(name,gain,begin,end) for name,begin,end in timings for gain in [.25,.5,.75,1.,1.25,1.5]]
    assert len(recipes)==31
    for i,(name,gain,begin,end) in enumerate(recipes):
        if i==0:path=(refs/c['reference']).resolve()
        else:
            values=base+gain*smooth((t-begin)/(end-begin))[:,None]*tail[:,None]*change
            path=bank/f'variant{i}.npz';np.savez(path,time=t,finger_joint_positions=values,finger_joint_names=data['finger_joint_names'])
        spec=dict(path=str(path.resolve()),sha256=digest(path),label=f'{name}_gain{gain}')
        profile=copy.deepcopy(case['profile']);profile.update(label=spec['label'],parameters=[0.]*8,per_clip={v['clip']:(case['profile']['parameters'] if v['clip']==a.clip else [0.]*8) for v in manifest['clips']},finger_reference_variants={a.clip:spec});profiles.append(profile);records.append(dict(profile=i,label=spec['label'],gain=gain,interval_s=[begin,end],reference=spec))
    bundle['pickup_probe']=dict(profiles=profiles,search_rounds=1);(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));evidence=dict(method=__doc__,source_case_sha256=case['data_sha256'],source_isolated_best_sha256=best['data_sha256'],source_isolated_baseline_sha256=baseline['data_sha256'],source_search_sha256=digest(a.search/'report.json'),donor_baseline_binding=baseline_binding,motor_change_rad=change.tolist(),variants=records,input_carry_evidence=input_evidence,body_object_scene_clock_unchanged=True,accepted=False,training_gate_passed=False);(a.output/'report.json').write_text(json.dumps(dict(complete=True,evidence=evidence),indent=2));print('TRANSPORT_GRIP_BANK',a.clip,abs(change).max(),flush=True)


if __name__=='__main__':main()
