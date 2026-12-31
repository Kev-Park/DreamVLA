"""Test smooth local command timing along the existing offending digit path.

Do not replace a coordinated finger curve with straight open/closed blending.
Keep the body, physical-pose prior, all other digits, object and clock exact.
Advance/delay only the selected digit's motor curve with a monotone C2 clock
that returns to the original schedule before the known retained grasp anchor.
These are unqualified synthesis trials, not a policy or actuation-law change.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np


def digit_clock(t,center,width,offset):
    def smooth(x):
        x=np.clip(x,0.,1.);return x**3*(10+x*(-15+6*x))
    weight=smooth((t-(center-width))/width)*smooth(((center+width)-t)/width)
    result=t+offset*weight
    assert np.diff(result).min()>0,'Timing proposal reverses the command path'
    return result


def main():
    from .reference_diagnostics import digest
    from .prepare_measured_flexion_offsets import earliest_fault
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());checked=json.loads(a.audit.read_text());assert raw['complete'] and checked['task_motion_screen_passed']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];trace=a.probe/a.case_data
    assert digest(trace)==case['data_sha256']==checked['raw_data_sha256'] and digest(a.probe/'report.json')==checked['raw_report_sha256']
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256'];b=json.loads(assets.read_text());refs=Path(b['reference_dir']);m=json.loads((refs/'manifest.json').read_text())
    assert digest(refs/'manifest.json')==raw['reference_manifest_sha256'];c=next(v for v in m['clips'] if v['clip']==a.clip);file=refs/c['reference'];assert digest(file)==c['reference_sha256']==case['reference_sha256']
    with np.load(file) as z:t=z['time'].copy();base=z['finger_joint_positions'].copy();names=z['finger_joint_names'].tolist()
    with np.load(trace) as z:clock=z['time'].copy();depth=np.maximum(0.,-z['native_contact_min_separation'])
    chains={}
    for j,n in enumerate(raw['robot_contact_filter_bodies']):
        if '_hand_' not in n:continue
        side,suffix=n.split('_hand_')
        if side not in c['active_hands']:continue
        key=side+'_hand_'+suffix.split('_')[0];chains[key]=np.maximum(chains.get(key,np.zeros(len(clock))),depth[:,j])
    digit,first,last=earliest_fault(chains,clock);cols=[j for j,n in enumerate(names) if n.startswith(digit+'_')]
    assert len(cols) in [2,3]
    anchor=c['retained_native_grasp']['anchor_time_s'];widths=[1.,1.5,2.]
    assert first-max(widths)>0 and first+max(widths)<anchor,'Use acquisition timing only when the whole edit ends before a retained grasp'
    grid=[(width,offset/30) for width in widths for offset in [-4,-3,-2,-1,-.5,.5,1,2,3,4]];grid.insert(0,(0.,0.))
    slot=case['env_id']//len(m['clips']);grid.insert(slot,(0.,0.));assert len(grid)==32
    a.output.mkdir(parents=True,exist_ok=False);bank=a.output/'motor_references';bank.mkdir();profiles=[];records=[]
    for i,(width,offset) in enumerate(grid):
        source=digit_clock(t,first,width,offset) if offset else t.copy();values=base.copy()
        for j in cols:values[:,j]=np.interp(source,t,base[:,j])
        untouched=[j for j in range(14) if j not in cols];np.testing.assert_array_equal(values[:,untouched],base[:,untouched])
        take=(t<first-width)|(t>first+width);np.testing.assert_array_equal(values[take],base[take]);np.testing.assert_array_equal(values[t>=anchor],base[t>=anchor])
        if not offset:path=file.resolve()
        else:path=bank/f'variant{i}.npz';np.savez(path,time=t,finger_joint_positions=values,finger_joint_names=np.array(names))
        spec=dict(path=str(path.resolve()),sha256=digest(path),label=f'digit_time_{offset}_{width}')
        profile=copy.deepcopy(case['profile']);assert profile['parameters']==[0.]*8 and profile['playback_rate']==1.
        profile.update(label=spec['label'],finger_reference_variants={a.clip:spec});profiles.append(profile)
        records.append(dict(profile=i,digit=digit,offset_s=offset,width_s=width,minimum_clock_rate=float(np.diff(source).min()*30),reference=spec))
    b['pickup_probe']=dict(profiles=profiles,search_rounds=1,record_env_ids=[i for i in range(192) if i%6==m['clips'].index(c)]);b.pop('full_pickup_validation',None)
    evidence=dict(method=__doc__,source_native_path=str(trace.resolve()),source_native_sha256=digest(trace),source_native_report_sha256=digest(a.probe/'report.json'),source_audit_sha256=digest(a.audit),selected_digit=digit,first_fault_s=first,first_fault_cluster_end_s=last,onset_s=first-max(widths),end_s=first+max(widths),retained_anchor_s=anchor,original_baseline_slot=slot,variants=records,requires_materialization_and_fresh_zero_control_replay=True)
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2));print('DIGIT_TIMING_BANK',digit,first,anchor,flush=True)


if __name__=='__main__':main()
