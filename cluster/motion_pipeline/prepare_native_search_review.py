"""Prepare native search incumbents and their baselines for truthful static review."""
import argparse,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['search','references','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--clips',type=int,nargs='+',help='Render only selected clip numbers; retain canonical motion identifiers')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);raw=json.loads((a.search/'report.json').read_text());assert raw['complete'] and raw['search_complete']
    manifest=json.loads((a.references/'manifest.json').read_text());out=dict(complete=True,cases=[],success_assessed=False,raw_fixture_sha256=digest(a.search/'report.json'),protocol='Isolated static native grasp search; prescribed body. Frozen source image, not full trajectory execution.')
    for label,key in [('baseline','baseline_cases'),('best','cases')]:
        for i,c in enumerate(manifest['clips']):
            if a.clips and int(c['clip'][-2:]) not in a.clips:continue
            case=next(v for v in raw[key] if v['clip']==c['clip']);source=a.search/case['data'];assert digest(source)==case['data_sha256']
            with np.load(source) as z:
                keep=z['time']>=-1e-8;values={k:z[k][keep] for k in ['time','qpos','object_pose_wxyz']};values['joint_names']=z['joint_names']
            values['time'][abs(values['time'])<1e-8]=0;target=a.output/(c['clip']+'_'+label+'.npz');np.savez(target,**values)
            geometry=case.get('geometry',{});invalid=not geometry.get('isolated_hand_geometry_valid',geometry.get('valid',True))
            note='INVALID requested hand geometry; safety-fallback body replay' if invalid else 'Isolated native hand fixture; donor body/room may be invalid; no task or policy approval'
            out['cases'].append(dict(clip=c['clip'],label=label,motion=i+1,data=target.name,data_sha256=digest(target),frames=len(values['time']),duration_s=float(values['time'][-1]),termination=['fixture_end'],freeze_source_time_s=sum(c['contact_interval'])/60,kinematic_calibration=c['kinematic_calibration'],review_note=note,native_grip_metrics=case))
    (a.output/'report.json').write_text(json.dumps(out,indent=2));print('PREPARED_NATIVE_SEARCH_REVIEW',len(out['cases']))


if __name__=='__main__':main()
