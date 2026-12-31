"""Prepare native search incumbents and their baselines for truthful static review."""
import argparse,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def continuity(time,qpos):
    dt=np.diff(time);assert len(dt) and np.isfinite(qpos).all() and (dt>0).all()
    step=np.diff(qpos[:,7:],axis=0);velocity=step/dt[:,None]
    return dict(samples=len(time),minimum_dt_s=float(dt.min()),maximum_root_translation_step_m=float(np.linalg.norm(np.diff(qpos[:,:3],axis=0),axis=1).max()),maximum_joint_step_rad=float(abs(step).max()),maximum_joint_velocity_rad_s=float(abs(velocity).max()),maximum_joint_acceleration_rad_s2=float(abs(np.diff(velocity,axis=0)/((dt[1:]+dt[:-1])/2)[:,None]).max()),scope='Measured articulation samples, not a joint-limit/dynamic qualification')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['search','references','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--clips',type=int,nargs='+',help='Render only selected clip numbers; retain canonical motion identifiers')
    p.add_argument('--case-data',help='Exact archived native case for best, including the acquisition interval')
    p.add_argument('--parent-search',type=Path,help='Independent immutable parent native search')
    p.add_argument('--parent-case-data',help='Exact archived parent case')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);raw=json.loads((a.search/'report.json').read_text());assert raw['complete'] and raw['search_complete']
    manifest=json.loads((a.references/'manifest.json').read_text());out=dict(complete=True,cases=[],success_assessed=False,raw_fixture_sha256=digest(a.search/'report.json'),protocol='Isolated static native grasp search; prescribed body. Frozen source image, not full trajectory execution.')
    for label,key in [('baseline','baseline_cases'),('best','cases')]:
        search=a.parent_search if label=='baseline' and a.parent_search else a.search
        evidence=json.loads((search/'report.json').read_text());assert evidence['complete'] and evidence['search_complete']
        assets=Path(evidence['assets_path']);assert digest(assets)==evidence['assets_sha256']
        refs=Path(json.loads(assets.read_text())['reference_dir']);paired=json.loads((refs/'manifest.json').read_text())
        exact=a.parent_case_data if label=='baseline' else a.case_data
        for i,c in enumerate(manifest['clips']):
            if a.clips and int(c['clip'][-2:]) not in a.clips:continue
            source_clip=next(v for v in paired['clips'] if v['clip']==c['clip'])
            pool=evidence['cases']+evidence.get('baseline_cases',[])+evidence.get('archived_hypotheses',[])+evidence.get('acquisition_cases',[])
            case=next(v for v in (pool if exact else evidence[key]) if v['clip']==c['clip'] and (not exact or v['data']==exact));source=search/case['data'];assert digest(source)==case['data_sha256']
            with np.load(source) as z:
                values={k:z[k].copy() for k in ['time','qpos','object_pose_wxyz','joint_names']}
            offset=float(values['time'][0]);values['time']-=offset
            target=a.output/(c['clip']+'_'+label+'.npz');np.savez(target,**values)
            geometry=case.get('geometry',{});invalid=not geometry.get('isolated_hand_geometry_valid',geometry.get('valid',True))
            note='INVALID requested hand geometry; safety-fallback body replay' if invalid else 'Isolated native hand fixture; donor body/room may be invalid; no task or policy approval'
            out['cases'].append(dict(clip=c['clip'],label=label,motion=i+1,data=target.name,data_sha256=digest(target),frames=len(values['time']),duration_s=float(values['time'][-1]),termination=['fixture_end'],freeze_source_time_s=sum(source_clip['contact_interval'])/60,kinematic_calibration=source_clip['kinematic_calibration'],reference_dir=str(refs.resolve()),reference_manifest_sha256=digest(refs/'manifest.json'),raw_state_sha256=digest(source),raw_time_origin_s=offset,complete_acquisition_retained=True,continuity=continuity(values['time'],values['qpos']),review_note=note,native_grip_metrics=case))
    (a.output/'report.json').write_text(json.dumps(out,indent=2));print('PREPARED_NATIVE_SEARCH_REVIEW',len(out['cases']))


if __name__=='__main__':main()
