"""Compose six exact source trials after baking their hand-control trajectories.

Every source manifest, asset, reference and raw case is checksum-bound. Data
remains linked rather than duplicated. This produces an unqualified zero-hand-
residual reference bundle: all six still need fresh native and visual evidence.
"""
import argparse,copy,json,subprocess,sys
from pathlib import Path
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['root','spec','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();spec=json.loads(a.spec.read_text());assert len(spec)==6 and {v['clip'] for v in spec}=={f'clip{i:02}' for i in range(1,7)}
a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';refs.mkdir();clips=[];assets=[];sources=[];parent=None
for row in sorted(spec,key=lambda v:v['clip']):
    probe=a.root/row['probe'];raw=json.loads((probe/'report.json').read_text());assert raw['complete'];case,=[v for v in raw['cases'] if v['clip']==row['clip'] and v['data']==row['case_data']]
    source_assets=Path(raw['assets_path']);assert digest(source_assets)==raw['assets_sha256'];bundle=json.loads(source_assets.read_text());source_refs=Path(bundle['reference_dir']);source_manifest=json.loads((source_refs/'manifest.json').read_text());assert digest(source_refs/'manifest.json')==raw['reference_manifest_sha256']
    folder=a.output/row['clip'];subprocess.run([sys.executable,'-m','cluster.motion_pipeline.materialize_probe_motor_reference','--probe',str(probe),'--clip',row['clip'],'--case-data',row['case_data'],'--output',str(folder)],check=True)
    new=json.loads((folder/'references/manifest.json').read_text());c=copy.deepcopy(next(v for v in new['clips'] if v['clip']==row['clip']));source=folder/'references'/c['reference'];assert digest(source)==c['reference_sha256'];name=row['clip']+'.npz';(refs/name).symlink_to(source.resolve());c['reference']=name;clips.append(c)
    asset=copy.deepcopy(next(v for v in bundle['clips'] if v['clip']==row['clip']))
    for field in ['room','object']:assert digest(asset[field])==case[field+'_asset_sha256']
    assets.append(asset);sources.append(dict(clip=row['clip'],source_probe=str(probe.resolve()),source_report_sha256=digest(probe/'report.json'),source_case=case['data'],source_case_sha256=case['data_sha256'],materialization_report_sha256=digest(folder/'report.json')))
    if parent is None:parent=copy.deepcopy(source_manifest)
parent.update(clips=clips,status='Unqualified composite of baked control trajectories; fresh zero-residual validation required',training_started=False,materialized_pickup_sources=sources);(refs/'manifest.json').write_text(json.dumps(parent,indent=2))
b=dict(reference_dir=str(refs.resolve()),clips=assets,source_manifest_sha256=digest(refs/'manifest.json'),coordinate_frame='Registered reconstruction world, Z-up meters; per-clip calibration preserved',physics_validated=False,pickup_probe=dict(profiles=[dict(label='zero_residual_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)]))
(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,spec_sha256=digest(a.spec),sources=sources,all_hand_control_proposals_baked=True,requires_fresh_zero_residual_native_replays=True),indent=2))
