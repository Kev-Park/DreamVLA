"""Bind compatible isolated fixtures for a fresh hand-geometry search.

Reuse immutable reference files by link, preserve scene/embodiment identities,
and regenerate preshape pools against their exact hashes. This diagnostic bundle
cannot be used as a task trajectory or training input.
"""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--assets',type=Path,nargs='+',required=True);p.add_argument('--clips',nargs='+',required=True)
p.add_argument('--parent-search',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert len(a.assets)==len(a.clips) and len(set(a.clips))==len(a.clips)
bundles=[json.loads(f.read_text()) for f in a.assets];manifests=[json.loads((Path(b['reference_dir'])/'manifest.json').read_text()) for b in bundles]
b=copy.deepcopy(bundles[0]);manifest=copy.deepcopy(manifests[0]);sources={c['clip']:(Path(b['reference_dir']),c) for c in manifest['clips']};provenance=[]
for file,clip,bundle,m in zip(a.assets,a.clips,bundles,manifests):
    c=next(c for c in m['clips'] if c['clip']==clip);old=next(v for v in manifest['clips'] if v['clip']==clip);assert c['kinematic_calibration']==old['kinematic_calibration'] and c['active_hands']==old['active_hands']
    old_asset=next(v for v in b['clips'] if v['clip']==clip);asset=next(v for v in bundle['clips'] if v['clip']==clip)
    for field in ['object','room']:assert digest(old_asset[field])==digest(asset[field])
    sources[clip]=(Path(bundle['reference_dir']),copy.deepcopy(c));provenance.append(dict(clip=clip,source_assets=str(file.resolve()),source_assets_sha256=digest(file),source_reference_sha256=c['reference_sha256']))
a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';refs.mkdir()
for i,c in enumerate(manifest['clips']):
    source,meta=sources[c['clip']];f=source/meta['reference'];assert digest(f)==meta['reference_sha256'];(refs/meta['reference']).symlink_to(f.resolve());manifest['clips'][i]=meta
manifest.update(status='Isolated diagnostic fixtures; full body/support not approved',training_started=False);(refs/'manifest.json').write_text(json.dumps(manifest,indent=2))
b['reference_dir']=str(refs.resolve());b.pop('grasp_motor_reference_overrides',None);b.pop('grasp_control_proposals',None)
b['grasp_search_geometry']=dict(parent_report=str((a.parent_search/'report.json').resolve()),template_root=str((a.output/'templates').resolve()))
b['grasp_search_robustness']=dict(method='Six-dimensional hand-only load screening; no task or balance certificate')
b['static_fixture_provenance']=dict(method=__doc__,screen_clips=a.clips,sources=provenance,body_support_validated=False)
(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,sources=provenance),indent=2));print('COMBINED_GRASP_FIXTURES',a.clips,flush=True)
