"""Merge checksum-verified independent clip repairs using local symlinks."""
import argparse,json
from pathlib import Path
from .reference_diagnostics import digest

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=Path,required=True)
 p.add_argument('--references',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
 manifest=json.loads((a.references/'manifest.json').read_text());parent=digest(a.references/'manifest.json')
 report=dict(complete=False,accepted=False,executable=False,clips=[],parent_manifest_sha256=parent,workers=[])
 render=dict(complete=True,cases=[],success_assessed=False);clips=[]
 for i in range(1,7):
  name=f'clip{i:02}';folder=a.workers/name;r=json.loads((folder/'report.json').read_text());m=json.loads((folder/'references/manifest.json').read_text())
  assert r['complete'] and not r['accepted'] and r['parent_manifest_sha256']==parent
  assert len(r['clips'])==len(m['clips'])==1 and r['clips'][0]['clip']==name
  if i==1:report.update(calibration=r['calibration'],revision=r['revision'],method=r['method'])
  else:assert report['calibration']==r['calibration']
  c=m['clips'][0];f=folder/'references'/c['reference'];assert digest(f)==c['reference_sha256']
  (refs/c['reference']).symlink_to(f.resolve());clips.append(c)
  sr=json.loads((folder/'states/report.json').read_text());assert sr['complete'] and len(sr['cases'])==2
  for entry in sr['cases']:
   f=folder/'states'/entry['data'];assert digest(f)==entry['data_sha256'];(states/entry['data']).symlink_to(f.resolve());render['cases'].append(entry)
  report['clips'].extend(r['clips']);report['workers'].append(dict(path=str(folder),revision=r['revision'],report_sha256=digest(folder/'report.json')))
 manifest.update(clips=clips,parent_manifest_sha256=parent,status='support_repair_candidate_pending_review',training_started=False)
 (refs/'manifest.json').write_text(json.dumps(manifest,indent=2));(states/'report.json').write_text(json.dumps(render,indent=2))
 report['complete']=True;report['numeric_gates']={
    'all_reference_foot_drifts_under_1mm':all(c['metrics']['candidate']['feet'][s]['maximum_xy_displacement_from_initial_m']<.001 for c in report['clips'] for s in ['left','right']),
    'no_penetrations_over_1um_at_240hz':all(c['metrics']['candidate']['collision_240hz']['maximum_depth_m']<=1e-6 for c in report['clips']),
    'joint_speed_under_8_rad_s':all(c['metrics']['candidate']['maximum_joint_speed_rad_s']<=8 for c in report['clips']),
    'joint_acceleration_under_250_rad_s2':all(c['metrics']['candidate']['maximum_joint_acceleration_rad_s2']<=250 for c in report['clips'])}
 report['limitations']=['Numeric gates are necessary screening only, not native dynamic feasibility or task success.','Per-digit actuator rate/torque and full approach/lift/hold require native validation.','Per-clip methods and revisions are recorded in workers; a combined report does not imply identical optimization history.']
 (a.output/'report.json').write_text(json.dumps(report,indent=2));print('MERGED_SUPPORT_REPAIRS',report['numeric_gates'],flush=True)

if __name__=='__main__':main()
