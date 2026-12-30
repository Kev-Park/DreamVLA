"""Stage only completed geometrically screened workers for physical testing.

Unchanged clips retain the exact preceding candidate. This never promotes a
motion or unlocks training: all clips still require full pickup validation.
"""
import argparse,copy,json,subprocess,sys
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['parent','workers','assets','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
assets=json.loads(a.assets.read_text());physics_manifest=Path(assets['reference_dir'])/'manifest.json'
physics=json.loads(physics_manifest.read_text());selection=a.output/'selected_workers';selection.mkdir();passed=[];rejected=[]
for c in physics['clips']:
 worker=a.workers/c['clip'];path=worker/'report.json'
 if not path.exists():continue
 d=json.loads(path.read_text())
 if not d['complete']:continue
 m=d['clips'][0]['metrics']['candidate']
 with np.load(worker/'states'/(c['clip']+'_candidate.npz')) as z:
  finger_speed=float(abs(np.diff(z['qpos'][:,36:],axis=0)/np.diff(z['time'])[:,None]).max())
 good=(m['collision_240hz']['maximum_depth_m']<=1e-6 and finger_speed<=3. and
       max(v['maximum_xy_displacement_from_initial_m'] for v in m['feet'].values())<.001)
 prediction=d.get('native_tracking_clearance_prediction')
 if prediction:good=good and prediction['maximum_depth_m']<=1e-6 and prediction['bad_intervals']==0
 if good:(selection/c['clip']).symlink_to(worker.resolve(),target_is_directory=True);passed.append(c['clip'])
 else:rejected.append(dict(clip=c['clip'],maximum_depth_m=m['collision_240hz']['maximum_depth_m'],finger_speed_rad_s=finger_speed))
if not passed:raise ValueError('No completed worker passes the geometric screen; no native test is staged')
candidate=a.output/'candidate'
subprocess.run([sys.executable,'-m','cluster.motion_pipeline.assemble_reference_refinements','--parent',str(a.parent),'--workers',str(selection),'--output',str(candidate)],check=True)
file=candidate/'references/manifest.json';manifest=json.loads(file.read_text())
manifest['physics_mass_revision']=physics.get('physics_mass_revision');manifest['mass_metadata_source_sha256']=digest(physics_manifest)
for c in manifest['clips']:
 source=next(v for v in physics['clips'] if v['clip']==c['clip']);c['mass_kg']=source['mass_kg']
 c['mass_estimate_provenance']=assets.get('mass_estimates',source.get('mass_estimate_provenance'))
file.write_text(json.dumps(manifest,indent=2));new=copy.deepcopy(assets);new['reference_dir']=str((candidate/'references').resolve())
new['pickup_candidate_provenance']=dict(parent_assets=str(a.assets.resolve()),parent_assets_sha256=digest(a.assets),geometrically_refined_clips=passed,rejected=rejected,
    complete_pickup_validated=False,training_started=False,report=str(candidate/'report.json'))
(a.output/'bundle.json').write_text(json.dumps(new,indent=2));print('PICKUP_CANDIDATE_STAGED',passed,'rejected',rejected)
