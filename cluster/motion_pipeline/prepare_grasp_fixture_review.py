"""Bind static grip records to their held source pose for a truthful review."""
import argparse,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fixture',type=Path,required=True);p.add_argument('--references',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);r=json.loads((a.fixture/'report.json').read_text());assert r['complete']
 manifest=json.loads((a.references/'manifest.json').read_text());result=dict(complete=False,cases=[],success_assessed=False,
   protocol='Static isolated hand retention: 0.3-second physical support preload, then free object after support withdrawal. Prescribed body, dynamic fingers. This is not a trained-policy evaluation.',
   raw_fixture_sha256=digest(a.fixture/'report.json'))
 for bias,label in [(0.,'reference_command'),(.2,'closure20')]:
  for i,c in enumerate(manifest['clips']):
   case=next(x for x in r['cases'] if x['clip']==c['clip'] and x['closure_bias_rad']==bias)
   path=a.fixture/case['data'];assert digest(path)==case['sha256']
   with np.load(path) as z:
    keep=z['time']>=-1e-8
    values={k:z[k][keep] for k in ['time','qpos','object_pose_wxyz']};values['joint_names']=z['joint_names']
   values['time'][abs(values['time'])<1e-8]=0.
   output=a.output/(c['clip']+'_'+label+'.npz');np.savez(output,**values)
   first,last=c['contact_interval'];result['cases'].append(dict(clip=c['clip'],label=label,motion=i+1,data=output.name,data_sha256=digest(output),
      frames=len(values['time']),duration_s=float(values['time'][-1]),termination=['fixture_end'],
      freeze_source_time_s=(first+last)/60,kinematic_calibration=c.get('kinematic_calibration'),
      native_grip_metrics=case))
 result['complete']=True;(a.output/'report.json').write_text(json.dumps(result,indent=2));print('FIXTURE_REVIEW_PREPARED',len(result['cases']))

if __name__=='__main__':main()
