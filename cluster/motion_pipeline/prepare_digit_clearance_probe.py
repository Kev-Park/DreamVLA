"""Test bounded digit-opening hypotheses after acquisition, with fixed motion.

The existing six hand-residual axes and native limits are unchanged. Test whether
a nonessential wrapped digit can clear an audited intersection while the other
contacts retain the object. Every candidate needs complete native mechanics and
source-video review; successful retention alone does not qualify a grip.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['candidate','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--digit',choices=['index','middle'],default='middle');a=p.parse_args()
b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);m=json.loads((refs/'manifest.json').read_text());c=next(c for c in m['clips'] if c['clip']==a.clip);assert c['active_hands']==['left','right']
with np.load(refs/c['reference']) as z:
    t=z['time'];h=z['object_pose_wxyz'][:,2]-np.median(z['object_pose_wxyz'][:15,2]);lift=float(t[np.flatnonzero(h>.03)[0]])
profiles=[]
for label,left,right,thumb in [('base',0.,0.,0.),('left_digit_open08',-.08,0.,0.),('left_digit_open16',-.16,0.,0.),('left_digit_open24',-.24,0.,0.),('both_digit_open08',-.08,-.08,0.),('both_digit_open16',-.16,-.16,0.),('both_digit_open24',-.24,-.24,0.),('digit_open_thumb_hold',-.16,-.08,.05)]:
    values=[thumb,0.,0.,0.,0.,0.,0.,0.];axis=1 if a.digit=='index' else 2;values[axis]=left;values[axis+3]=right
    profiles.append(dict(label=label,per_clip={v['clip']:(values if v['clip']==a.clip else [0.]*8) for v in m['clips']},ramp=True,time_offset_s=lift-c['contact_interval'][0]/30,ramp_duration_s=.3,playback_rate=1.))
b['pickup_probe']=dict(profiles=profiles,production_action_law_changed=False)
evidence=dict(method=__doc__,digit=a.digit,source_candidate_report_sha256=digest(a.candidate/'report.json'),source_reference_sha256=c['reference_sha256'],body_object_finger_references_and_physics_bitwise_unchanged=True,ramp_full_at_reference_lift_m=.03,profiles=profiles,requires_fresh_mechanical_and_visual_review=True)
a.output.mkdir(parents=True,exist_ok=False);(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2));print('DIGIT_CLEARANCE_PROBE',a.clip,lift,flush=True)
