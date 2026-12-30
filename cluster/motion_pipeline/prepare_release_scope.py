"""Scope a hand-clearance revision to an attributed supported release.

The source physical references remain byte-identical. Keep the approach and
loaded transport outside this edit window; a short fixed collar before the
opening event lets the existing window optimizer enforce smooth boundaries.
This is a candidate configuration, never a change to native physics or a gate.
"""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['candidate','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);a=p.parse_args();b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);m=json.loads((refs/'manifest.json').read_text());report=json.loads((a.candidate/'report.json').read_text());assert report['complete']
a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();out=copy.deepcopy(m)
for c in out['clips']:
    file=refs/c['reference'];assert digest(file)==c['reference_sha256'];(outrefs/c['reference']).symlink_to(file.resolve())
    if c['clip']==a.clip:
        release=c['contact_release_evidence'];assert release['observed_supported_release'] and release['source_video_review'];opening=release['finger_opening_interval_frames'][0]
        c['motion_revision_interval_frames']=[max(0,opening-3),c['frames']-1]
        c['hand_revision_scope']=dict(method=__doc__,source_reference_sha256=c['reference_sha256'],source_candidate_report_sha256=digest(a.candidate/'report.json'),supported_opening_frame=opening,edit_interval_frames=c['motion_revision_interval_frames'])
(outrefs/'manifest.json').write_text(json.dumps(out,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2))
(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,executable=False,method=__doc__,clips=report['clips'],source_report_sha256=digest(a.candidate/'report.json')),indent=2));print('RELEASE_SCOPE',a.clip)
