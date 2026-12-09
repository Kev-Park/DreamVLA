"""One shared intrinsic cloth-color update, fitted on clips1-4;5-6 held out.

This estimates appearance under the current lighting/view transform, not measured
physical reflectance. No source-camera texture projection or geometry changes.
"""
import argparse,copy,hashlib,json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('rooms',type=Path);p.add_argument('appearance',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
report=json.loads(a.appearance.read_text());rows={x['clip']:x for x in report['clips']};fit_clips=[1,2,3,4]
if any(not rows[x]['complete'] for x in fit_clips):raise RuntimeError('All four fit views must be complete')
multiplier=np.median([rows[x]['estimated_linear_color_multiplier'] for x in fit_clips],axis=0)
if not np.isfinite(multiplier).all() or (multiplier<=0).any():raise ValueError('Invalid color estimate')
multiplier=np.clip(multiplier,.1,4.)
def linear(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def srgb(x):return np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055)
a.destination.mkdir(parents=True,exist_ok=False);updates=[]
for clip in range(1,7):
    name=f'clip{clip:02d}';source=a.rooms/name/'room_planes.json';room=json.loads(source.read_text());changed=[]
    for curtain in room['curtains']:
        original=np.array(curtain['material']['basecolor_rgb']);fitted=np.clip(srgb(linear(original)*multiplier),0,1)
        curtain['material']['basecolor_rgb']=fitted.tolist()
        curtain['material']['calibration']='Shared linear reflectance multiplier inferred from observed cloth pixels in clips1-4; unseen angles use intrinsic material'
        changed.append(dict(name=curtain['name'],original_srgb=original.tolist(),fitted_srgb=fitted.tolist()))
    room['material_calibration']=dict(appearance_report=str(a.appearance.resolve()),appearance_sha256=hashlib.sha256(a.appearance.read_bytes()).hexdigest(),fit_clips=fit_clips,held_out_clips=[5,6],linear_multiplier=multiplier.tolist(),geometry_unchanged=True)
    target=a.destination/name;target.mkdir();(target/'room_planes.json').write_text(json.dumps(room,indent=2));updates.append(dict(clip=clip,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),changes=changed))
(a.destination/'cloth_calibration_receipt.json').write_text(json.dumps(dict(candidate_only=True,linear_multiplier=multiplier.tolist(),fit_clips=fit_clips,held_out_clips=[5,6],updates=updates,requires_rerendered_measurements=True),indent=2))
print('CLOTH_CALIBRATION',multiplier.tolist(),flush=True)
