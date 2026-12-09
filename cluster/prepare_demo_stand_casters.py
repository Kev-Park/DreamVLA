"""Build isolated editable caster supports with wheel/base separation.

Wheel positions/radii and crane endpoints stay fixed. Fork dimensions and finish
are explicit category priors, not recovered measurements. No motion is changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('assemblies',type=Path);p.add_argument('destination',type=Path)
a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False);rows=[]
for clip in range(1,7):
    name=f'clip{clip:02d}';source=a.assemblies/name/'parametric_assemblies.json'
    spec=json.loads(source.read_text());stand=spec['mobile_stand'];parts=stand['parts']
    wheels=[x for x in parts if x['shape']=='caster_assembly']
    bases=[x for x in parts if x['name'].startswith('base_beam_')]
    if len(wheels)!=4 or len(bases)!=4:raise ValueError('Expected four base beams and casters')
    radius=max(w['radius'] for w in wheels)
    half=max(max(b['cross_section']) for b in bases)/2
    top=max(w['floor_contact'][2]+2*w['radius'] for w in wheels)
    underside=top+.5*radius;center=underside+half
    old_height=float(bases[0]['start'][2])
    for b in bases:
        b['start'][2]=b['end'][2]=center
    next(x for x in parts if x['name']=='mast')['start'][2]=center
    parts[:]=[x for x in parts if not (x['name'].startswith('caster_') and x['name'].endswith('_fork'))]
    for w in wheels:
        r=w['radius'];contact=np.array(w['floor_contact']);wheel_center=contact+[0,0,r]
        b=next(x for x in bases if x['name']==w['connected_to'])
        tangent=np.array(b['end'])-b['start'];tangent/=np.linalg.norm(tangent)
        axis=np.cross([0,0,1],tangent);w['axis']=axis.tolist()
        w['color_srgb']=[.62,.62,.58];w['finish_provenance']='Light neutral caster tire category prior from visible source wheels'
        thickness=.20*r;wheel_half_width=.35*r;gap=.05*r
        for side in [-1,1]:
            xy=wheel_center+side*(wheel_half_width+gap+thickness/2)*axis
            parts.append(dict(name=f"{w['name']}_fork_{side}",shape='box_beam',
                start=xy.tolist(),end=[float(xy[0]),float(xy[1]),center],
                cross_section=[thickness,thickness],material='painted_dark_steel',connected_to=w['connected_to']))
        # Wheel/base clearance is analytic. The paired fork plates attach at
        # axle height beside the tire; their lower ends do not enter it.
        parts.append(dict(name=w['name']+'_axle',shape='cylinder',center=wheel_center.tolist(),
            axis=axis.tolist(),radius=.16*r,depth=2*(wheel_half_width+gap+thickness),
            material='steel_axle',color_srgb=[.55,.55,.55],connected_to=w['name']))
    stand['caster_clearance_candidate']=dict(wheel_base_vertical_gap=underside-top,
        previous_base_center_z=old_height,base_center_z=center,
        wheel_ground_contacts_unchanged=True,crane_upper_endpoints_unchanged=True,
        category_priors=['fork thickness and clearance','tire and axle finish'],
        full_assembly_collision_certified=False)
    target=a.destination/name;target.mkdir()
    (target/'parametric_assemblies.json').write_text(json.dumps(spec,indent=2))
    rows.append(dict(clip=clip,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        base_raise_m=center-old_height,wheel_base_gap_m=underside-top))
(a.destination/'caster_candidate_receipt.json').write_text(json.dumps(dict(candidate_only=True,
    motion_unchanged=True,rows=rows,source_view_comparison_required=True),indent=2))
