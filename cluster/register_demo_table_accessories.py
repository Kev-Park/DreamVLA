"""Register stationary paddle/ball from clip01 evidence to the shared tabletop.

Editable primitives with intrinsic materials. Their unseen surfaces and category
thicknesses are inferred; these are static scene candidates, not motion targets.
"""
import argparse,json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
base=json.loads((a.source/'clip01/parametric_assemblies.json').read_text())
if base['source_sha256']!='cc38044de320f0ae832bab1b88800b3e422e89ccf861210127898f6b833621f0':raise ValueError('Annotations belong to another image')
cam=base['camera'];C=np.array(cam['position']);R=np.array(cam['camera_to_world_rotation']);K=np.array(cam['intrinsics']);scale=base['table']['width']/1.525;z=base['table']['height']
def ray(pixel,height):
    direction=R@np.linalg.solve(K,[*pixel,1.]);return C+direction*((height-C[2])/direction[2])
# Approximate visible landmarks, stored in source pixels rather than baked mesh.
center=ray([980,543],z+.006*scale);tip=ray([1027,545],center[2]);neck=ray([936,538],center[2]);handle_end=ray([907,531],z+.003*scale)
axis=(tip-neck)[:2];axis/=np.linalg.norm(axis);yaw=float(np.arctan2(axis[1],axis[0]));long_radius=float(np.linalg.norm((tip-neck)[:2])/2)
side=ray([982,553],center[2]);perp=np.array([-axis[1],axis[0]]);short_radius=float(abs((side-center)[:2]@perp))
if min(long_radius,short_radius)<=0:raise ValueError('Degenerate paddle fit')
ball_radius=.02*scale;ball=ray([1057,528],z+ball_radius)
parts=[dict(name='paddle_wood_blade',kind='elliptic_cylinder',center=(center-[0,0,.003*scale]).tolist(),radii=[long_radius,short_radius],height=.006*scale,yaw=yaw,color_srgb=[.65,.47,.25],roughness=.7),
       dict(name='paddle_red_rubber',kind='elliptic_cylinder',center=center.tolist(),radii=[long_radius,short_radius],height=.002*scale,yaw=yaw,color_srgb=[.8,.035,.035],roughness=.85),
       dict(name='paddle_handle',kind='box',center=((neck+handle_end)/2-[0,0,.003*scale]).tolist(),dimensions=[float(np.linalg.norm((neck-handle_end)[:2]))+.01*scale,.027*scale,.008*scale],yaw=yaw,color_srgb=[.72,.57,.34],roughness=.7),
       dict(name='table_tennis_ball',kind='sphere',center=ball.tolist(),radius=ball_radius,color_srgb=[.91,.90,.86],roughness=.7)]
# Rest the blade/handle on the tabletop. Rubber lies above the wood, not inside it.
parts[0]['center'][2]=z+.003*scale;parts[1]['center'][2]=z+.007*scale;parts[2]['center'][2]=z+.004*scale
a.destination.mkdir(parents=True,exist_ok=False)
for clip in range(1,7):
    name=f'clip{clip:02d}';assembly=json.loads((a.source/name/'parametric_assemblies.json').read_text());ratio=assembly['table']['width']/base['table']['width'];items=json.loads(json.dumps(parts))
    for item in items:
        item['center']=(np.array(item['center'])*ratio).tolist()
        for key in ['radii','dimensions']:
            if key in item:item[key]=(np.array(item[key])*ratio).tolist()
        for key in ['height','radius']:
            if key in item:item[key]*=ratio
    assembly['table_accessories']=dict(parts=items,source_clip=1,source_sha256=base['source_sha256'],landmarks_px=dict(paddle_center=[980,543],paddle_tip=[1027,545],paddle_neck=[936,538],handle_end=[907,531],paddle_side=[982,553],ball_center=[1057,528]),inferred=['Thicknesses, ball radius, unseen surfaces and intrinsic colors','Stationary relative to shared tabletop; visibility in other clips unverified'],candidate_only=True)
    local_scale=scale*ratio
    assembly['table']['underframe']=dict(apron_height=.065*local_scale,apron_thickness=.018*local_scale,leg_width=.055*local_scale,crossbar_width=.04*local_scale,brace_width=.025*local_scale,brace_color_srgb=[.55,.08,.09],provenance='Black edge apron and red diagonal folding braces visible in clip01; section sizes and unseen symmetric supports are inferred category priors',candidate_only=True)
    target=a.destination/name;target.mkdir();(target/'parametric_assemblies.json').write_text(json.dumps(assembly,indent=2))
print('TABLE_ACCESSORIES_REGISTERED',json.dumps(parts),flush=True)
