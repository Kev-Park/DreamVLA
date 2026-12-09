"""Shared enclosure proposal using upper-image evidence and explicit completion.

One physical room serves every camera. Monocular depth residuals are retained;
unseen front/side extents and light layout remain inferred, not measured.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('assemblies',type=Path);p.add_argument('rooms',type=Path);p.add_argument('upper',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
upper=json.loads((a.upper/'upper_room_summary.json').read_text());centers=[];heights=[];bounds=[];colors=[]
for report in upper:
    for kind,row in report['regions'].items():
        if not row['available']:continue
        if kind=='ceiling':
            if row['inlier_fraction']>.4:heights.append(row['offset'])
        elif row['inlier_fraction']>.7:
            box=np.array(row['bounds']);centers.append(box.mean(0));bounds.extend(box);colors.append(row['median_observed_srgb'])
if len(centers)<6 or len(heights)<2:raise ValueError('Insufficient upper room evidence')
centers=np.array(centers);bounds=np.array(bounds);height=float(np.median(heights))
# Robust shared rear-wall line. Each observed patch contributes one center so
# the much larger right-hand patch cannot overwhelm the other observations.
from scipy.optimize import least_squares
fit=least_squares(lambda x:centers[:,1]-(x[0]*centers[:,0]+x[1]),[0,float(np.median(centers[:,1]))],loss='soft_l1',f_scale=.2)
slope,intercept=fit.x;wall_normal=np.array([-slope,1.]);wall_normal/=np.linalg.norm(wall_normal)
canonical_room=json.loads((a.rooms/'clip01/room_planes.json').read_text());first=json.loads((a.assemblies/'clip01/parametric_assemblies.json').read_text());base_scale=first['table']['width']/1.525
all_static=np.concatenate([np.array(x['corners'])/base_scale for x in canonical_room['curtains']])
xlo=float(min(bounds[:,0].min(),all_static[:,0].min())-.35);xhi=float(max(1.37,all_static[:,0].max())+.85)
front=float(first['camera']['position'][1]/base_scale-.9)
rear_left=slope*xlo+intercept;rear_right=slope*xhi+intercept
parts=[];wall_color=np.median(colors,axis=0).tolist()
def box(name,center,size,color,parent,yaw=0.):
    parts.append(dict(name=name,shape='box',center=list(center),dimensions=list(size),yaw=float(yaw),material=dict(basecolor_srgb=color,roughness=.85),connected_to=parent))
def wall(name,start,end):
    start=np.array(start);end=np.array(end);edge=end-start
    box(name,[*(start+end)/2,height/2],[np.linalg.norm(edge),.1,height],wall_color,'floor',np.arctan2(edge[1],edge[0]))
wall('rear_wall',[xlo,rear_left],[xhi,rear_right]);wall('side_left',[xlo,front],[xlo,rear_left]);wall('side_right',[xhi,front],[xhi,rear_right]);wall('front_wall',[xlo,front],[xhi,front])
rear=max(rear_left,rear_right);center=np.array([(xlo+xhi)/2,(front+rear)/2]);span=np.array([xhi-xlo,rear-front])
box('ceiling',[*center,height],[*span,.1],[.73,.72,.66],'walls')
for index,fraction in enumerate((.25,.65)):
    y=front+span[1]*fraction
    box(f'ceiling_channel_{index}',[center[0],y,height-.09],[span[0],.07,.18],[.45,.46,.43],'ceiling')
    box(f'light_mount_{index}',[center[0],y,height-.23],[1.25,.12,.10],[.55,.55,.52],f'ceiling_channel_{index}')
    box(f'light_diffuser_{index}',[center[0],y,height-.285],[1.18,.10,.01],[.95,.94,.86],f'light_mount_{index}')
enclosure=dict(height=height,parts=parts,bounds_xy=[[xlo,front],[xhi,rear]],candidate_only=True,
    evidence=dict(ceiling_heights=heights,rear_wall_y_equals_slope_x_plus_intercept=fit.x.tolist(),wall_patch_residuals_m=fit.fun.tolist()),
    assumptions=['Upper-image regions and monocular depth are uncertain','One shared floor-to-ceiling height across clips','Front/side completion and fixture layout are inferred'])
(a.destination/'shared_enclosure_parameters.json').write_text(json.dumps(enclosure,indent=2))
for clip in range(1,7):
    name=f'clip{clip:02d}';room=json.loads((a.rooms/name/'room_planes.json').read_text());assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text());scale=assembly['table']['width']/1.525
    room['enclosure']=copy.deepcopy(enclosure);room['enclosure']['height']*=scale
    room['enclosure']['bounds_xy']=(np.array(enclosure['bounds_xy'])*scale).tolist()
    for part in room['enclosure']['parts']:
        for key in ['center','dimensions']:part[key]=(np.array(part[key])*scale).tolist()
    room['floor']['xy_bounds']=(np.array([[xlo-.1,front-.1],[xhi+.1,rear+.1]])*scale).tolist()
    target=a.destination/name;target.mkdir();(target/'room_planes.json').write_text(json.dumps(room,indent=2))
print('SHARED_ENCLOSURE',height,fit.x.tolist(),flush=True)
