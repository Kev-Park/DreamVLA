"""Reconcile repeated room observations into one editable physical curtain set.

MoGe residual slabs of the same cloth must not become overlapping independent
walls. Cluster near-parallel planes, balance clips equally, and retain residuals.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('assemblies',type=Path);p.add_argument('rooms',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
rooms=[];scales=[];observations=[]
for clip in range(1,7):
    name=f'clip{clip:02d}';room=json.loads((a.rooms/name/'room_planes.json').read_text());assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text())
    scale=assembly['table']['width']/1.525;scales.append(scale);rooms.append(room)
    for curtain in room['curtains']:
        c=np.array(curtain['corners'])/scale;axis=c[1,:2]-c[0,:2];axis/=np.linalg.norm(axis);normal=np.array([-axis[1],axis[0]])
        if normal[np.abs(normal).argmax()]<0:normal=-normal
        observations.append(dict(clip=clip,name=curtain['name'],normal=normal,center=c[:2,:2].mean(0),corners=c,weight=curtain['evidence_pixels'],material=curtain['material']))
groups=[];unmatched=[]
for row in observations:
    match=None
    for index,group in enumerate(groups):
        seed=group[0]
        angle=np.degrees(np.arccos(np.clip(abs(row['normal']@seed['normal']),0,1)))
        gap=abs((row['center']-seed['center'])@seed['normal'])
        if angle<15 and gap<.35:match=index;break
    if match is None:groups.append([row])
    else:groups[match].append(row)
shared=[];diagnostics=[]
for group in groups:
    clips=sorted({x['clip'] for x in group})
    if len(clips)<4:
        unmatched.extend([dict(clip=x['clip'],name=x['name'],reason='Plane lacks support from at least four clips') for x in group]);continue
    weights=np.array([x['weight']/sum(y['weight'] for y in group if y['clip']==x['clip']) for x in group]);weights/=weights.sum()
    n0=group[0]['normal'];normals=np.array([x['normal']*(1 if x['normal']@n0>=0 else -1) for x in group]);normal=(normals*weights[:,None]).sum(0);normal/=np.linalg.norm(normal);axis=np.array([-normal[1],normal[0]])
    centers=np.array([x['center'] for x in group]);offset=float(np.median(centers@normal));all_corners=np.concatenate([x['corners'] for x in group]);along=all_corners[:,:2]@axis
    low,high=np.quantile(along,[.02,.98]);height=float(np.median([x['corners'][2,2] for x in group]));ends=np.array([normal*offset+axis*low,normal*offset+axis*high])
    color=(np.array([x['material']['basecolor_rgb'] for x in group])*weights[:,None]).sum(0)
    shared.append(dict(name=f'curtain_shared_{len(shared)}',shape='vertical_parametric_cloth',corners=[[*ends[0],0],[*ends[1],0],[*ends[1],height],[*ends[0],height]],
        fold_amplitude_m=.012,fold_pitch_m=.16,material=dict(basecolor_rgb=color.tolist(),roughness=.95,metallic=0.,mapping='surface-local metric UV; no camera projection'),
        support=dict(type='top_rail_with_posts',foot_z=0.,top_z=height),shared_physical_geometry=True))
    diagnostics.append(dict(observations=[dict(clip=x['clip'],name=x['name']) for x in group],supported_clips=clips,
        normal_distance_residual_m=(centers@normal-offset).tolist(),maximum_normal_disagreement_degrees=float(np.degrees(np.arccos(np.clip(normals@normal,-1,1))).max())))
if len(shared)<2:raise RuntimeError('Insufficient repeated evidence for shared room')
canonical=dict(curtains=shared,diagnostics=diagnostics,rejected_observations=unmatched,
    provenance='All six depth candidates normalized by category-based table scale; near-parallel slabs merged with equal aggregate weight per clip',
    limitations=['Category scale is not metric measurement','Depth planes remain uncertain','Contour and multi-view residual checks still required'])
(a.destination/'shared_room_parameters.json').write_text(json.dumps(canonical,indent=2))
for index,room in enumerate(rooms):
    scale=scales[index];room=copy.deepcopy(room);room['curtains']=copy.deepcopy(shared)
    for curtain in room['curtains']:
        curtain['corners']=(np.array(curtain['corners'])*scale).tolist()
        for key in ['fold_amplitude_m','fold_pitch_m']:curtain[key]*=scale
        curtain['support']['top_z']*=scale
    # One physical mat footprint, rather than person-shaped per-clip estimates.
    mat=copy.deepcopy(rooms[0]['rubber_mat']);ratio=scale/scales[0]
    mat['corners']=(np.array(mat['corners'])*ratio).tolist();mat['thickness_m']*=ratio
    if mat['parameters']:
        for key in ['center_xy','size_xy']:mat['parameters'][key]=(np.array(mat['parameters'][key])*ratio).tolist()
    mat['observed_contour']=room['rubber_mat']['observed_contour'];mat['provenance']='Shared clip01 rectangular completion; per-clip observed contour retained only as evidence'
    room['rubber_mat']=mat;room['shared_room_parameters']=str(a.destination/'shared_room_parameters.json')
    target=a.destination/f'clip{index+1:02d}';target.mkdir();(target/'room_planes.json').write_text(json.dumps(room,indent=2))
print('SHARED_ROOM',len(shared),'planes',len(unmatched),'unmatched proposals',flush=True)
