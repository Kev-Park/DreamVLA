"""Source-outline anchored storage with explicit inferred depth and floor support."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('assemblies', type=Path)
p.add_argument('rooms', type=Path)
p.add_argument('proposal_receipt', type=Path)
p.add_argument('destination', type=Path)
a = p.parse_args()
base = json.loads((a.assemblies/'clip01/parametric_assemblies.json').read_text())
room = json.loads((a.rooms/'clip01/room_planes.json').read_text())
proposal = json.loads(a.proposal_receipt.read_text())
assert proposal['complete'] and proposal['input_identity']['image_sha256'] == base['source_sha256']
annotations = json.loads(Path(__file__).with_name('demo_v12_annotations.json').read_text())
outline = np.array(next(x for x in annotations['sam3d_objects'] if x['name']=='rear_storage_crate')['polygons'][0])
scale = base['table']['width']/1.525
cam = base['camera']; C = np.array(cam['position']); R = np.array(cam['camera_to_world_rotation']); K = np.array(cam['intrinsics'])
corners = np.array(room['curtains'][0]['corners'])
u = corners[1]-corners[0]; u[2]=0; u/=np.linalg.norm(u)
n = np.cross(u, [0,0,1.])
if (C-corners[0])@n > 0: n=-n
# Behind the curtain, with clearance for cloth folds. All supports are behind it.
clearance = room['curtains'][0]['fold_amplitude_m'] + .06*scale
plane = corners[0]+n*clearance
ray = np.column_stack((outline, np.ones(len(outline))))@np.linalg.inv(K).T@R.T
t = ((plane-C)@n)/(ray@n)
assert np.all(t>0)
points = C+t[:,None]*ray
along = points@u
width = float(np.ptp(along)); bottom=float(points[:,2].min()); top=float(points[:,2].max())
height=top-bottom; depth=.55*width; rail=.012*scale
center = plane+u*((along.min()+along.max())/2-plane@u)+n*depth/2
center[2]=bottom
yaw=float(np.arctan2(u[1],u[0])); parts=[]
def add(name, local, dimensions, color):
    pos=center+u*local[0]+n*local[1]+np.array([0,0,local[2]])
    parts.append(dict(name=name,kind='box',center=pos.tolist(),dimensions=list(map(float,dimensions)),yaw=yaw,color_srgb=color,roughness=.8))
dark=[.12,.19,.19]; steel=[.12,.13,.13]
add('rear_storage_base',[0,0,rail/2],[width,depth,rail],dark)
for side in [-1,1]:
    for level in [0,height/2,height-rail]:
        add(f'rear_storage_long_{side}_{level}',[0,side*(depth-rail)/2,level+rail/2],[width,rail,rail],dark)
        add(f'rear_storage_short_{side}_{level}',[side*(width-rail)/2,0,level+rail/2],[rail,depth,rail],dark)
    for i in range(7):
        add(f'rear_storage_front_rib_{side}_{i}',[(width-rail)*(i/6-.5),side*(depth-rail)/2,height/2],[rail,rail,height],dark)
    for i in range(4):
        add(f'rear_storage_side_rib_{side}_{i}',[side*(width-rail)/2,(depth-rail)*(i/3-.5),height/2],[rail,rail,height],dark)
support=.025*scale
add('rear_storage_support_top',[0,0,-support/2],[width,depth,support],steel)
legheight=bottom-support
assert legheight>0 and min(width,depth,height)>rail
for x in [-1,1]:
    for y in [-1,1]:
        add(f'rear_storage_support_leg_{x}_{y}',[x*(width-support)/2,y*(depth-support)/2,-support-legheight/2],[support,support,legheight],steel)
# The assembly must fit between the cloth and the rear wall, including its depth.
wall=next(x for x in room['enclosure']['parts'] if x['name']=='rear_wall')
for part in parts:
    c=np.array(part['center']); d=np.array(part['dimensions'])
    for x in [-.5,.5]:
        for y in [-.5,.5]:
            q=c+u*d[0]*x+n*d[1]*y
            assert q[1]<wall['center'][1]-wall['dimensions'][1]/2, 'Storage overlaps rear wall'
            assert (q-corners[0])@n >= clearance-1e-8, 'Storage intersects curtain envelope'
a.destination.mkdir(parents=True,exist_ok=False)
for clip in range(1,7):
    name=f'clip{clip:02d}'; assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text())
    ratio=assembly['table']['width']/base['table']['width']; items=json.loads(json.dumps(parts))
    for part in items:
        for key in ['center','dimensions']:part[key]=(np.array(part[key])*ratio).tolist()
    assembly['background_storage']=dict(parts=items,source_outline_px=outline.tolist(),source_clip=1,
        source_sha256=base['source_sha256'],proposal_receipt_sha256=hashlib.sha256(a.proposal_receipt.read_bytes()).hexdigest(),
        inferred=['Hidden depth 0.55 times visible width','Floor-supported rack concealed by curtain','Rib counts and intrinsic dark-plastic finish'],
        candidate_only=True,curtain_clearance_m=clearance*ratio,task_motion_unchanged=True)
    dst=a.destination/name; dst.mkdir(); (dst/'parametric_assemblies.json').write_text(json.dumps(assembly,indent=2))
print('BACKGROUND_STORAGE_REGISTERED',json.dumps(dict(width=width,depth=depth,height=height,bottom=bottom,parts=len(parts))),flush=True)
