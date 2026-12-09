"""Check corrected human skin against the rebuilt tabletop before integration.

Limited diagnostic: floor and tabletop only; never a whole-scene clearance gate.
No source motion, object route or scene is changed.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np,torch
from demo_human_surface import load_surface
from demo_triangle_box import triangle_box_overlap

p=argparse.ArgumentParser()
for name in ['source','sequence','assembly','destination']:p.add_argument(name,type=Path)
p.add_argument('--frame-range',type=int,nargs=2,required=True);a=p.parse_args();src=a.source.resolve();h=np.load(src/'human_parameters.npz');seq=np.load(a.sequence);assembly=json.loads(a.assembly.read_text());first,last=a.frame_range
if not 0<=first<=last<len(h['incam_body_pose']):raise ValueError('Invalid range')
old=json.loads((src/'retarget_receipt.json').read_text());cam=assembly['camera']
if not np.allclose(cam['intrinsics'],old['camera_intrinsics'],atol=1e-6,rtol=0):raise ValueError('This diagnostic requires shared intrinsics')
R=np.array(cam['camera_to_world_rotation']);C=np.array(cam['position']);scale=old['human_to_robot_scale'];table=assembly['table'];s=table['width']/1.525
center=np.array([0.,0.,table['height']-.012*s]);half=np.array([table['length']/2,table['width']/2,.012*s])
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);faces=np.asarray(model.faces)
if not np.array_equal(faces,seq['faces']):raise ValueError('Topology mismatch')
a.destination.mkdir(parents=True,exist_ok=False);rows=[]
for frame in range(first,last+1):
    model.other_default_pose=torch.tensor(h['incam_other_pose'][frame:frame+1])
    with torch.no_grad():v=model(**{k:torch.tensor(h['incam_'+k][frame:frame+1]) for k in ['body_pose','betas','global_orient','transl']})[0].numpy()
    world=(v+seq['offsets'][frame])@R.T*scale+C;q=world-center
    interior=np.minimum(half-q,q+half).min(-1);crossing=triangle_box_overlap(q[faces],half)
    rows.append(dict(frame=frame,floor_penetrating_vertices=int((world[:,2]<-1e-8).sum()),maximum_floor_depth_m=float(max(0.,-world[:,2].min())),table_interior_vertices=int((interior>1e-8).sum()),maximum_table_vertex_depth_m=float(max(0.,interior.max())),table_triangle_crossings=int(crossing.sum())))
    print('SHARED_TABLE_FRAME',json.dumps(rows[-1]),flush=True)
report=dict(complete=True,frames=rows,input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [src/'human_parameters.npz',a.sequence,a.assembly]},scene_and_motion_unchanged=True,scope='Discrete corrected human skin versus rebuilt floor/tabletop only; table underframe, other assets, robot and moving-object contacts not covered',not_a_whole_scene_clearance_certificate=True)
(a.destination/'shared_table_integration_audit.json').write_text(json.dumps(report,indent=2))
