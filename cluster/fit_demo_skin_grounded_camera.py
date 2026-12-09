"""Calibrate a scene camera with corrected skin support and fixed intrinsics.

Diagnostic only. Keeps the source poses unchanged, and reports scene reprojection
cost plus independent floor/table checks over exactly the requested frames.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np,torch
from scipy.optimize import least_squares,minimize
from scipy.spatial.transform import Rotation
from demo_human_surface import load_surface
from demo_triangle_box import triangle_box_overlap

p=argparse.ArgumentParser()
for key in ['source','sequence','assembly','destination']:p.add_argument(key,type=Path)
p.add_argument('--frame-range',type=int,nargs=2,required=True);a=p.parse_args();src=a.source.resolve();h=np.load(src/'human_parameters.npz');seq=np.load(a.sequence);assembly=json.loads(a.assembly.read_text());first,last=a.frame_range
if not 0<=first<=last<len(h['incam_body_pose']):raise ValueError('Invalid range')
meta=json.loads((src/'retarget_receipt.json').read_text());cam=assembly['camera'];K=np.array(cam['intrinsics']);R0=np.array(cam['camera_to_world_rotation']);C0=np.array(cam['position']);scale=meta['human_to_robot_scale']
if not np.allclose(K,meta['camera_intrinsics'],atol=1e-6,rtol=0):raise ValueError('Shared intrinsics required')
a.destination.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);faces=np.asarray(model.faces)
if not np.array_equal(faces,seq['faces']):raise ValueError('Topology mismatch')
skins=[]
for f in range(first,last+1):
    model.other_default_pose=torch.tensor(h['incam_other_pose'][f:f+1])
    with torch.no_grad():v=model(**{k:torch.tensor(h['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']})[0].numpy()
    skins.append((v+seq['offsets'][f])*scale)
skins=np.array(skins);parts={x['name']:x for x in assembly['mobile_stand']['parts']};stand=np.array([parts[f'base_beam_{i}']['start'] for i in range(4)]+[parts['mast']['start'],parts['mast']['end']]);valid=np.array(assembly['mobile_stand']['valid_landmarks'],bool);table=np.array(assembly['table']['corners'])[:2]
def project(points,R,C,intrinsics=K):
    q=(points-C)@R@intrinsics.T;return q[:,:2]/q[:,2:]
previous=assembly['previous_camera'];observed=np.vstack([project(table,np.array(previous['camera_to_world_rotation']),np.array(previous['position']),np.array(previous['intrinsics'])),np.array(assembly['mobile_stand']['observed_landmarks_px'])[valid]])
points=np.vstack([table,stand[valid]])
def unpack(v):return Rotation.from_rotvec(v[:3]).as_matrix()@R0,C0+v[3:]
def minimum_heights(R,C):return (skins@R[2]+C[2]).min(1)
def residual(v):
    R,C=unpack(v)
    return np.r_[(project(points,R,C)-observed).ravel(),(minimum_heights(R,C)-.0002)*1000/np.sqrt(len(skins)),v*2]
fit=least_squares(residual,np.zeros(6),bounds=([-0.15]*3+[-.3]*3,[.15]*3+[.3]*3),max_nfev=200)
R,C=unpack(fit.x);guard=max(0.,.0002-float(minimum_heights(R,C).min()));C[2]+=guard
warm=fit.x.copy();warm[5]+=guard
def objective(v):
    R,C=unpack(v);error=project(points,R,C)-observed
    return float(np.sum(error**2)+4*np.sum(v**2))
constrained=minimize(objective,warm,method='SLSQP',bounds=[(-.15,.15)]*3+[(-.3,.3)]*3,
    constraints=[dict(type='ineq',fun=lambda v:minimum_heights(*unpack(v))-.0002)],
    options=dict(maxiter=200,ftol=1e-8))
R,C=unpack(constrained.x)
rows=[];s=assembly['table']['width']/1.525;center=np.array([0,0,assembly['table']['height']-.012*s]);half=np.array([assembly['table']['length']/2,assembly['table']['width']/2,.012*s])
for frame,skin in zip(range(first,last+1),skins):
    world=skin@R.T+C;q=world-center;inside=np.minimum(half-q,q+half).min(-1)
    rows.append(dict(frame=frame,minimum_skin_height_m=float(world[:,2].min()),table_interior_vertices=int((inside>1e-8).sum()),maximum_table_vertex_depth_m=float(max(0.,inside.max())),table_triangle_crossings=int(triangle_box_overlap(q[faces],half).sum())))
report=dict(candidate_only=True,optimizer_success=bool(constrained.success),optimizer_message=constrained.message,hard_floor_constraint_pass=bool(minimum_heights(R,C).min()>=.0002-1e-8),camera=dict(intrinsics=K.tolist(),camera_to_world_rotation=R.tolist(),position=C.tolist()),calibration_basis='Corrected skin minimum heights as hard inequalities over explicitly listed frames; source poses and intrinsics unchanged',frame_range=[first,last],all_source_frames_checked=first==0 and last+1==len(h['incam_body_pose']),scene_landmark_rmse_px=float(np.sqrt(np.mean((project(points,R,C)-observed)**2))),maximum_skin_height_spread_m=float(np.ptp(minimum_heights(R,C))),warm_start_clearance_guard_m=guard,postfit_clearance_guard_m=0.,frames=rows,input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [src/'human_parameters.npz',a.sequence,a.assembly]},scope='Camera diagnostic only, not full scene or motion certification; other static assets, object contacts, robot, continuity and physical stability not checked')
(a.destination/'skin_grounded_camera_diagnostic.json').write_text(json.dumps(report,indent=2));print('SKIN_GROUNDED_CAMERA',json.dumps(report),flush=True)
