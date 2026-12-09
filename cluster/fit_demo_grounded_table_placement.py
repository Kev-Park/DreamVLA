"""Fit tabletop placement to image edges with a fixed skin-grounded camera.

Category dimensions/height and source motion stay fixed. Candidate placements
are independently checked against all supplied human skin frames before selection.
This covers the tabletop only, not its underframe or the entire scene.
"""
import argparse,copy,hashlib,json,os,sys
from pathlib import Path
import cv2,numpy as np,torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from demo_human_surface import load_surface
from demo_triangle_box import triangle_box_overlap

p=argparse.ArgumentParser()
for key in ['source','sequence','assembly','camera','evidence','destination']:p.add_argument(key,type=Path)
p.add_argument('--clip',type=int,required=True);a=p.parse_args();src=a.source.resolve();h=np.load(src/'human_parameters.npz');seq=np.load(a.sequence);assembly=json.loads(a.assembly.read_text());camera=json.loads(a.camera.read_text());evidence=next(r for r in json.loads(a.evidence.read_text())['clips'] if r['clip']==a.clip)
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
if evidence['source_sha256']!=assembly['source_sha256']:raise ValueError('Image evidence mismatch')
source_image=Path.home()/f'kevin/eval_videos/demo_reconstruction_v12/clip{a.clip:02d}/source_start.png'
if sha(source_image)!=evidence['source_sha256']:raise ValueError('Source image changed')
for path in [src/'human_parameters.npz',a.sequence,a.assembly]:
    if camera['input_sha256'].get(str(path.resolve()))!=sha(path):raise ValueError('Grounded camera inputs differ')
if not camera['all_source_frames_checked'] or any(r['minimum_skin_height_m']<-1e-8 for r in camera['frames']):raise ValueError('Grounded baseline has unresolved floor clearance')
cam=camera['camera'];R=np.array(cam['camera_to_world_rotation']);C=np.array(cam['position']);K=np.array(cam['intrinsics']);table=assembly['table'];corners=np.array(table['corners']);observed=np.array(evidence['border_refinement']['polygon_px']);s=table['width']/1.525
def placement(v):return corners@Rotation.from_euler('z',v[2]).as_matrix().T+np.r_[v[:2],0.]
def project(points):
    q=(points-C)@R@K.T;return q[:,:2]/q[:,2:]
def distance(point,x,y):
    d=y-x;return float(np.dot(point-x,[-d[1],d[0]])/np.linalg.norm(d))
def image_residual(v):
    q=project(placement(v));return np.r_[(q[:2]-observed[:2]).ravel(),distance(observed[2],q[1],q[2]),distance(observed[3],q[0],q[3])]
fit=least_squares(lambda v:np.r_[image_residual(v),2*v],np.zeros(3),bounds=([-.3,-.3,-.25],[.3,.3,.25]),max_nfev=250)
a.destination.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);faces=np.asarray(model.faces);meta=json.loads((src/'retarget_receipt.json').read_text());skins=[]
if not np.array_equal(faces,seq['faces']):raise ValueError('Topology mismatch')
for frame in range(len(h['incam_body_pose'])):
    model.other_default_pose=torch.tensor(h['incam_other_pose'][frame:frame+1])
    with torch.no_grad():v=model(**{k:torch.tensor(h['incam_'+k][frame:frame+1]) for k in ['body_pose','betas','global_orient','transl']})[0].numpy()
    skins.append((v+seq['offsets'][frame])@R.T*meta['human_to_robot_scale']+C)
half=np.array([table['length']/2,table['width']/2,.012*s]);rows=[]
for alpha in [0.,1.,.75,.5,.25,.125]:
    v=fit.x*alpha;turn=Rotation.from_euler('z',v[2]).as_matrix();center=np.r_[v[:2],table['height']-.012*s];bad=[]
    for frame,world in enumerate(skins):
        q=(world-center)@turn;count=int(triangle_box_overlap(q[faces],half).sum())
        if count:bad.append(dict(frame=frame,triangle_crossings=count))
    row=dict(alpha=alpha,translation_xy_m=v[:2].tolist(),yaw_rad=float(v[2]),image_component_rmse_px=float(np.sqrt(np.mean(image_residual(v)**2))),failed_frames=bad,all_source_frames_checked=True,frames_checked=len(skins));rows.append(row)
    print('TABLE_PLACEMENT',json.dumps({k:value for k,value in row.items() if k!='failed_frames'}),'failed_count',len(bad),flush=True)
clear=[r for r in rows if not r['failed_frames']]
best=min(clear,key=lambda r:r['image_component_rmse_px']) if clear else None
shown=best or min(rows,key=lambda r:r['image_component_rmse_px']);v=np.r_[shown['translation_xy_m'],shown['yaw_rad']]
report=dict(candidate_only=True,optimizer_success=bool(fit.success),placements=rows,selected=best,overlay_candidate=shown,any_tabletop_clear_candidate=bool(clear),input_sha256={str(path.resolve()):sha(path) for path in [src/'human_parameters.npz',a.sequence,a.assembly,a.camera,a.evidence]},scope='Fixed grounded camera, rectangular tabletop placement and discrete human/tabletop clearance only; support structure, other objects, G1, self/continuous collision and task semantics require separate checks')
if best is not None:
    candidate=copy.deepcopy(assembly);candidate['camera']=cam;candidate['table'].update(center_xy=best['translation_xy_m'],yaw_radians=best['yaw_rad'],corners=placement(v).tolist());candidate['table_placement_diagnostic']=report
    (a.destination/'parametric_assemblies.json').write_text(json.dumps(candidate,indent=2))
(a.destination/'table_placement_diagnostic.json').write_text(json.dumps(report,indent=2))
image=cv2.imread(str(source_image))
for points,color in [(project(corners),(255,0,255)),(project(placement(v)),(0,255,255)),(observed,(0,255,0))]:cv2.polylines(image,[np.clip(points,-10000,10000).astype(np.int32)],True,color,2,cv2.LINE_AA)
cv2.imwrite(str(a.destination/'table_placement_overlay.png'),image)
