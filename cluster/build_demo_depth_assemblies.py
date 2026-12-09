"""Editable table/hoist calibration candidate from image and relative-depth evidence.

Static assembly pilot only: does not alter the viewer, human or robot tracks.
The mast is constrained to a base beam and all casters share a floor plane.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser();p.add_argument('depth',type=Path);p.add_argument('tables',type=Path);p.add_argument('background',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=False)
ann=json.loads(Path(__file__).with_name('demo_v12_annotations.json').read_text())['mobile_stand']
background=json.loads(a.background.read_text());root=Path.home()/'kevin/eval_videos/demo_reconstruction_v12';shared=None;reports=[]
for clip in range(1,7):
    name=f'clip{clip:02d}';src=root/name;target=a.destination/name;target.mkdir()
    old=json.loads((src/'retarget_receipt.json').read_text());scale=old['human_to_robot_scale']
    d=json.loads((a.depth/name/'receipt.json').read_text());table=json.loads((a.tables/name/'parametric_table_evidence.json').read_text());K=np.array(d['intrinsics_pixels'])
    if background['source_images'][name]!=d['source_sha256'] or table['source_sha256']!=d['source_sha256']:raise ValueError('Evidence source mismatch')
    normal=np.array(table['normal_camera']);axis=np.array(table['length_axis_camera']);R=np.stack([axis,np.cross(normal,axis),normal]);np.testing.assert_allclose(R@R.T,np.eye(3),atol=1e-5)
    if np.linalg.det(R)<.999:raise ValueError('Camera basis is not right handed')
    depth_scale=1.525*scale/table['width_relative'];height=.76*scale
    C=np.array([0.,0.,height])-np.array(table['center_camera_relative'])@R.T*depth_scale
    def project(points):
        q=(np.asarray(points)-C)@R@K.T;return q[...,:2]/q[...,2:]
    def ground(pixel,z=.04*scale):
        ray=R@np.linalg.solve(K,np.r_[pixel,1.]);return C+ray*((z-C[2])/ray[2])
    observed=np.array(ann['base_corners']+[ann['mast_foot'],ann['mast_center_at_height']],float)
    valid=(observed[:,0]>=0)&(observed[:,0]<1220)&(observed[:,1]>=0)&(observed[:,1]<960)
    if clip!=1:
        row=next(x for x in background['clips'] if x['clip']==clip)
        observed=np.array(row['transferred_stand_landmarks_px']);valid=(np.array(row['nearby_inlier_counts'])>=3)&(np.array(row['nearest_inlier_distance_px'])<40)
        valid&=(observed[:,0]>=0)&(observed[:,0]<1220)&(observed[:,1]>=0)&(observed[:,1]<960)
    seed=np.array([ground(x) for x in observed[:4]]);center=seed.mean(0);edge=seed[1]-seed[0];yaw=np.arctan2(edge[1],edge[0])
    def points(x):
        hx,hy=(x[3:5] if shared is None else np.array(shared['half_extents_m'])*scale)
        t,mast_height=(x[5:7] if shared is None else (shared['mast_fraction'],shared['mast_height_m']*scale))
        corners=np.array([[-hx,-hy,0],[hx,-hy,0],[hx,hy,0],[-hx,hy,0]])@Rotation.from_euler('z',x[2]).as_matrix().T+[x[0],x[1],.04*scale]
        foot=corners[0]*(1-t)+corners[3]*t;top=foot+[0,0,mast_height]
        return np.vstack([corners,foot,top])
    if shared is None:
        x0=np.r_[center[:2],yaw,np.linalg.norm(seed[1]-seed[0])/2,np.linalg.norm(seed[2]-seed[1])/2,.4,2.*scale]
        lower=np.r_[center[:2]-2,yaw-np.pi,.05,.05,0.,.5*scale];upper=np.r_[center[:2]+2,yaw+np.pi,2.,2.,1.,3.5*scale]
    else:x0=np.r_[center[:2],yaw];lower=x0-[2,2,np.pi];upper=x0+[2,2,np.pi]
    def residual(x):return (project(points(x))[valid]-observed[valid]).ravel()
    fit=least_squares(residual,np.clip(x0,lower,upper),bounds=(lower,upper),max_nfev=400)
    assembly=points(fit.x)
    if shared is None:shared=dict(half_extents_m=(fit.x[3:5]/scale).tolist(),mast_fraction=float(fit.x[5]),mast_height_m=float(fit.x[6]/scale))
    table_corners=np.array(table['corners_camera_relative'])@R.T*depth_scale+C
    parts=[]
    for i in range(4):parts.append(dict(name=f'base_beam_{i}',shape='box_beam',start=assembly[i].tolist(),end=assembly[(i+1)%4].tolist(),cross_section=[.035*scale,.04*scale],material='painted_dark_steel'))
    parts.append(dict(name='mast',shape='box_beam',start=assembly[4].tolist(),end=assembly[5].tolist(),cross_section=[.045*scale,.045*scale],material='painted_dark_steel',connected_to='base_beam_3'))
    for i in range(4):parts.append(dict(name=f'caster_{i}',shape='caster_assembly',floor_contact=[*assembly[i,:2],0.],radius=.025*scale,connected_to=f'base_beam_{i}',material='rubber_and_steel'))
    report=dict(candidate_only=True,scope='Table and connected mobile-base/mast calibration; boom/rigging, full room and motions not integrated',
        source_sha256=d['source_sha256'],camera=dict(intrinsics=K.tolist(),camera_to_world_rotation=R.tolist(),position=C.tolist()),
        table=dict(corners=table_corners.tolist(),height=height,width=1.525*scale,length=2.74*scale,material='blue_painted_tabletop'),
        mobile_stand=dict(shared_physical_dimensions=shared,parts=parts,observed_landmarks_px=observed.tolist(),valid_landmarks=valid.tolist(),projected_landmarks_px=project(assembly).tolist(),landmark_rmse_px=float(np.sqrt(np.mean(residual(fit.x)**2)))),
        assumptions=['Regulation tabletop dimensions are a category prior, not measurement','Common stand dimensions across clips; scale follows existing robot embodiment ratio','Visible floor and table are parallel; no new motion fit has been applied'])
    (target/'parametric_assemblies.json').write_text(json.dumps(report,indent=2));reports.append(dict(clip=clip,stand_rmse_px=report['mobile_stand']['landmark_rmse_px']))
    image=cv2.imread(str(a.depth/name/'source.png'))
    for pair in [(0,1),(1,2),(2,3),(3,0),(4,5)]:
        q=project(assembly[list(pair)]);cv2.line(image,tuple(np.rint(q[0]).astype(int)),tuple(np.rint(q[1]).astype(int)),(0,220,0),3)
    for point,ok in zip(observed,valid):
        if ok:cv2.circle(image,tuple(np.rint(point).astype(int)),5,(0,0,255),-1)
    cv2.imwrite(str(target/'assembly_overlay.png'),image)
    print('DEPTH_ASSEMBLY',clip,reports[-1],flush=True)
(a.destination/'assembly_summary.json').write_text(json.dumps(dict(clips=reports,shared=shared),indent=2))
