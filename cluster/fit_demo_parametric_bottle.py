"""Fit editable lathe controls and intrinsic UV color from a SAM3D proposal.

The proposal is evidence only. Height is an explicit scale prior; asymmetric
cap/handle details and unseen colors remain uncertain and are reported.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from PIL import Image
import trimesh

p=argparse.ArgumentParser();p.add_argument('proposal',type=Path);p.add_argument('destination',type=Path);p.add_argument('--height',type=float,default=.28);a=p.parse_args()
if not 0<a.height<2:raise ValueError('Invalid bottle height')
a.destination.mkdir(parents=True,exist_ok=False)
scene=trimesh.load(a.proposal,force='scene',process=False);mesh=scene.dump(concatenate=True)
v=np.asarray(mesh.vertices);color=np.asarray(mesh.visual.vertex_colors)[:,:3]/255.
# glTF Y-up to Z-up, preserving handedness.
v=v[:,[0,2,1]]*np.array([1,-1,1]);low,high=v[:,2].min(),v[:,2].max();height=high-low
z=(v[:,2]-low)/height;body=(z>.15)&(z<.65);center=np.median(v[body,:2],axis=0)
xy=(v[:,:2]-center)/height;radius=np.linalg.norm(xy,axis=1)
knots=np.linspace(0,1,41);values=[];counts=[]
for knot in knots:
    selected=abs(z-knot)<.018;counts.append(int(selected.sum()));values.append(float(np.quantile(radius[selected],.85)) if selected.any() else np.nan)
values=np.array(values);good=np.isfinite(values)
values=np.interp(knots,knots[good],values[good]);values=median_filter(values,size=3,mode='nearest')
if (values<=0).any():raise ValueError('Degenerate profile')
predicted=np.interp(z,knots,values);errors=abs(predicted-radius)*a.height
# A true surface-local cylindrical unwrap remains attached when the camera moves.
tree=cKDTree(np.column_stack([xy,z]));width,height_px=1024,512;u,w=np.meshgrid((np.arange(width)+.5)/width,1-(np.arange(height_px)+.5)/height_px)
query_radius=np.interp(w.ravel(),knots,values);angle=u.ravel()*2*np.pi
queries=np.column_stack([query_radius*np.cos(angle),query_radius*np.sin(angle),w.ravel()])
distance,indices=tree.query(queries,k=4,workers=1)
weights=1/np.maximum(distance,1e-6)**2;weights/=weights.sum(1,keepdims=True)
linear=(color[indices]*weights[...,None]).sum(1);srgb=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
Image.fromarray(np.uint8(np.clip(srgb.reshape(height_px,width,3),0,1)*255)).save(a.destination/'bottle_color.png')
controls=[dict(height_fraction=float(t),radius_fraction=float(r)) for t,r in zip(knots,values)]
report=dict(shape='surface_of_revolution',height_m=a.height,profile=controls,
    material=dict(basecolor='bottle_color.png',mapping='cylindrical surface UV',color_space='sRGB PNG converted from linear glTF vertex colors',roughness=.55,metallic=.05),
    source_sha256=hashlib.sha256(a.proposal.read_bytes()).hexdigest(),source=str(a.proposal),source_height_normalized=float(height),
    radial_error_median_m=float(np.median(errors[body])),radial_error_p95_m=float(np.quantile(errors[body],.95)),
    full_shape_error_p95_m=float(np.quantile(errors,.95)),texture_surface_distance_p95_m=float(np.quantile(distance[:,0],.95)*a.height),
    limitations=['Height is a prior, not measured calibration','Axisymmetric fit omits cap-handle asymmetry','Color comes from a learned proposal including invented unseen detail','Not integrated into scene or collision model'],candidate_only=True)
(a.destination/'bottle_parameters.json').write_text(json.dumps(report,indent=2))
segments=96;vertices=[];tex=[];normals=[];slopes=np.gradient(values,knots)
for row,(z0,r0) in enumerate(zip(knots,values)):
    for j in range(segments+1):
        angle=2*np.pi*j/segments;vertices.append([a.height*r0*np.cos(angle),a.height*r0*np.sin(angle),a.height*z0]);tex.append([j/segments,z0]);normal=np.array([np.cos(angle),np.sin(angle),-slopes[row]]);normals.append((normal/np.linalg.norm(normal)).tolist())
faces=[]
for i in range(len(knots)-1):
    for j in range(segments):
        first=i*(segments+1)+j;faces.extend([[first,first+1,first+segments+2],[first,first+segments+2,first+segments+1]])
for row,up in [(0,False),(len(knots)-1,True)]:
    center_id=len(vertices);vertices.append([0,0,a.height*knots[row]]);tex.append([.5,float(knots[row])]);normals.append([0,0,1 if up else -1])
    for j in range(segments):
        edge=row*(segments+1)+j;faces.append([center_id,edge,edge+1] if up else [center_id,edge+1,edge])
with (a.destination/'bottle.obj').open('w') as f:
    f.write('mtllib bottle.mtl\nusemtl bottle\n')
    for v0 in vertices:f.write('v '+' '.join(map(str,v0))+'\n')
    for uv0 in tex:f.write('vt '+' '.join(map(str,uv0))+'\n')
    for normal in normals:f.write('vn '+' '.join(map(str,normal))+'\n')
    for face in faces:
        cap_normal=face[0] if face[0]>=len(vertices)-2 else None
        f.write('f '+' '.join(f'{x+1}/{x+1}/{(cap_normal if cap_normal is not None else x)+1}' for x in face)+'\n')
(a.destination/'bottle.mtl').write_text('newmtl bottle\nKd 1 1 1\nmap_Kd bottle_color.png\n')
print('PARAMETRIC_BOTTLE',json.dumps(report),flush=True)
