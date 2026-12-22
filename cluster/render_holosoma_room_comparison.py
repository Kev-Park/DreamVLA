"""Render frozen parametric room with registered raw Holosoma geometry caches."""
import argparse,hashlib,json,os,runpy,subprocess,sys,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('method');p.add_argument('clip');p.add_argument('--gpu',type=int,required=True);p.add_argument('--evidence-only',action='store_true');a=p.parse_args()
 base=Path.home()/'kevin/eval_videos';scripts=Path(__file__).resolve().parent
 folder=base/f'motion_room_comparison_20261221/{a.method}/{a.clip}'
 out=folder/('preview' if a.evidence_only else 'render');out.mkdir(exist_ok=False)
 owner=os.getpid();reserved=False;receipt=dict(complete=False,pid=owner,started=time.time(),method=a.method,clip=a.clip)
 def save():(out/'render_receipt.json').write_text(json.dumps(receipt,indent=2))
 save()
 try:
  parent=os.environ.get('EMBER_ROOM_RENDER_RESERVATION_OWNER')
  if parent:
   slots=json.loads((Path.home()/'kevin/dline/gpu_slots.json').read_text());assert any(s['owner']==int(parent) and s['gpu']==a.gpu for s in slots)
  else:
   gpu=subprocess.check_output([sys.executable,str(scripts/'gpu_slots.py'),'reserve','--owner',str(owner),'--count','1','--mb','8000','--gpu',str(a.gpu)],text=True).strip();assert gpu==str(a.gpu);reserved=True
  os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  import bpy,cv2,numpy as np
  from mathutils import Matrix,Vector
  cv2.setNumThreads(1)
  meta=json.loads((folder/'audit.json').read_text());replay=np.load(folder/'replay.npz')
  for path,sha in meta['input_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha,path
  assemblies=base/'demo_reconstruction_v12_joint_camera_20261214/assemblies';rooms=base/'demo_reconstruction_v12_cloth_ridge_fit_20261214'
  builder=scripts/'render_demo_parametric_room.py';previous=sys.argv
  try:
   sys.argv=[str(builder),str(assemblies),str(rooms),str(out/'static_build'),'--export-only','--clips',str(int(a.clip[4:]))];runpy.run_path(str(builder),run_name='__main__')
  finally:sys.argv=previous
  scene=bpy.context.scene;scene.render.engine='CYCLES';prefs=bpy.context.preferences.addons['cycles'].preferences;prefs.compute_device_type='CUDA';prefs.get_devices()
  for dev in prefs.devices:dev.use=dev.type=='CUDA'
  assert sum(d.use for d in prefs.devices)==1
  scene.cycles.device='GPU';scene.cycles.samples=16;scene.cycles.use_denoising=True;scene.render.use_persistent_data=True
  scene.render.threads_mode='FIXED';scene.render.threads=4;scene.render.resolution_x=610;scene.render.resolution_y=480;scene.render.resolution_percentage=100
  scene.render.image_settings.file_format='PNG'
  scene.world=bpy.data.worlds.new('comparison_ambient');scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.65,.65,.65,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.7
  objects=[]
  for g in meta['geometry']:
   k=g['id'];mesh=bpy.data.meshes.new(f'g1_{k}');mesh.from_pydata(replay[f'v{k}'].tolist(),[],replay[f'f{k}'].tolist());mesh.update()
   obj=bpy.data.objects.new(f'g1_{k}',mesh);scene.collection.objects.link(obj);objects.append(obj)
   mat=bpy.data.materials.new(f'g1_material_{k}');mat.use_nodes=True;bsdf=mat.node_tree.nodes.get('Principled BSDF');bsdf.inputs['Base Color'].default_value=g['rgba'];bsdf.inputs['Roughness'].default_value=.5;obj.data.materials.append(mat)
  cam=bpy.data.cameras.new('comparison_camera');camera=bpy.data.objects.new(cam.name,cam);scene.collection.objects.link(camera);scene.camera=camera;cam.sensor_fit='HORIZONTAL';cam.sensor_width=36
  spec=meta['camera'];R=np.asarray(spec['camera_to_world_rotation']);C=np.asarray(spec['position']);K=np.asarray(spec['intrinsics'])
  source_pose=np.eye(4);source_pose[:3,:3]=R@np.diag([1,-1,-1]);source_pose[:3,3]=C
  target=np.mean(replay['positions'][:,0],axis=0);alt=C+.7*R[:,0]+[0,0,.3]
  alt_pose=np.eye(4);alt_pose[:3,:3]=np.array((Vector(target)-Vector(alt)).to_track_quat('-Z','Y').to_matrix());alt_pose[:3,3]=alt
  capture=cv2.VideoCapture(str(Path.home()/f'kevin/incoming/demo_vid/{a.clip}.mov'));n=meta['frames'];indices=[0,n//2,n-1] if a.evidence_only else range(n)
  writer=None if a.evidence_only else subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1830x480','-r','30','-i','-','-an','-c:v','libx264','-threads','1','-crf','20','-pix_fmt','yuv420p',str(out/'scene_comparison.mp4')],stdin=subprocess.PIPE)
  sheets=[]
  try:
   for f in indices:
    if a.evidence_only:capture.set(cv2.CAP_PROP_POS_FRAMES,f)
    ok,image=capture.read();assert ok;panels=[cv2.cvtColor(cv2.resize(image,(610,480)),cv2.COLOR_BGR2RGB)]
    for j,obj in enumerate(objects):
     pose=np.eye(4);pose[:3,:3]=replay['rotations'][f,j];pose[:3,3]=replay['positions'][f,j];obj.matrix_world=Matrix(pose)
    for label,pose in [('source',source_pose),('alternate',alt_pose)]:
     camera.matrix_world=Matrix(pose);cam.lens=K[0,0]*36/1220 if label=='source' else 24
     cam.shift_x=(610-K[0,2])/1220 if label=='source' else 0;cam.shift_y=(K[1,2]-480)/1220 if label=='source' else 0;scene.render.pixel_aspect_y=K[0,0]/K[1,1] if label=='source' else 1
     path=out/f'{label}_working.png';scene.render.filepath=str(path);bpy.ops.render.render(write_still=True)
     im=cv2.imread(str(path));assert im is not None and im.shape[:2]==(480,610);panels.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    for im,label in zip(panels,['Original',f'{a.method}: detailed room',f'{a.method}: alternate camera']):
     cv2.rectangle(im,(0,0),(610,30),(0,0,0),-1);cv2.putText(im,f'{label} | frame {f}',(8,21),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    combined=np.hstack(panels)
    if writer is not None:writer.stdin.write(combined.tobytes())
    if f in [0,n//2,n-1]:sheets.append(combined)
    if f%30==0:receipt.update(last_frame=f);save();print('ROOM_FRAME',a.method,a.clip,f,n,flush=True)
  finally:
   capture.release()
   if writer is not None:writer.stdin.close();assert writer.wait()==0
  cv2.imwrite(str(out/'three_frame_comparison.jpg'),cv2.cvtColor(np.vstack(sheets),cv2.COLOR_RGB2BGR))
  receipt.update(complete=True,frames=len(indices),source_frames=n,fps=30,dimensions=[1830,480],source_camera=source_pose.tolist(),alternate_camera=alt_pose.tolist(),samples=16,physical_gpu=a.gpu,source_motion_modified=False,task_object='static reference pose',accepted=False)
 except Exception as e:receipt['error']=repr(e);raise
 finally:
  receipt['finished']=time.time();save()
  if reserved:subprocess.run([sys.executable,str(scripts/'gpu_slots.py'),'release','--owner',str(owner),'--gpu',str(a.gpu)],check=True)

if __name__=='__main__':main()
