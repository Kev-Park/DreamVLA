"""Render the parametric room without any frozen task-object duplicate."""
import json,sys,runpy
from pathlib import Path
import bpy, numpy as np
from mathutils import Matrix,Vector

base=Path.home()/'kevin/eval_videos'
builder=Path(__file__).with_name('render_demo_parametric_room.py')
assembly=base/'demo_reconstruction_v12_joint_camera_20261214/assemblies'
room=base/'demo_reconstruction_v12_cloth_ridge_fit_20261214'
name,idx=sys.argv[1:3]
clip=f'clip{int(idx):02d}'
out=base/name/'cache'/clip
out.mkdir(parents=True,exist_ok=True)
cfg=json.loads((assembly/clip/'parametric_assemblies.json').read_text())
spec=cfg['camera']
sys.argv=[str(builder),str(assembly),str(room),str(out/'builder'),'--export-only','--clips',idx]
runpy.run_path(str(builder),run_name='__main__')
scene=bpy.context.scene
removed=[]
for obj in list(scene.objects):
    if obj.name.startswith(('task_bottle','crate_base','crate_horizontal_','crate_vertical_')):
        removed.append(obj.name)
        bpy.data.objects.remove(obj,do_unlink=True)
assert removed
scene.render.engine='CYCLES'
scene.cycles.device='CPU'
scene.cycles.samples=12
scene.cycles.use_denoising=True
scene.render.threads_mode='FIXED'
scene.render.threads=3
scene.render.resolution_x=732
scene.render.resolution_y=576
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.world=bpy.data.worlds.new('review_ambient')
scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.65,.65,.65,1)
scene.world.node_tree.nodes['Background'].inputs[1].default_value=.7
cam=bpy.data.cameras.new('review_camera')
obj=bpy.data.objects.new(cam.name,cam)
scene.collection.objects.link(obj)
scene.camera=obj
cam.sensor_fit='HORIZONTAL'
cam.sensor_width=36
R=np.asarray(spec['camera_to_world_rotation'])
C=np.asarray(spec['position'])
K=np.asarray(spec['intrinsics'])
assert np.allclose(K[:2,2],[610,480]) and np.isclose(K[0,0],K[1,1])
bpy.context.view_layer.update()
# Use evaluated room triangles for depth testing including occluding table rails.
vecs=[];faces=[];count=0
deps=bpy.context.evaluated_depsgraph_get()
for item in list(scene.objects):
    if item.hide_render or item.type!='MESH':continue
    g=item.evaluated_get(deps)
    geo=g.to_mesh()
    geo.calc_loop_triangles()
    if len(geo.loop_triangles):
        v=np.empty(len(geo.vertices)*3,np.float32)
        ix=np.empty(3*len(geo.loop_triangles),np.int32)
        geo.vertices.foreach_get('co',v)
        geo.loop_triangles.foreach_get('vertices',ix)
        M=np.array(g.matrix_world)
        v=v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
        vecs.append(v.astype('f'));faces.append(ix.reshape(-1,3)+count)
        count+=len(v)
    g.to_mesh_clear()
np.savez(out/'room_geometry.npz',v=np.vstack(vecs),f=np.vstack(faces))
assets=np.vstack(list(dict(np.load(base/'object_depth_20261222/evidence'/clip/'parts.npz')).values()))
mid=(assets.min(0)+assets.max(0))/2
positions=np.load(base/'object_depth_20261222/fit2'/clip/'object_world.npz')['position']+mid
target=(positions.min(0)+positions.max(0))/2
alt=target-1.95*R[:,0]-.93*R[:,2]+[0,0,.68]
r2=np.array((Vector(target)-Vector(alt)).to_track_quat('-Z','Y').to_matrix())@np.diag([1,-1,-1])
poses=[]
for label,rot,loc,focal in [('source',R,C,K[0,0]*.6),('oblique',r2,alt,805.)]:
    mat=np.eye(4);mat[:3,:3]=rot@np.diag([1,-1,-1]);mat[:3,3]=loc
    obj.matrix_world=Matrix(mat)
    cam.lens=focal*36/732
    scene.render.filepath=str(out/(label+'.png'))
    bpy.ops.render.render(write_still=True)
    poses.append(dict(label=label,C=loc.tolist(),R=rot.tolist(),focal=focal))
(out/'cameras.json').write_text(json.dumps(dict(poses=poses,removed=removed,assembly=str(assembly/clip/'parametric_assemblies.json'),
    room=str(room/clip/'room_planes.json'),texture=str(json.loads((assembly/'clip01/parametric_assemblies.json').read_text())['reference_frame_task_object']['material']['basecolor_texture'])),indent=2))
print('ROOM_READY',clip,flush=True)
