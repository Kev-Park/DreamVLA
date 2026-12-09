"""Headless CPU previews of intermediate SAM3D meshes, never final scene assets."""
import argparse,json,math
from pathlib import Path
import bpy
from mathutils import Vector

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--bottle-obj',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
reports=[]
for name in ['bottle','rear_storage_crate','mobile_stand']:
    if a.bottle_obj and name!='bottle':continue
    bpy.ops.wm.read_factory_settings(use_empty=True)
    source=a.bottle_obj if a.bottle_obj else a.source/name/'proposal.glb'
    if a.bottle_obj:bpy.ops.wm.obj_import(filepath=str(source),forward_axis='NEGATIVE_Y',up_axis='Z')
    else:bpy.ops.import_scene.gltf(filepath=str(source))
    objects=[o for o in bpy.context.scene.objects if o.type=='MESH']
    # SAM3D exports COLOR_0 without a glTF material. Blender's importer retains
    # the colors but otherwise renders white; wire them into a display material.
    for obj in objects:
        if not obj.data.materials and obj.data.color_attributes:
            material=bpy.data.materials.new(obj.name+'_proposal_colors');material.use_nodes=True
            color=material.node_tree.nodes.new('ShaderNodeVertexColor');color.layer_name=obj.data.color_attributes[0].name
            shader=material.node_tree.nodes.get('Principled BSDF');material.node_tree.links.new(color.outputs['Color'],shader.inputs['Base Color']);shader.inputs['Roughness'].default_value=.65
            obj.data.materials.append(material)
    points=[o.matrix_world@Vector(corner) for o in objects for corner in o.bound_box]
    if not points:raise ValueError('No mesh in proposal')
    lo=Vector([min(p[i] for p in points) for i in range(3)]);hi=Vector([max(p[i] for p in points) for i in range(3)]);center=(lo+hi)/2;extent=max(hi-lo)
    scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=16;scene.render.threads_mode='FIXED';scene.render.threads=1
    scene.render.resolution_x=640;scene.render.resolution_y=640;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG'
    scene.world=bpy.data.worlds.new('neutral_world');scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.3,.3,.3,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.5
    for index,direction in enumerate([(2,-3,4),(-3,-1,2)]):
        light=bpy.data.lights.new(f'area_{index}','AREA');light.energy=200*extent*extent;light.shape='DISK';light.size=extent*3
        obj=bpy.data.objects.new(light.name,light);scene.collection.objects.link(obj);obj.location=center+Vector(direction)*extent;obj.rotation_euler=(center-obj.location).to_track_quat('-Z','Y').to_euler()
    camera=bpy.data.cameras.new('camera');obj=bpy.data.objects.new('camera',camera);scene.collection.objects.link(obj);scene.camera=obj;camera.lens=50
    folder=a.destination/name;folder.mkdir()
    for view,direction in [('front',(0,-1,.15)),('side',(1,0,.15)),('oblique',(1,-1,.5))]:
        obj.location=center+Vector(direction).normalized()*extent*2.5;obj.rotation_euler=(center-obj.location).to_track_quat('-Z','Y').to_euler();scene.render.filepath=str(folder/(view+'.png'));bpy.ops.render.render(write_still=True)
    report=dict(name=name,source=str(source),mesh_objects=len(objects),vertices=sum(len(o.data.vertices) for o in objects),faces=sum(len(o.data.polygons) for o in objects),bounds=[list(lo),list(hi)],intermediate_proposal_only=True)
    reports.append(report);print('PROPOSAL_PREVIEW',json.dumps(report),flush=True)
(a.destination/'preview_receipt.json').write_text(json.dumps(dict(proposals=reports),indent=2))
