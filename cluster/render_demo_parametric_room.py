"""Render evidence-derived editable assemblies; generated meshes are caches only.

This static candidate deliberately does not move existing human/object tracks.
JSON inputs remain the authoritative geometry, material and camera parameters.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

p = argparse.ArgumentParser()
p.add_argument('assemblies', type=Path)
p.add_argument('rooms', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--clips', type=int, nargs='+', choices=range(1, 7), default=list(range(1, 7)),
               help='Render selected clips into a new output directory; existing outputs are never overwritten')
p.add_argument('--export-only', action='store_true', help='Publish a GLB display cache without rendering or changing geometry')
a = p.parse_args()
a.destination.mkdir(parents=True, exist_ok=False)
renderer_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def material(name, rgb, roughness=.7, grain=0., sampled_srgb=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    shader = nodes.get('Principled BSDF')
    # Image medians are encoded sRGB; shader values are linear reflectance.
    # This corrects encoding only, not unknown illumination in source images.
    if sampled_srgb:
        rgb = [v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in rgb]
    shader.inputs['Base Color'].default_value = (*rgb, 1)
    shader.inputs['Roughness'].default_value = roughness
    if grain:
        noise = nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 150
        bump = nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = .2
        bump.inputs['Distance'].default_value = grain
        links.new(noise.outputs['Fac'], bump.inputs['Height'])
        links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    return m


def box(name, center, dimensions, mat, yaw=0.):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    obj.rotation_euler.z = yaw
    obj.data.materials.append(mat)
    return obj


def beam(name, start, end, cross, mat):
    start, end = Vector(start), Vector(end)
    obj = box(name, (start + end)/2, (*cross, (end-start).length), mat)
    obj.rotation_euler = (end-start).to_track_quat('Z', 'Y').to_euler()
    return obj


def task_asset(spec):
    base=np.array(spec['base_position'])
    if spec['type']=='bottle':
        vertices=[];uv=[];faces=[];segments=64
        for row in spec['profile']:
            for j in range(segments+1):
                angle=2*math.pi*j/segments
                vertices.append((base+spec['height']*np.array([row['radius_fraction']*math.cos(angle),row['radius_fraction']*math.sin(angle),row['height_fraction']])).tolist())
                uv.append((j/segments,row['height_fraction']))
        for i in range(len(spec['profile'])-1):
            for j in range(segments):
                first=i*(segments+1)+j;faces.append((first,first+1,first+segments+2,first+segments+1))
        faces.extend([tuple(reversed(range(segments))),tuple((len(spec['profile'])-1)*(segments+1)+j for j in range(segments))])
        mesh=bpy.data.meshes.new('task_bottle_lathe');mesh.from_pydata(vertices,[],faces);mesh.update()
        obj=bpy.data.objects.new('task_bottle',mesh);bpy.context.scene.collection.objects.link(obj)
        texture=spec['material']['basecolor_texture']
        if hashlib.sha256(Path(texture).read_bytes()).hexdigest()!=spec['material']['texture_sha256']:raise ValueError('Bottle texture changed')
        mat=material('bottle_finish',(1,1,1),spec['material']['roughness']);nodes=mat.node_tree.nodes;tex=nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(texture)
        mat.node_tree.links.new(tex.outputs['Color'],nodes.get('Principled BSDF').inputs['Base Color']);mesh.materials.append(mat)
        layer=mesh.uv_layers.new(name='intrinsic_surface_uv')
        for polygon in mesh.polygons:
            polygon.use_smooth=polygon.index<len(faces)-2
            for index in polygon.loop_indices:layer.data[index].uv=uv[mesh.loops[index].vertex_index]
    else:
        sx,sy,height=spec['dimensions'];rib=spec['rib_width'];rail=spec['rail_width'];finish=material('crate_finish',spec['material']['basecolor_srgb'],.7,sampled_srgb=True)
        box('crate_base',base+[0,0,rail/2],[sx,sy,rail],finish)
        for axis in (0,1):
            span=[sx,sy][axis];other=1-axis
            for sign in (-1,1):
                for row in range(spec['rows']+1):
                    z=rail+(height-rail)*row/spec['rows'];center=base.copy();center[other]+=sign*[sx,sy][other]/2;center[2]+=z
                    dims=[rib,rib,rail if row in (0,spec['rows']) else rib];dims[axis]=span
                    box(f'crate_horizontal_{axis}_{sign}_{row}',center,dims,finish)
                for column in range(spec['columns']+1):
                    center=base.copy();center[axis]+=span*(column/spec['columns']-.5);center[other]+=sign*[sx,sy][other]/2;center[2]+=height/2
                    box(f'crate_vertical_{axis}_{sign}_{column}',center,[rib,rib,height],finish)


def table_accessories(spec):
    for part in spec.get('parts',[]):
        finish=material(part['name']+'_finish',part['color_srgb'],part['roughness'],sampled_srgb=True)
        if part['kind']=='box':
            box(part['name'],part['center'],part['dimensions'],finish,part.get('yaw',0.));continue
        if part['kind']=='sphere':
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16,radius=part['radius'],location=part['center'])
        elif part['kind']=='elliptic_cylinder':
            bpy.ops.mesh.primitive_cylinder_add(vertices=64,radius=1,depth=part['height'],location=part['center'])
            bpy.context.object.scale.x,bpy.context.object.scale.y=part['radii'];bpy.context.object.rotation_euler.z=part['yaw']
        else:raise ValueError('Unknown accessory primitive')
        bpy.context.object.name=part['name'];bpy.context.object.data.materials.append(finish)


receipts = []
for clip in dict.fromkeys(a.clips):
    name = f'clip{clip:02d}'
    assembly_path = a.assemblies/name/'parametric_assemblies.json'
    room_path = a.rooms/name/'room_planes.json'
    assembly, room = [json.loads(x.read_text()) for x in (assembly_path, room_path)]
    if assembly['source_sha256'] != room['source_sha256']:
        raise ValueError('Source image mismatch')
    if assembly['camera'] != room['camera']:
        raise ValueError('Camera mismatch')
    target = a.destination/name
    target.mkdir()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    table_accessories(assembly.get('table_accessories',{}))
    scale = assembly['table']['width']/1.525
    steel = material('painted_steel', (.035, .04, .045), .45)
    rubber = material('rubber', (.025, .025, .025), .95, .0002*scale)
    tabletop_material=assembly['table'].get('material',{})
    if not isinstance(tabletop_material,dict):tabletop_material={}
    blue = material('blue_table', tabletop_material.get('basecolor_linear',(.035,.13,.27)), tabletop_material.get('roughness',.45), .0001*scale)
    white = material('table_border', (.85, .85, .8), .5)
    floor = room['floor']
    lo, hi = np.array(floor['xy_bounds'])
    box('floor', [*(lo+hi)/2, -.015*scale], [*(hi-lo), .03*scale],
        material('floor_finish', floor['material']['basecolor_rgb'], .9, .0007*scale))
    for part in room.get('enclosure',{}).get('parts',[]):
        m=part['material']
        finish=material(part['name']+'_finish',m['basecolor_srgb'],m['roughness'],.0002*scale,sampled_srgb=True)
        box(part['name'],part['center'],part['dimensions'],finish,part.get('yaw',0.))
        if part['name'].startswith('light_diffuser_'):
            shader=finish.node_tree.nodes.get('Principled BSDF')
            shader.inputs['Emission Color'].default_value=(1.,.97,.9,1.)
            shader.inputs['Emission Strength'].default_value=2.
            fixture=bpy.data.lights.new(part['name']+'_emitter','AREA')
            fixture.shape='RECTANGLE'
            fixture.size,fixture.size_y=part['dimensions'][:2]
            fixture.energy=part.get('emitter_power_w',200*scale*scale)
            fixture.color=(1.,.97,.9)
            emitter=bpy.data.objects.new(fixture.name,fixture)
            bpy.context.scene.collection.objects.link(emitter)
            emitter.location=Vector(part['center'])-Vector((0,0,part['dimensions'][2]/2+.001*scale))
            emitter.rotation_euler.z=part.get('yaw',0.)
    for sensor in room.get('tracking_cameras',[]):
        name=sensor['name'];center=Vector(sensor['center']);axis=Vector(sensor['axis']).normalized()
        finish=material(name+'_housing',sensor.get('housing_color_srgb',(.10,.11,.13)),.5,sampled_srgb=True)
        housing=box(name,center,[sensor['width'],sensor['height'],sensor['depth']],finish)
        housing.rotation_euler=axis.to_track_quat('Z','Y').to_euler()
        beam(name+'_ceiling_mount',sensor['mount_start'],sensor['mount_end'],[sensor['mount_width']]*2,finish)
        front=center+axis*(sensor['depth']/2+.001*scale)
        bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=sensor['width']*.31,depth=.005*scale,location=front)
        lens=bpy.context.object;lens.name=name+'_lens';lens.rotation_euler=axis.to_track_quat('Z','Y').to_euler()
        lens.data.materials.append(material(name+'_lens_glass',(.035,.04,.065),.16,sampled_srgb=True))
        bpy.ops.mesh.primitive_torus_add(major_segments=48,minor_segments=12,major_radius=sensor['width']*.34,minor_radius=sensor['width']*.035,location=front+axis*.003*scale)
        ring=bpy.context.object;ring.name=name+'_lens_ring';ring.rotation_euler=axis.to_track_quat('Z','Y').to_euler()
        ring_finish=material(name+'_blue_ring',(.25,.31,.65),.35,sampled_srgb=True)
        if sensor.get('ring_emission_strength',0)>0:
            shader=ring_finish.node_tree.nodes.get('Principled BSDF')
            shader.inputs['Emission Color'].default_value=(*sensor['ring_emission_linear'],1.)
            shader.inputs['Emission Strength'].default_value=sensor['ring_emission_strength']
        ring.data.materials.append(ring_finish)
    mat = room['rubber_mat']
    if mat['parameters']:
        x = mat['parameters']
        box('rubber_mat', [*x['center_xy'], mat['thickness_m']/2],
            [*x['size_xy'], mat['thickness_m']],
            material('mat_finish', mat['material']['basecolor_rgb'], .97, .0004*scale, sampled_srgb=True),
            math.radians(x['yaw_degrees']))
    table = assembly['table']
    length, width, height = [table[k] for k in ('length', 'width', 'height')]
    structure=table.get('underframe',{})
    box('tabletop', [0, 0, height-.012*scale], [length, width, .024*scale], blue)
    # Border and support dimensions are explicit category priors, not measured.
    for sign in (-1, 1):
        if structure:
            ah,at=structure['apron_height'],structure['apron_thickness']
            box(f'table_apron_long_{sign}',[0,sign*(width/2-at/2),height-.024*scale-ah/2],[length,at,ah],steel)
            box(f'table_apron_short_{sign}',[sign*(length/2-at/2),0,height-.024*scale-ah/2],[at,width-2*at,ah],steel)
        box(f'border_long_{sign}', [0, sign*(width/2-.012*scale), height+.0002*scale],
            [length, .024*scale, .0004*scale], white)
        box(f'border_short_{sign}', [sign*(length/2-.012*scale), 0, height+.0002*scale],
            [.024*scale, width, .0004*scale], white)
        for side in (-1, 1):
            x, y = sign*length*.32, side*width*.36
            beam(f'table_leg_{sign}_{side}', [x,y,0], [x,y,height-.024*scale], [structure.get('leg_width',.035*scale)]*2, steel)
            if structure:
                brace_finish=material(f'table_brace_finish_{sign}_{side}',structure['brace_color_srgb'],.5,sampled_srgb=True)
                beam(f'table_folding_brace_{sign}_{side}',[x,y,height*.22],[x,side*width*.10,height-.024*scale],[structure['brace_width']]*2,brace_finish)
        beam(f'table_crossbar_{sign}', [sign*length*.32,-width*.36,height*.22],
            [sign*length*.32,width*.36,height*.22], [structure.get('crossbar_width',.025*scale)]*2, steel)
    for part in assembly['mobile_stand']['parts']:
        if part['shape'] == 'box_beam':
            beam(part['name'], part['start'], part['end'], part['cross_section'], steel)
        elif part['shape'] == 'cylinder':
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=part['radius'], depth=part['depth'], location=part['center'])
            bpy.context.object.name = part['name']
            bpy.context.object.rotation_euler = Vector(part['axis']).to_track_quat('Z','Y').to_euler()
            bpy.context.object.data.materials.append(material(part['material'], part.get('color_srgb',(.75,.28,.025)), .45, sampled_srgb='color_srgb' in part))
        else:
            r = part['radius']
            pos = np.array(part['floor_contact'])+[0,0,r]
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=r, depth=r*.7,
                location=pos, rotation=(math.pi/2,0,0))
            if 'axis' in part:
                bpy.context.object.rotation_euler=Vector(part['axis']).to_track_quat('Z','Y').to_euler()
            bpy.context.object.name = part['name']
            bpy.context.object.data.materials.append(material(part['name']+'_tire',part['color_srgb'],.85,sampled_srgb=True) if 'color_srgb' in part else rubber)
    for curtain in room['curtains']:
        corners = np.array(curtain['corners'])
        start, end = corners[:2]
        edge = end-start
        length_c = np.linalg.norm(edge)
        normal = np.cross(edge/length_c, [0,0,1])
        count = max(12, math.ceil(length_c/curtain['fold_pitch_m']*16))
        verts = []
        drape = curtain.get('drape')
        if drape:
            rows = 48
            for i in range(count+1):
                u = i/count
                for j in range(rows+1):
                    v = j/rows
                    fine = curtain['fold_amplitude_m']*math.sin(2*math.pi*length_c*u/curtain['fold_pitch_m'])*(.15+.85*v**3)
                    broad = drape['amplitude_m']*math.sin(math.pi*u)*math.sin(math.pi*v)*math.sin(2*math.pi*(drape['cycles']*u+drape['diagonal_shift']*(1-v)**2))
                    for ridge in drape.get('ridges', []):
                        center = ridge['bottom_u']*(1-v)+ridge['top_u']*v
                        distance = (u-center)/ridge['width_u']
                        broad += ridge['amplitude_m']*math.exp(-.5*distance*distance)*math.sin(math.pi*v)
                    point = start+edge*u+normal*(fine+broad)
                    verts.append([*point[:2],v*corners[2,2]])
            faces = [(i*(rows+1)+j,(i+1)*(rows+1)+j,(i+1)*(rows+1)+j+1,i*(rows+1)+j+1) for i in range(count) for j in range(rows)]
        else:
            for i in range(count+1):
                point = start+edge*i/count+normal*curtain['fold_amplitude_m']*math.sin(2*math.pi*length_c*i/count/curtain['fold_pitch_m'])
                verts.extend([[*point[:2],0], [*point[:2],corners[2,2]]])
            faces = [(2*i,2*i+2,2*i+3,2*i+1) for i in range(count)]
        mesh = bpy.data.meshes.new(curtain['name'])
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(curtain['name'], mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.data.materials.append(material(curtain['name']+'_cloth', curtain['material']['basecolor_rgb'], .95, .0006*scale, sampled_srgb=True))
        for poly in mesh.polygons:
            poly.use_smooth = True
        top = corners[2,2]
        beam(curtain['name']+'_rail', [*start[:2],top], [*end[:2],top], [.025*scale]*2, steel)
        for index, point in enumerate((start,end)):
            beam(curtain['name']+f'_post{index}', [*point[:2],0], [*point[:2],top], [.025*scale]*2, steel)
    for link in assembly.get('background_robot',{}).get('render_cache',[]):
        if hashlib.sha256(Path(link['file']).read_bytes()).hexdigest()!=link['sha256']:
            raise ValueError('Background robot render cache changed')
        bpy.ops.wm.obj_import(filepath=link['file'], forward_axis='NEGATIVE_Y', up_axis='Z')
        for obj in bpy.context.selected_objects:
            if obj.type=='MESH':
                # These caches already contain world-space Z-up coordinates.
                # OBJ's forward-axis conversion otherwise adds a 180-degree
                # yaw, moving the robot across the room and out of frame.
                obj.matrix_world = Matrix.Identity(4)
                obj.data.materials.clear()
                finish=link.get('intrinsic_finish',{})
                obj.data.materials.append(material(obj.name+'_finish',
                    finish.get('basecolor_srgb',link['rgba'][:3]),
                    finish.get('roughness',.45), sampled_srgb='basecolor_srgb' in finish))
    if 'reference_frame_task_object' in assembly:
        task_asset(assembly['reference_frame_task_object'])
    if 'background_storage' in assembly:
        table_accessories(assembly['background_storage'])
    scene = bpy.context.scene
    if a.export_only:
        bpy.ops.export_scene.gltf(filepath=str(target/'scene.glb'), export_format='GLB', export_yup=False)
        (target/'provenance.json').write_text(json.dumps(dict(assembly=str(assembly_path), room=str(room_path), candidate_only=True, procedural_bump_not_baked=True), indent=2))
        print('EXPORTED', name, flush=True)
        continue
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 1
    scene.render.resolution_x, scene.render.resolution_y = 1220, 960
    scene.render.resolution_percentage = 50
    scene.world = bpy.data.worlds.new('room_ambient')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.65,.65,.65,1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = .7
    light = bpy.data.lights.new('inferred_ceiling_light', 'AREA')
    light.energy, light.size = (0 if room.get('enclosure') else 200*scale*scale), 4*scale
    light_obj = bpy.data.objects.new(light.name, light)
    scene.collection.objects.link(light_obj)
    light_obj.location = (0,0,room.get('enclosure',{}).get('height',3.6*scale)-.3*scale)
    camera = bpy.data.cameras.new('evidence_camera')
    camera_obj = bpy.data.objects.new(camera.name, camera)
    scene.collection.objects.link(camera_obj)
    scene.camera = camera_obj
    K = np.array(assembly['camera']['intrinsics'])
    camera.sensor_fit = 'HORIZONTAL'
    camera.sensor_width = 36
    camera.lens = K[0,0]*36/1220
    camera.shift_x = (610-K[0,2])/1220
    camera.shift_y = (K[1,2]-480)/1220
    scene.render.pixel_aspect_y = K[0,0]/K[1,1]
    camera_obj.location = assembly['camera']['position']
    camera_obj.rotation_euler = Matrix(np.array(assembly['camera']['camera_to_world_rotation'])@np.diag([1,-1,-1])).to_euler()
    scene.render.filepath = str(target/'source_view.png')
    bpy.ops.render.render(write_still=True)
    camera_obj.location = np.array(assembly['camera']['position'])+np.array([.7,-.2,.35])*scale
    # Preserve the source viewing direction so the shift actually tests the
    # reconstructed background, rather than silently re-aiming at the table.
    scene.render.filepath = str(target/'shifted_view.png')
    bpy.ops.render.render(write_still=True)
    camera.lens = 24
    enclosure={part['name']:part for part in room.get('enclosure',{}).get('parts',[])}
    if all(key in enclosure for key in ['side_right','front_wall','ceiling']):
        # A closed room occludes the old external overview camera. Keep the
        # inspection camera inside the walls/ceiling without hiding geometry.
        camera_obj.location = (enclosure['side_right']['center'][0]-.4*scale,
                               enclosure['front_wall']['center'][1]+.4*scale,
                               enclosure['ceiling']['center'][2]-.4*scale)
    else:
        camera_obj.location = (-.1*scale,-4.5*scale,2.3*scale)
    camera_obj.rotation_euler = (Vector((-1.5*scale,0,1.*scale))-camera_obj.location).to_track_quat('-Z','Y').to_euler()
    scene.render.filepath = str(target/'room_overview.png')
    bpy.ops.render.render(write_still=True)
    receipt = dict(clip=clip, candidate_only=True, source_sha256=assembly['source_sha256'],
        renderer_sha256=renderer_sha256,
        inputs={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (assembly_path,room_path)},
        geometry_source='Editable JSON parameters and procedural primitives; no learned fixed meshes',
        limitations=['Hidden geometry, equipment details and background robot pose remain estimates',
            'Table support, lighting and material values are priors', 'Motion tracks are not integrated',
            'Static geometry intersections are not yet audited'])
    (target/'render_receipt.json').write_text(json.dumps(receipt, indent=2))
    receipts.append(receipt)
    print('PARAMETRIC_ROOM_RENDERED', name, flush=True)
(a.destination/'render_summary.json').write_text(json.dumps(receipts, indent=2))
