"""Serve articulated reconstruction playback in Viser (CPU only, loopback)."""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import viser
from PIL import Image


def pbr_material(environment, spec):
    return trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.open(environment/spec['basecolor']),
        normalTexture=Image.open(environment/spec['normal']),
        metallicRoughnessTexture=Image.open(environment/spec['arm']),
        occlusionTexture=Image.open(environment/spec['arm']),
        metallicFactor=spec['metallic'],roughnessFactor=1.,doubleSided=True)


def metric_uv_mesh(vertices, faces, meters):
    # Split at triangle boundaries so each box face has independent local UVs.
    triangles=np.asarray(vertices)[faces];normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    drop=np.argmax(abs(normal),axis=1);uv=np.empty((len(faces),3,2))
    for axis in range(3):
        selected=drop==axis;uv[selected]=triangles[selected][:,:,[i for i in range(3) if i!=axis]]/meters
    return trimesh.Trimesh(triangles.reshape(-1,3),np.arange(len(faces)*3).reshape(-1,3),process=False),uv.reshape(-1,2)


def geometry(model, i):
    kind = model.geom_type[i]
    size = model.geom_size[i]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[i]
        v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        return (model.mesh_vert[v:v + model.mesh_vertnum[mesh]].copy(),
                model.mesh_face[f:f + model.mesh_facenum[mesh]].copy())
    if kind == mujoco.mjtGeom.mjGEOM_PLANE:
        mesh = trimesh.creation.box(extents=[10, 10, .002])
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * size)
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1])
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.apply_scale(size)
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1])
    else:
        raise ValueError(f'Unsupported MuJoCo geometry: {kind}')
    return mesh.vertices, mesh.faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'kevin/eval_videos/demo_reconstruction')
    parser.add_argument('--port', type=int, default=8087)
    parser.add_argument('--check', action='store_true', help='Validate every clip without starting a server')
    args = parser.parse_args()
    folders = sorted(p for p in args.root.glob('clip*') if (p / 'scene.xml').exists())
    if not folders:
        raise RuntimeError(f'No reconstructed clips in {args.root}')

    def load(folder):
        model = mujoco.MjModel.from_xml_path(str(folder / 'scene.xml'))
        data = mujoco.MjData(model)
        with np.load(folder / 'g1_motion.npz') as archive:
            qpos, fps = archive['qpos'].copy(), float(archive['fps'])
        with np.load(folder / 'object_motion.npz') as archive:
            pos, quat = archive['position'].copy(), archive['quaternion_wxyz'].copy()
        assert qpos.shape[1] == model.nq and len(qpos) == len(pos) == len(quat)
        # Send correct world transforms with each mesh's creation message.
        # Otherwise slow clients first render every local mesh at the origin
        # until the later animation-update messages arrive.
        data.qpos[:] = qpos[0]
        data.mocap_pos[0], data.mocap_quat[0] = pos[0], quat[0]
        mujoco.mj_forward(model, data)
        # Render visual meshes once, excluding their duplicate collision geoms.
        visual_bodies = set(model.geom_bodyid[model.geom_group == 1])
        geometries = {}
        for i in range(model.ngeom):
            if model.geom_group[i] == 0 and model.geom_bodyid[i] in visual_bodies:
                continue
            geometries[i] = geometry(model, i)
        return model, data, qpos, fps, pos, quat, geometries

    if args.check:
        for folder in folders:
            model, data, qpos, fps, pos, quat, geometries = load(folder)
            for frame in (0, len(qpos) - 1):
                data.qpos[:] = qpos[frame]
                data.mocap_pos[0], data.mocap_quat[0] = pos[frame], quat[frame]
                mujoco.mj_forward(model, data)
                assert np.isfinite(data.geom_xpos).all()
            print(folder.name, len(qpos), 'frames;', len(geometries), 'geometries', flush=True)
        return

    server = viser.ViserServer(host='127.0.0.1', port=args.port, label='EMBER articulated reconstruction')
    publication=args.root/'publication.json'
    if publication.exists():server.gui.add_markdown(json.loads(publication.read_text())['notice'])
    server.scene.set_up_direction('+z')
    server.gui.add_markdown('**v12 scene candidate:** connected mobile stand, constrained table-outline fit, and surface-local material textures. Source photographs are not projected onto surfaces. Agent-annotated masks are approximate; remaining calibration error is explicit. SAM 3D input/proposal status is recorded separately in the v12 artifacts. Motion is inherited from v10; scene edits require contact/collision review. Use the source and alternate camera views to assess appearance.')
    server.gui.add_markdown('**Kinematic reconstruction candidate**\n\nDimensions and hidden geometry are estimated. v6/v7/v8 use a shared room with observed/partly observed/inferred assembly labels in scene_inventory.json and shared_scene.json. v7 adds matched CC0 PBR materials in surface coordinates; these are appearance approximations, not measured room reflectance. Hidden layout is a plausible completion, not recovered ground truth. v6?v8 preserve the v5 motion. v9 was rejected for distorted motions and is excluded from this viewer. v10 restores v8 human motion and accepts only bounded, temporally smooth robot/object corrections; unresolved v8 contacts remain. v11 fits observed surface appearance to source frames while preserving v10 geometry and motion. Its source-image scores use MuJoCo rendering; Viser PBR and novel-view fidelity still require review. v8 adds inferred storage supports and ceiling mounts; compiled_support_checks.json records storage contact gaps. Consult the selected revision collision_review reports: support connectivity alone does not imply collision-free motion. Skin clearance, grasp fidelity, dynamic validity and sim-to-real transfer are not established.')
    roots={p.name:p for p in args.root.parent.glob('demo_reconstruction*') if p.is_dir() and p.name != 'demo_reconstruction_v9' and (p/'clip01/scene.xml').exists()}
    roots.setdefault(args.root.name,args.root)
    revision=server.gui.add_dropdown('Revision',options=sorted(roots),initial_value=args.root.name)
    def selected_root(): return roots[revision.value]
    selector = server.gui.add_dropdown('Clip', options=[p.name for p in folders])
    play = server.gui.add_checkbox('Play', initial_value=False)
    speed = server.gui.add_slider('Speed', min=.25, max=2., step=.25, initial_value=1.)
    frame_ui = server.gui.add_slider('Frame', min=0, max=1, step=1, initial_value=0)
    source_camera = server.gui.add_button('Source camera')
    review_camera = server.gui.add_dropdown('Room review camera',options=['source','left','right','raised','reverse','room_overview'],initial_value='source')
    room_shell = server.gui.add_checkbox('Show enclosing walls and ceiling',initial_value=True)
    human_visible = server.gui.add_checkbox('Human skeleton', initial_value=True)
    full_textures = server.gui.add_checkbox('Full motion-scene textures (large download)', initial_value=False)
    scene_only = server.gui.add_checkbox('Latest static scene (motion alignment unverified)', initial_value=False)
    viewer_status = server.gui.add_markdown('Loading robot playback…')
    def camera_parameters():
        folder=selected_root()/selector.value
        glb=folder/'latest_scene.glb'
        if scene_only.value and glb.exists():
            provenance=glb.resolve().parent/'provenance.json'
            if provenance.exists():
                assembly=Path(json.loads(provenance.read_text())['assembly'])
                camera=json.loads(assembly.read_text())['camera']
                return np.array(camera['camera_to_world_rotation']),np.array(camera['position']),np.array(camera['intrinsics'])
        meta=json.loads((folder/'retarget_receipt.json').read_text())
        return np.array(meta['camera_to_robotworld_rotation']),np.array(meta['camera_position']),np.array(meta['camera_intrinsics'])
    @review_camera.on_update
    def review_view(_):
        receipt=selected_root()/selector.value/'room_views_receipt.json'
        if not receipt.exists():return
        item=next(x for x in json.loads(receipt.read_text())['cameras'] if x['name']==review_camera.value)
        for client in server.get_clients().values():
            client.camera.position=np.array(item['position']);client.camera.look_at=np.array(item['target']);client.camera.up_direction=np.array([0,0,1.])
    @source_camera.on_click
    def source_view(_):
        R,C,K=camera_parameters()
        for client in server.get_clients().values():
            client.camera.position=C
            client.camera.look_at=C+R[:,2]*3
            client.camera.up_direction=-R[:,1]
            client.camera.fov=2*np.arctan(960/(2*K[1][1]))

    @scene_only.on_update
    def scene_view_changed(_):
        source_view(None)

    @server.on_client_connect
    def camera(client):
        R,C,K=camera_parameters()
        client.camera.position=C
        client.camera.look_at=C+R[:,2]*3
        client.camera.up_direction=-R[:,1]
        client.camera.fov=2*np.arctan(960/(2*K[1][1]))

    current, handles, static_handles = None, {}, []
    room_material_handles=[]
    current_root=None
    last_frame=None
    skeleton=None
    latest_scene=None
    human_mesh=None
    human_vertices=None
    visibility_state=None
    current_textures=None
    while True:
        started = time.monotonic()
        if selector.value != current or current_root != selected_root() or current_textures!=full_textures.value:
            for handle in handles.values():
                handle.remove()
            for handle in static_handles: handle.remove()
            static_handles=[]
            room_material_handles=[]
            if skeleton is not None: skeleton.remove()
            if latest_scene is not None:latest_scene.remove();latest_scene=None
            if human_mesh is not None:human_mesh.remove();human_mesh=None
            human_vertices=None
            current = selector.value
            visibility_state=None
            viewer_status.content=f'Loading {current} robot playback…'
            last_frame=None
            current_root=selected_root()
            current_textures=full_textures.value
            model, data, qpos, fps, pos, quat, geometries = load(current_root / current)
            frame_ui.value = 0
            frame_ui.max = len(qpos) - 1
            handles = {}
            environment=current_root/current/'environment'
            textured=set()
            material_geometries={}
            if full_textures.value and (environment/'parameters.json').exists():
                parameters=json.loads((environment/'parameters.json').read_text())
                material_geometries=parameters.get('material_geometries',{})
                for surface in parameters['surfaces']:
                    name='env_'+surface['name']; textured.add(name)
                    lines=(environment/f'{name}.obj').read_text().splitlines()
                    vertices=np.array([[float(x) for x in line.split()[1:]] for line in lines if line.startswith('v ')])
                    uv=np.array([[float(x) for x in line.split()[1:]] for line in lines if line.startswith('vt ')])
                    faces=np.array([[int(x.split('/')[0])-1 for x in line.split()[1:]] for line in lines if line.startswith('f ')])
                    mesh=trimesh.Trimesh(vertices,faces,process=False)
                    material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(environment/f"{surface['texture']}.png"),metallicFactor=0,roughnessFactor=1,doubleSided=True)
                    if 'pbr' in surface:material=pbr_material(environment,surface['pbr'])
                    mesh.visual=trimesh.visual.texture.TextureVisuals(uv=uv,material=material)
                    static_handles.append(server.scene.add_mesh_trimesh(f'/environment/{name}',mesh))
            material_groups={}
            for i, (vertices, faces) in geometries.items():
                name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i)
                placement=dict(position=data.geom_xpos[i].copy(),
                    wxyz=Rotation.from_matrix(data.geom_xmat[i].reshape(3,3)).as_quat()[[3,0,1,2]])
                if name in textured: continue
                if name in material_geometries:
                    spec=material_geometries[name];mesh,uv=metric_uv_mesh(vertices,faces,spec['meters_per_tile'])
                    if model.geom_bodyid[i]==0:
                        # One GLB per material, not a multi-MB copy for every bolt.
                        q=model.geom_quat[i];mesh.vertices=mesh.vertices@Rotation.from_quat(q[[1,2,3,0]]).as_matrix().T+model.geom_pos[i]
                        key=(spec['basecolor'],name.startswith('v6_room_'))
                        material_groups.setdefault(key,[]).append((mesh,uv,spec))
                        continue
                    mesh.visual=trimesh.visual.texture.TextureVisuals(uv=uv,material=pbr_material(environment,spec))
                    handles[i]=server.scene.add_mesh_trimesh(f'/reconstruction/geom_{i}',mesh,**placement)
                    continue
                color = tuple(int(v * 255) for v in np.clip(model.geom_rgba[i, :3], 0, 1))
                handles[i] = server.scene.add_mesh_simple(f'/reconstruction/geom_{i}', vertices, faces,
                    color=color, opacity=float(model.geom_rgba[i, 3]),**placement)
            for (name,is_shell),entries in material_groups.items():
                vertices=[];faces=[];uvs=[];offset=0
                for mesh,uv,spec in entries:
                    vertices.append(mesh.vertices);faces.append(mesh.faces+offset);uvs.append(uv);offset+=len(mesh.vertices)
                mesh=trimesh.Trimesh(np.concatenate(vertices),np.concatenate(faces),process=False)
                mesh.visual=trimesh.visual.texture.TextureVisuals(uv=np.concatenate(uvs),material=pbr_material(environment,entries[0][2]))
                handle=server.scene.add_mesh_trimesh(f'/environment/material_{name}_{is_shell}',mesh)
                static_handles.append(handle)
                if is_shell:room_material_handles.append(handle)
            with np.load(current_root/current/'g1_motion.npz') as archive:
                human=archive['target_joints_zup'].copy()
            parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]
            pairs=np.array([[i,p] for i,p in enumerate(parents) if p>=0])
            skeleton=server.scene.add_line_segments('/human',points=human[0,pairs],colors=(70,255,100),line_width=3)
            cache=current_root/current
            if (cache/'human_vertices.npy').exists():
                human_vertices=np.load(cache/'human_vertices.npy',mmap_mode='r')
                human_mesh=server.scene.add_mesh_simple('/human_surface',human_vertices[0],np.load(cache/'human_faces.npy'),color=(180,190,205))
            print('Loaded', current, len(qpos), 'frames', flush=True)
            source_view(None)
        frame = min(int(frame_ui.value), len(qpos) - 1)
        state=(scene_only.value,human_visible.value,room_shell.value)
        if state!=visibility_state:
            glb=current_root/current/'latest_scene.glb'
            if scene_only.value and latest_scene is None and glb.exists():
                viewer_status.content='Sending static scene to browser; this asset is approximately 32 MB…'
                latest_scene=server.scene.add_glb('/latest_scene',glb.read_bytes())
            static_mode=scene_only.value and latest_scene is not None
            if latest_scene is not None:latest_scene.visible=static_mode
            for handle in static_handles:handle.visible=not static_mode
            for handle in handles.values():handle.visible=not static_mode
            skeleton.visible=human_visible.value and not static_mode
            if human_mesh is not None:human_mesh.visible=human_visible.value and not static_mode
            for handle in room_material_handles:handle.visible=room_shell.value and not static_mode
            for i,handle in handles.items():
                name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or ''
                if name.startswith('v6_room_'):handle.visible=room_shell.value and not static_mode
            viewer_status.content=f'**{current}:** '+('Static scene sent. Browser may still be loading the asset.' if static_mode else 'Robot playback ready. Press Play to animate.')
            visibility_state=state
        if frame==last_frame and not play.value:
            time.sleep(.03)
            continue
        data.qpos[:] = qpos[frame]
        data.mocap_pos[0], data.mocap_quat[0] = pos[frame], quat[frame]
        mujoco.mj_forward(model, data)
        with server.atomic():
            skeleton.points=human[frame,pairs]
            skeleton.visible=human_visible.value and not scene_only.value
            if human_mesh is not None:human_mesh.vertices=human_vertices[frame]
            for i, handle in handles.items():
                handle.position = data.geom_xpos[i]
                handle.wxyz = Rotation.from_matrix(data.geom_xmat[i].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
        if play.value:
            frame_ui.value = (frame + 1) % len(qpos)
        last_frame=frame
        time.sleep(max(.001, 1 / (fps * speed.value) - (time.monotonic() - started)))


if __name__ == '__main__':
    main()
