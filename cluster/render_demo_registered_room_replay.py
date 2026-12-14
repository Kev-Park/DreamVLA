"""Three-panel diagnostic: source footage and registered robot in the detailed room.

Builds the room from editable parameters using the existing renderer. Robot and
object meshes are derived replay caches. This does not correct or accept motion.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('assemblies', 'rooms', 'replay', 'source_video', 'destination'):
        p.add_argument(name, type=Path)
    p.add_argument('--clip', type=int, choices=range(1, 7), required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--evidence-only', action='store_true',
                   help='Render source/alternate comparisons at start, middle and end, without encoding a video')
    a = p.parse_args()
    a.destination.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    owner = os.getpid(); selected = []
    receipt = dict(complete=False, started=time.time(), pid=owner, clip=a.clip,
                   motion_modified=False, accepted_integration=False)
    def save():
        (a.destination / 'render_receipt.json').write_text(json.dumps(receipt, indent=2))
    save()
    try:
        result = subprocess.run([sys.executable, str(scripts / 'gpu_slots.py'), 'reserve',
                                 '--owner', str(owner), '--count', '1', '--mb', '8000',
                                 '--gpu', str(a.gpu)], capture_output=True, text=True, check=True)
        selected = [int(v) for v in result.stdout.split()]
        if selected != [a.gpu]:
            raise RuntimeError('Reviewed GPU unavailable')
        os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        import bpy
        import cv2
        import numpy as np
        from mathutils import Matrix
        cv2.setNumThreads(1)
        replay_meta = json.loads((a.replay / 'replay_receipt.json').read_text())
        if not replay_meta['complete'] or replay_meta['motion_modified']:
            raise ValueError('Expected complete unmodified replay export')
        source_changed = bool(replay_meta.get('source_motion_modified', False))
        if any((Path(replay_meta['source']) / n).exists() for n in
               ('root_clearance_receipt.json','motion_adaptation_receipt.json')) and not source_changed:
            raise ValueError('Adapted candidate requires explicit source-change provenance')
        receipt.update(motion_modified=source_changed, render_modified_motion=False,
                       source_motion_change=replay_meta.get('source_motion_change'))
        save()
        replay = np.load(a.replay / 'replay.npz')
        positions, rotations = replay['positions'], replay['rotations']
        fps = float(replay['fps']); frames = len(positions)
        name = f'clip{a.clip:02d}'
        inputs = [a.assemblies / name / 'parametric_assemblies.json',
                  a.rooms / name / 'room_planes.json', a.replay / 'replay.npz',
                  a.replay / 'replay_receipt.json', a.source_video,
                  scripts / 'render_demo_parametric_room.py', Path(__file__)]
        textured_geometry = [g for g in replay_meta['geometry'] if 'surface_material' in g]
        for g in textured_geometry:
            material_spec = g['surface_material']; texture_path = Path(material_spec['basecolor_texture'])
            if hashlib.sha256(texture_path.read_bytes()).hexdigest() != material_spec['texture_sha256']:
                raise ValueError('Surface texture hash mismatch')
            if texture_path not in inputs: inputs.append(texture_path)
        hashes = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
        assembly = json.loads(inputs[0].read_text()); room = json.loads(inputs[1].read_text())
        if replay_meta['camera'] != assembly['camera']:
            calibration = assembly.get('anchor_camera_candidate', {})
            geometry_candidate = False
            if not calibration:
                calibration = assembly.get('joint_camera_curtain_candidate', {})
                geometry_candidate = bool(calibration)
            if (not calibration.get('candidate_only') or calibration.get('accepted') is not False
                    or calibration.get('previous_camera') != replay_meta['camera']
                    or room['camera'] != assembly['camera']):
                raise ValueError('Replay/room camera mismatch without explicit diagnostic provenance')
            if geometry_candidate and room.get('joint_camera_curtain_candidate') != calibration:
                raise ValueError('Joint scene candidate provenance mismatch')
            diagnostic_key = 'scene_camera_diagnostic' if geometry_candidate else 'camera_only_diagnostic'
            receipt[diagnostic_key] = dict(previous_camera=replay_meta['camera'],
                rendered_camera=assembly['camera'], world_motion_changed=False,
                geometry_changed=geometry_candidate, accepted=False,
                limitation='Rendering a camera candidate does not validate retargeting or contacts')
            save()
        # Reuse the procedural builder; export-only leaves its Blender scene live.
        saved_argv = sys.argv
        sys.argv = [str(scripts / 'render_demo_parametric_room.py'), str(a.assemblies),
                    str(a.rooms), str(a.destination / 'static_build'), '--export-only',
                    '--clips', str(a.clip)]
        try:
            runpy.run_path(sys.argv[0], run_name='__main__')
        finally:
            sys.argv = saved_argv
        # The moving object comes from the paired replay, not a frozen duplicate.
        removed = []
        for obj in list(bpy.data.objects):
            if obj.name == 'task_bottle' or obj.name.startswith('crate_'):
                removed.append(obj.name); bpy.data.objects.remove(obj, do_unlink=True)
        if not removed:
            raise ValueError('Static task-object replacement could not be verified')
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        preferences = bpy.context.preferences.addons['cycles'].preferences
        preferences.compute_device_type = 'CUDA'
        preferences.get_devices()
        devices = []
        for device in preferences.devices:
            device.use = device.type == 'CUDA'
            if device.use: devices.append(dict(name=device.name, id=device.id))
        if len(devices) != 1:
            raise RuntimeError(f'Expected one visible CUDA device, got {devices}')
        scene.cycles.device = 'GPU'; scene.cycles.samples = 16
        scene.cycles.use_denoising = True
        scene.render.use_persistent_data = True
        scene.render.threads_mode = 'FIXED'; scene.render.threads = 4
        scene.render.resolution_x, scene.render.resolution_y = 610, 480
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = 'PNG'
        scene.world = bpy.data.worlds.new('room_ambient')
        scene.world.use_nodes = True
        scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.65, .65, .65, 1)
        scene.world.node_tree.nodes['Background'].inputs[1].default_value = .7
        scale = assembly['table']['width'] / 1.525
        light = bpy.data.lights.new('inferred_ceiling_light', 'AREA')
        light.energy, light.size = (0 if room.get('enclosure') else 200 * scale * scale), 4 * scale
        light_obj = bpy.data.objects.new(light.name, light); scene.collection.objects.link(light_obj)
        light_obj.location = (0, 0, room.get('enclosure', {}).get('height', 3.6 * scale) - .3 * scale)
        roots = []
        for g in replay_meta['geometry']:
            root = bpy.data.objects.new(f"replay_{g['id']}", None)
            scene.collection.objects.link(root); roots.append(root)
            material = bpy.data.materials.new(root.name + '_material'); material.use_nodes = True
            bsdf = material.node_tree.nodes.get('Principled BSDF')
            bsdf.inputs['Base Color'].default_value = g['rgba']
            bsdf.inputs['Roughness'].default_value = .5
            surface = g.get('surface_material')
            if surface is not None:
                texture_node = material.node_tree.nodes.new('ShaderNodeTexImage')
                texture_node.image = bpy.data.images.load(surface['basecolor_texture'],check_existing=True)
                texture_node.extension = 'REPEAT'
                material.node_tree.links.new(texture_node.outputs['Color'],bsdf.inputs['Base Color'])
                bsdf.inputs['Roughness'].default_value = surface['roughness']
                bsdf.inputs['Metallic'].default_value = surface['metallic']
            kind = g['type']; size = g['size']; parts = []
            if kind == 7:
                mesh = bpy.data.meshes.new(root.name + '_mesh')
                mesh.from_pydata(replay[f"geom_{g['id']}_vertices"].tolist(), [], replay[f"geom_{g['id']}_faces"].tolist())
                mesh.update(); obj = bpy.data.objects.new(mesh.name, mesh)
                if surface is not None:
                    uv = replay[f"geom_{g['id']}_corner_uv"]
                    if uv.shape != (len(mesh.polygons),3,2) or len(mesh.loops) != uv.size//2 or not np.isfinite(uv).all():
                        raise ValueError('Surface UV topology mismatch')
                    mesh.uv_layers.new(name='IntrinsicSurfaceUV').data.foreach_set('uv',uv.astype(np.float32).ravel())
                scene.collection.objects.link(obj); parts.append(obj)
            elif kind == 6:
                bpy.ops.mesh.primitive_cube_add(size=2); obj = bpy.context.object
                obj.scale = size; parts.append(obj)
            elif kind in (2, 4):
                bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1)
                obj = bpy.context.object; obj.scale = size if kind == 4 else [size[0]] * 3; parts.append(obj)
            elif kind in (3, 5):
                bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=size[0], depth=2 * size[1])
                parts.append(bpy.context.object)
                if kind == 3:
                    for sign in (-1, 1):
                        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=size[0], location=(0, 0, sign * size[1]))
                        parts.append(bpy.context.object)
            else:
                raise ValueError(f'Unsupported exported geometry {kind}')
            for obj in parts:
                obj.parent = root; obj.data.materials.append(material)
        camera = bpy.data.cameras.new('replay_camera')
        camera_obj = bpy.data.objects.new(camera.name, camera); scene.collection.objects.link(camera_obj)
        scene.camera = camera_obj; camera.sensor_fit = 'HORIZONTAL'; camera.sensor_width = 36
        k = np.asarray(assembly['camera']['intrinsics'])
        camera.shift_x = (610 - k[0, 2]) / 1220; camera.shift_y = (k[1, 2] - 480) / 1220
        scene.render.pixel_aspect_y = k[0, 0] / k[1, 1]
        source_pose = np.eye(4); source_pose[:3, :3] = np.asarray(assembly['camera']['camera_to_world_rotation']) @ np.diag([1, -1, -1])
        source_pose[:3, 3] = assembly['camera']['position']
        parent_meta = json.loads((Path(replay_meta['source']) / 'retarget_receipt.json').read_text())
        old_c = np.asarray(parent_meta['camera_position']); old_r = np.asarray(parent_meta['camera_to_robotworld_rotation'])
        old_alt = old_c + .65 * old_r[:, 0] + [0, 0, .25]
        forward = old_c + 2.5 * old_r[:, 2] - old_alt; forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1.]); right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        transform = np.asarray(replay_meta['rigid_transform']['rotation']); offset = np.asarray(replay_meta['rigid_transform']['translation'])
        alt_pose = np.eye(4); alt_pose[:3, :3] = transform @ np.column_stack([right, up, -forward]); alt_pose[:3, 3] = transform @ old_alt + offset
        source_lens = k[0, 0] * 36 / 1220
        alternate_lens = 36 / (2 * np.tan(np.radians(25)) * 610 / 480)
        capture = cv2.VideoCapture(str(a.source_video))
        if not capture.isOpened(): raise ValueError('Source video unavailable')
        writer = None if a.evidence_only else subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                                   '-pix_fmt', 'rgb24', '-s', '1830x480', '-r', str(fps), '-i', '-', '-an',
                                   '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p',
                                   '-threads', '1', '-movflags', '+faststart', str(a.destination / 'comparison.mp4')], stdin=subprocess.PIPE)
        try:
            frame_indices = sorted(set((0, frames // 2, frames - 1))) if a.evidence_only else range(frames)
            changed_interval = (replay_meta.get('source_motion_change') or {}).get('frame_range')
            if a.evidence_only and changed_interval is not None:
                first, last = map(int, changed_interval)
                if not 0 <= first <= last < frames:
                    raise ValueError('Invalid edited interval in replay provenance')
                frame_indices = sorted(set(frame_indices) | {first, (first + last) // 2, last})
            for frame in frame_indices:
                for index, root in enumerate(roots):
                    pose = np.eye(4); pose[:3, :3] = rotations[frame, index]; pose[:3, 3] = positions[frame, index]
                    root.matrix_world = Matrix(pose)
                capture.set(cv2.CAP_PROP_POS_MSEC, 1000 * frame / fps); ok, image = capture.read()
                if not ok: raise RuntimeError(f'Source ended at frame {frame}')
                panels = [cv2.cvtColor(cv2.resize(image, (610, 480)), cv2.COLOR_BGR2RGB)]
                for label, pose, lens in [('source', source_pose, source_lens), ('alternate', alt_pose, alternate_lens)]:
                    camera_obj.matrix_world = Matrix(pose); camera.lens = lens
                    path = a.destination / f'{label}_working.png'; scene.render.filepath = str(path)
                    bpy.ops.render.render(write_still=True)
                    rendered = cv2.imread(str(path))
                    if rendered is None or rendered.shape[:2] != (480, 610): raise RuntimeError('Invalid render')
                    panels.append(cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB))
                for panel, title in zip(panels, ['Original video', 'Detailed room + robot: source camera', 'Detailed room + robot: alternate camera']):
                    cv2.rectangle(panel, (0, 0), (610, 32), (0, 0, 0), -1)
                    cv2.putText(panel, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
                combined = np.concatenate(panels, axis=1)
                status = ('articulated motion candidate; contacts unresolved' if 'changed_joint_names' in (replay_meta.get('source_motion_change') or {})
                          else 'root-placement candidate; contacts unresolved') if source_changed else 'diagnostic: known intersections; motion unchanged'
                cv2.putText(combined, f'{name} frame {frame}/{frames - 1} | {status}',
                            (8, 468), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 0), 1)
                if writer is not None:
                    writer.stdin.write(combined.tobytes())
                if frame in (0, frames // 2, frames - 1):
                    cv2.imwrite(str(a.destination / f'frame_{frame:04d}.jpg'), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
                if frame % 30 == 0:
                    receipt.update(last_completed_frame=frame); save(); print('REPLAY_FRAME', frame, frames, flush=True)
            if writer is not None:
                writer.stdin.close()
                if writer.wait() != 0: raise RuntimeError('Encoder failed')
        finally:
            capture.release()
            if writer is not None and writer.poll() is None:
                writer.stdin.close(); writer.wait()
        for path in inputs:
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[str(path.resolve())]:
                raise ValueError('Input changed while rendering')
        receipt.update(complete=True, frames=len(frame_indices), source_frames=frames,
                       rendered_frame_indices=list(frame_indices),
                       output_type='evidence_stills' if a.evidence_only else 'video',
                       edited_interval=changed_interval,
                       fps=fps, dimensions=[1830, 480],
                       input_sha256=hashes, cuda_devices=devices, physical_gpu=a.gpu,
                       source_camera_matrix=source_pose.tolist(), alternate_camera_matrix=alt_pose.tolist(),
                       replaced_static_object_names=removed,
                       persistent_render_data=True, samples_per_pixel=16,
                       cpu_render_threads=4,
                       textured_geometry_count=len(textured_geometry),
                       scope='Detailed procedural room plus articulated source replay; rendering makes no motion edits',
                       limitations=['Unresolved contacts; no acceptance or physics rollout.',
                                    'Intrinsic bottle materials consumed when exported; other robot materials use base RGBA. Static-room materials preserved.',
                                    'Collision checks are separate reports; video completion does not certify clearance or task success.'])
    except Exception as error:
        receipt['error'] = repr(error); raise
    finally:
        receipt['finished'] = time.time(); save()
        for gpu in selected:
            subprocess.run([sys.executable, str(scripts / 'gpu_slots.py'), 'release', '--owner', str(owner), '--gpu', str(gpu)], check=True)


if __name__ == '__main__':
    main()
