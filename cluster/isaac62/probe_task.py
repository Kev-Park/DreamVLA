"""Bounded real-task reset/step/camera gate on an allocated Linux GPU.

This exercises the merged project, not a substitute stock scene. It uses zero
actions and makes no claim about learned-policy behavior or task success.
"""
import argparse
from collections.abc import Mapping
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback


def main():
    if os.name != 'posix' or sys.version_info[:2] != (3, 12):
        raise SystemExit('Run on an allocated Linux GPU in the isolated Python 3.12 environment')
    version = importlib.metadata.version('isaacsim')
    if not version.startswith('6.2.'):
        raise SystemExit('This gate requires Isaac Sim 6.2, found '+version)
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--ref-motions-path', type=Path)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--num-envs', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 16 <= args.steps <= 512 or not 1 <= args.num_envs <= 4:
        parser.error('Smoke gate requires 16..512 steps and 1..4 environments')
    if not args.device.startswith('cuda:'):
        parser.error('Select one reviewed GPU explicitly with --device cuda:N')
    ffmpeg = shutil.which('ffmpeg')
    ffprobe = shutil.which('ffprobe')
    if ffmpeg is None or ffprobe is None:
        parser.error('ffmpeg and ffprobe are required for the headless video validation gate')
    args.headless = True
    args.enable_cameras = True
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt = {'started': time.time(), 'task': args.task, 'isaacsim': version,
               'device': args.device, 'steps_requested': args.steps,
               'num_envs': args.num_envs, 'completed': False,
               'scope': 'Real task initialization/reset/zero-action stepping/rendering only',
               'policy_validated': False, 'images': []}
    receipt_path = output/'receipt.json'
    receipt_path.write_text(json.dumps(receipt, indent=2))
    app = None
    env = None
    video = None
    try:
        app = AppLauncher(args, multi_gpu=False, fast_shutdown=True).app
        import carb.settings
        settings = carb.settings.get_settings()
        receipt['application_version'] = settings.get('/app/version')
        receipt['asset_root'] = settings.get('/persistent/isaac/asset_root/default')
        if receipt['application_version'] != '.'.join(version.split('.')[:3]):
            raise RuntimeError('Kit application label does not match installed runtime')
        import gymnasium as gym
        import numpy as np
        from PIL import Image
        import torch
        from isaacsim.core.simulation_manager import SimulationManager
        import isaaclab_tasks  # noqa: F401 -- register the actual merged tasks
        from isaaclab_tasks.utils import parse_env_cfg
        from isaaclab.utils.io import dump_yaml
        from isaaclab.sim.utils import bind_physics_material
        from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

        # Exercise real USD material relationships without adding objects to the
        # simulated task. A removed deformable class used to break even scenes
        # and rigid colliders before the environment could be constructed.
        material_stage = Usd.Stage.CreateInMemory()
        material = UsdShade.Material.Define(material_stage, '/Material')
        UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        scene_prim = UsdPhysics.Scene.Define(material_stage, '/Scene').GetPrim()
        PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
        collider_prim = UsdGeom.Cube.Define(material_stage, '/Collider').GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider_prim)
        deformable_prim = UsdGeom.Xform.Define(material_stage, '/Deformable').GetPrim()
        assert deformable_prim.ApplyAPI('OmniPhysicsDeformableBodyAPI')
        plain_prim = UsdGeom.Xform.Define(material_stage, '/Plain').GetPrim()
        checked = []
        for prim in (scene_prim, collider_prim, deformable_prim, plain_prim):
            bind_physics_material(str(prim.GetPath()), '/Material', stage=material_stage)
            bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose='physics')
            if prim == plain_prim:
                assert not bound
            else:
                assert bound.GetPath() == material.GetPath(), prim.GetPath()
            checked.append(str(prim.GetPath()))
        receipt['material_binding_checks'] = checked

        contributed_drawer = args.task == 'DreamVLA-DrawerButton-Open-Drawer-SONIC-Teacher-Repair-v0'
        contributed_button = args.task == 'DreamVLA-DrawerButton-Button-Press-Standing-SONIC-v0'
        if contributed_drawer:
            from dreamvla_drawer_button.isaac import sonic_teacher_repair as contributed
            contributed.register_task()
        elif contributed_button:
            from dreamvla_drawer_button.isaac import motion_tracking_button_press_standing_sonic_env as contributed
            contributed.register_task()
        cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs,
                            enable_cameras=True)
        if contributed_drawer:
            from dreamvla_drawer_button.isaac.sonic_teacher_repair_contract import RepairSpec
            from dreamvla_drawer_button.scene import close_drawer_on_reset
            contributed.configure(cfg, RepairSpec(scale=0.5))
            close_drawer_on_reset(cfg)
        if contributed_drawer or contributed_button:
            # Measurement only: verify contact rows against the articulation.
            cfg.scene.contact_forces.track_pose = True
            from dreamvla_drawer_button.isaac.camera import ego_camera_cfg
            cfg.scene.camera_robot = ego_camera_cfg(cfg.scene.robot.spawn.usd_path)
            # Pose telemetry is needed for the independent mount check below.
            cfg.scene.camera_robot.update_latest_camera_pose = True
        if not (contributed_drawer or contributed_button):
            if hasattr(cfg.scene, 'contact_forces'):
                cfg.scene.contact_forces.track_pose = True
            if getattr(cfg.scene, 'camera_robot', None) is not None:
                cfg.scene.camera_robot.update_latest_camera_pose = True
        cfg.seed = 17
        if args.ref_motions_path is not None:
            if not hasattr(cfg, 'ref_motions_path'):
                raise ValueError('This task has no ref_motions_path configuration')
            cfg.ref_motions_path = str(args.ref_motions_path.expanduser().resolve(strict=True))
        receipt['ref_motions_path'] = str(getattr(cfg, 'ref_motions_path', ''))
        receipt['physics_dt'] = cfg.sim.dt
        receipt['decimation'] = cfg.decimation
        dump_yaml(str(output/'env.yaml'), cfg)
        env = gym.make(args.task, cfg=cfg, render_mode='rgb_array')
        base = env.unwrapped
        receipt['episode_length_s'] = base.max_episode_length_s
        receipt['max_episode_length'] = base.max_episode_length
        if args.task.startswith('DreamVLA-DrawerButton-'):
            assert base.max_episode_length_s == 10.0 and base.max_episode_length == 500
            assert abs(base.step_dt-.02) < 1e-9
        if SimulationManager.get_active_physics_engine() != 'physx':
            raise RuntimeError('Task migration must preserve the PhysX engine')
        robot = base.scene['robot']
        visual = None
        if contributed_button:
            from dreamvla_drawer_button.button_visual import ButtonTaskVisual, manifest
            visual = ButtonTaskVisual(base)
            receipt['button_visual_manifest'] = manifest()
        if not isinstance(robot.data.joint_pos, torch.Tensor):
            raise TypeError('Project asset interface must preserve Torch tensors')
        receipt['joint_names'] = list(robot.joint_names)
        receipt['body_names'] = list(robot.body_names)

        def finite(value, name):
            if isinstance(value, torch.Tensor):
                if not torch.isfinite(value).all():
                    raise RuntimeError('Non-finite tensor: '+name)
            elif isinstance(value, Mapping):
                for key, item in value.items():
                    finite(item, name+'/'+str(key))

        def rgb(value, name):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            pixels = np.asarray(value)
            if pixels.ndim == 4:
                pixels = pixels[0]
            if pixels.ndim != 3 or pixels.shape[-1] not in (3, 4) or min(pixels.shape[:2]) < 16:
                raise RuntimeError(f'Invalid RGB shape for {name}: {pixels.shape}')
            if pixels.dtype != np.uint8 or not np.isfinite(pixels).all():
                raise RuntimeError(f'Expected finite uint8 RGB for {name}, got {pixels.dtype}')
            pixels = pixels[..., :3]
            if pixels.max() == 0 or pixels.std() == 0:
                raise RuntimeError('Black or constant RGB output: '+name)
            return np.ascontiguousarray(pixels)

        def frame(value, name, step):
            pixels = rgb(value, name)
            filename = re.sub(r'[^a-zA-Z0-9_-]', '_', name)+f'_{step:04d}.png'
            Image.fromarray(pixels).save(output/filename)
            receipt['images'].append({'file': filename, 'shape': list(pixels.shape),
                                      'mean': float(pixels.mean()), 'std': float(pixels.std())})

        with torch.inference_mode():
            obs, _ = env.reset(seed=17)
        if visual is not None:
            visual.reset()
            receipt.setdefault('button_visual_samples', []).append(visual.update())
        finite(obs, 'reset_observations')
        def check_contact_order():
            if 'contact_forces' not in base.scene.sensors:
                return
            sensor = base.scene['contact_forces']
            ids, names = robot.find_bodies(sensor.body_names, preserve_order=True)
            assert names == sensor.body_names
            expected = robot.data.body_pos_w[:, ids]
            error = float((sensor.data.pos_w-expected).abs().max())
            assert error < 1e-5, ('Contact rows do not match articulation bodies', error)
            receipt.setdefault('contact_order_checks', []).append(
                dict(num_envs=args.num_envs, bodies=len(names), maximum_position_error_m=error))
        check_contact_order()
        camera_params = []
        if 'camera_robot' in base.scene.sensors:
            import omni.replicator.core as rep
            for product in base.scene['camera_robot']._render_product_paths:
                annotator = rep.AnnotatorRegistry.get_annotator('camera_params')
                annotator.attach(product)
                camera_params.append(annotator)
        def check_native_camera_mount():
            if 'camera_robot' not in base.scene.sensors:
                return
            from isaaclab.utils.math import matrix_from_quat
            sensor = base.scene['camera_robot']
            sensor.update(0.0, force_recompute=True)
            actual = sensor.data
            path = sensor._view.prim_paths[0]  # Concrete path; cfg holds an env regex after scene resolution.
            camera_prim = base.sim.stage.GetPrimAtPath(path)
            assert camera_prim.IsValid(), path
            parent_prim = camera_prim.GetParent()
            body_prim = parent_prim
            while body_prim and body_prim.GetName() not in robot.body_names:
                body_prim = body_prim.GetParent()
            assert body_prim, 'Camera has no physical robot ancestor'
            ids, names = robot.find_bodies([body_prim.GetName()], preserve_order=True)
            assert len(ids) == 1
            # Static chain from physical ancestor through the camera mount.
            # The camera's authored offset is tested against its config separately.
            cache = UsdGeom.XformCache()
            mount, reset = cache.ComputeRelativeTransform(parent_prim, body_prim)
            assert not reset
            mount = np.asarray(mount).T
            offset = cfg.scene.camera_robot.offset
            assert offset.convention == 'opengl'
            oq = torch.tensor(offset.rot, device=base.device).reshape(1, 4)
            # Preserve the original USD camera-authoring semantics. Its accepted
            # rounded quaternion is not unit length; silently normalizing it
            # predicts a different orientation from Gf.Rotation in both SDKs.
            from pxr import Gf
            normalized_offset_rotation = matrix_from_quat(oq)[0].cpu().numpy()
            offset_rotation = np.asarray(Gf.Matrix3d(Gf.Rotation(
                Gf.Quatd(float(offset.rot[0]), Gf.Vec3d(*offset.rot[1:]))))).T
            local_pos = mount[:3, 3]+mount[:3, :3] @ np.asarray(offset.pos)
            local_rotation = mount[:3, :3] @ offset_rotation
            body_rotation = matrix_from_quat(robot.data.body_quat_w[:, ids[0]]).cpu().numpy()
            expected_pos = robot.data.body_pos_w[:, ids[0]].cpu().numpy()+body_rotation @ local_pos
            expected_rotation = body_rotation @ local_rotation
            sensor_pos_error = float(np.max(np.abs(actual.pos_w.cpu().numpy()-expected_pos)))
            sensor_rotation_error = float(np.max(np.abs(matrix_from_quat(actual.quat_w_opengl).cpu().numpy()-expected_rotation)))
            params = [a.get_data() for a in camera_params]
            render_world = np.stack([np.linalg.inv(np.asarray(d['cameraViewTransform']).reshape(4, 4)) for d in params])
            render_pos_error = float(np.max(np.abs(render_world[:, 3, :3]-expected_pos)))
            render_rotation_error = float(np.max(np.abs(render_world[:, :3, :3].transpose(0, 2, 1)-expected_rotation)))
            receipt.setdefault('camera_mount_checks', []).append(dict(
                num_envs=base.num_envs, parent=names[0], prim_path=path,
                physical_ancestor_to_mount=mount.tolist(), expected_positions=expected_pos.tolist(),
                offset_quaternion_norm_squared=sum(float(value)**2 for value in offset.rot),
                offset_semantics='Original Gf.Rotation authoring; no production quaternion changed',
                normalized_offset_rotation_difference=float(np.max(np.abs(offset_rotation-normalized_offset_rotation))),
                expected_rotations=expected_rotation.tolist(),
                sensor_rotations=matrix_from_quat(actual.quat_w_opengl).cpu().tolist(),
                renderer_rotations=render_world[:, :3, :3].transpose(0, 2, 1).tolist(),
                maximum_position_error_m=sensor_pos_error,
                maximum_rotation_matrix_error=sensor_rotation_error,
                renderer_maximum_position_error_m=render_pos_error,
                renderer_maximum_rotation_matrix_error=render_rotation_error,
                passed=max(sensor_pos_error, sensor_rotation_error, render_pos_error, render_rotation_error) < 1e-5))

        def check_camera_mount():
            if not (contributed_drawer or contributed_button):
                check_native_camera_mount()
                return
            import xml.etree.ElementTree as ET
            from dreamvla_drawer_button.paths import BACKEND_ROOT
            from dreamvla_drawer_button.contracts import scene as original_scene_contract
            from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_from_euler_xyz, quat_mul
            urdf = ET.parse(BACKEND_ROOT/'Sim2Real/resources/robots/g1_description/g1_29dof_with_hand.urdf')
            joint = urdf.find("./joint[@name='d435_joint']")
            assert joint is not None and joint.get('type') == 'fixed'
            parent = joint.find('parent').get('link')
            origin = joint.find('origin')
            xyz = torch.tensor([float(x) for x in origin.get('xyz').split()], device=base.device)
            rpy = torch.tensor([float(x) for x in origin.get('rpy').split()], device=base.device)
            mount_q = quat_from_euler_xyz(rpy[0:1], rpy[1:2], rpy[2:3])
            ids, _ = robot.find_bodies([parent], preserve_order=True)
            parent_pos = robot.data.body_pos_w[:, ids[0]]
            parent_q = robot.data.body_quat_w[:, ids[0]]
            original_camera = original_scene_contract('drawer' if contributed_drawer else 'standing_button')['camera']
            assert [cfg.scene.camera_robot.width, cfg.scene.camera_robot.height] == original_camera['resolution']
            assert cfg.scene.camera_robot.spawn.focal_length == original_camera['focal_length']
            assert cfg.scene.camera_robot.spawn.horizontal_aperture == original_camera['horizontal_aperture']
            offset_pos = torch.tensor(original_camera['pos'], device=base.device).reshape(1, 3)
            offset_q = torch.tensor(original_camera['rot'], device=base.device).reshape(1, 4)
            local_pos = xyz.reshape(1, 3)+quat_apply(mount_q, offset_pos)
            expected_pos = parent_pos+quat_apply(parent_q, local_pos.expand(base.num_envs, -1))
            expected_q = quat_mul(parent_q, quat_mul(mount_q, offset_q).expand(base.num_envs, -1))
            camera_sensor = base.scene['camera_robot']
            cached_camera_pos = camera_sensor.data.pos_w.clone()
            # Match production collection's explicit capture boundary, including
            # the first frame following a reset without a physics advance.
            camera_sensor.update(0.0, force_recompute=True)
            camera = camera_sensor.data
            pos_error = float((camera.pos_w-expected_pos).abs().max())
            actual_q = camera.quat_w_opengl
            quat_error = float(torch.minimum((actual_q-expected_q).abs().amax(-1),
                                            (actual_q+expected_q).abs().amax(-1)).max())
            from isaacsim.core.prims import XFormPrim
            camera_parts = base.scene['camera_robot'].cfg.prim_path.split('/')
            assert camera_parts.count(parent) == 1
            parent_path = '/'.join(camera_parts[:camera_parts.index(parent)+1])
            parent_view = XFormPrim(parent_path, reset_xform_properties=False)
            parent_view.initialize()
            def values(pose):
                return [x.cpu().tolist() if isinstance(x, torch.Tensor) else np.asarray(x).tolist() for x in pose]
            def serializable(value):
                if isinstance(value, dict):
                    return {key: serializable(item) for key, item in value.items()}
                if isinstance(value, (list, tuple)):
                    return [serializable(item) for item in value]
                if hasattr(value, 'tolist'):
                    return value.tolist()
                return value
            diagnostics = dict(renderer_camera_params=[serializable(a.get_data()) for a in camera_params],
                               parent_physx=[parent_pos.cpu().tolist(), parent_q.cpu().tolist()],
                               parent_usd=values(parent_view.get_world_poses()),
                               parent_fabric=values(parent_view.get_world_poses(usd=False)),
                               camera_local=values(base.scene['camera_robot']._view.get_local_poses()),
                               legacy_context_physics_view=base.sim.physics_sim_view is not None,
                               manager_physics_view=SimulationManager.get_physics_sim_view() is not None,
                               fabric_enabled=base.sim.is_fabric_enabled(),
                               fabric_force_update=hasattr(base.sim._fabric_iface, 'force_update'),
                               physics_steps=SimulationManager.get_num_physics_steps(),
                               cached_camera_positions=cached_camera_pos.cpu().tolist(),
                               camera_read_only_hierarchy_positions=camera.pos_w.cpu().tolist(),
                               camera_usd=values(camera_sensor._view.get_world_poses()),
                               update_latest_camera_pose=camera_sensor.cfg.update_latest_camera_pose)
            # The renderer reports a row-vector world-to-camera view matrix.
            # Invert it independently; sensor telemetry alone must not certify
            # an image rendered from an incorrectly anchored world transform.
            render_world = np.stack([
                np.linalg.inv(np.asarray(data['cameraViewTransform']).reshape(4, 4))
                for data in diagnostics['renderer_camera_params']])
            render_pos_error = float(np.max(np.abs(render_world[:, 3, :3]-expected_pos.cpu().numpy())))
            render_rot_error = float(np.max(np.abs(
                render_world[:, :3, :3].transpose(0, 2, 1)-matrix_from_quat(expected_q).cpu().numpy())))
            receipt.setdefault('camera_mount_checks', []).append(dict(
                num_envs=base.num_envs, parent=parent, prim_path=cfg.scene.camera_robot.prim_path,
                maximum_position_error_m=pos_error, maximum_quaternion_component_error=quat_error,
                expected_positions=expected_pos.cpu().tolist(), actual_positions=camera.pos_w.cpu().tolist(),
                expected_quaternions_opengl=expected_q.cpu().tolist(), actual_quaternions_opengl=actual_q.cpu().tolist(),
                renderer_maximum_position_error_m=render_pos_error,
                renderer_maximum_rotation_matrix_error=render_rot_error,
                passed=max(pos_error, quat_error, render_pos_error, render_rot_error) < 1e-5,
                diagnostics=diagnostics))
            # Retain reset and stepped evidence even if the reset pose is stale.
            # Acceptance below still requires every sampled mount check to pass.
        receipt['pid'] = os.getpid()
        inventory = subprocess.run(['nvidia-smi', '-q', '-x'], capture_output=True,
                                   text=True, check=True, timeout=20)
        (output/'nvidia_after_startup.xml').write_text(inventory.stdout)
        # Warm up render products without advancing physics.
        before = SimulationManager.get_num_physics_steps()
        # Keep the diagnostic viewport inside enclosed scenes. This changes
        # only the spectator camera, never a policy's observation camera.
        center = robot.data.root_pos_w[0].detach().cpu().numpy()
        eye = (center + np.asarray([-1.4, -1.4, 0.9])).tolist()
        target = (center + np.asarray([0.0, 0.0, 0.25])).tolist()
        base.sim.set_camera_view(eye, target, camera_prim_path=cfg.viewer.cam_prim_path)
        receipt['diagnostic_camera'] = {'eye': eye, 'target': target,
                                        'prim_path': cfg.viewer.cam_prim_path,
                                        'policy_camera_changed': False}
        # rgb_array attaches its render product lazily. Attach before warming
        # the renderer; warming only existing scene sensors leaves this product
        # empty on its first capture.
        env.render()
        for _ in range(8):
            base.sim.render()
        if SimulationManager.get_num_physics_steps() != before:
            raise RuntimeError('Render warmup advanced physics')
        frame(env.render(), 'third_person_reset', 0)
        check_camera_mount()
        roots, quats, joints, velocities, counters = [], [], [], [], []
        terminated_count = truncated_count = 0
        actions = torch.zeros((base.num_envs, base.action_manager.total_action_dim),
                              device=base.device)
        with torch.inference_mode():
            for step in range(args.steps):
                obs, reward, terminated, truncated, _ = env.step(actions)
                finite(obs, 'observations')
                finite(reward, 'reward')
                if step in {0, args.steps-1}:
                    check_contact_order()
                    check_camera_mount()
                for name, value in (('root_pos_w', robot.data.root_pos_w),
                                    ('root_quat_w', robot.data.root_quat_w),
                                    ('joint_pos', robot.data.joint_pos),
                                    ('joint_vel', robot.data.joint_vel)):
                    finite(value, name)
                norm = torch.linalg.vector_norm(robot.data.root_quat_w, dim=-1)
                if not torch.allclose(norm, torch.ones_like(norm), atol=1e-3, rtol=0):
                    raise RuntimeError('Robot root quaternion is not normalized')
                roots.append(robot.data.root_pos_w.detach().cpu().numpy().copy())
                quats.append(robot.data.root_quat_w.detach().cpu().numpy().copy())
                joints.append(robot.data.joint_pos.detach().cpu().numpy().copy())
                velocities.append(robot.data.joint_vel.detach().cpu().numpy().copy())
                counters.append(SimulationManager.get_num_physics_steps())
                terminated_count += int(terminated.sum().item())
                truncated_count += int(truncated.sum().item())
                before = SimulationManager.get_num_physics_steps()
                if visual is not None:
                    sample = visual.update()
                    if step in {0, args.steps-1}:
                        receipt.setdefault('button_visual_samples', []).append(sample)
                pixels = rgb(env.render(), 'third_person')
                if video is None:
                    height, width = pixels.shape[:2]
                    video = subprocess.Popen(
                        [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error',
                         '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
                         '-framerate', str(1/(cfg.sim.dt*cfg.decimation)), '-i', 'pipe:0',
                         '-an', '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p',
                         str(output/'third_person.mp4')],
                        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                video.stdin.write(pixels.tobytes())
                if step in {15, args.steps//2, args.steps-1}:
                    frame(pixels, 'third_person', step)
                    for name, sensor in base.scene.sensors.items():
                        data = getattr(getattr(sensor, 'data', None), 'output', {})
                        if 'rgb' in data:
                            frame(data['rgb'], name, step)
                if SimulationManager.get_num_physics_steps() != before:
                    raise RuntimeError('Camera capture advanced physics')
        video.stdin.close()
        video.wait(timeout=30)
        if video.returncode:
            raise RuntimeError('Video encoding failed: '+video.stderr.read().decode(errors='replace'))
        video.stderr.close()
        if not (output/'third_person.mp4').stat().st_size:
            raise RuntimeError('Encoded video is empty')
        probe = subprocess.run(
            [ffprobe, '-v', 'error', '-select_streams', 'v:0', '-count_frames',
             '-show_entries', 'stream=nb_read_frames,width,height,avg_frame_rate,duration',
             '-of', 'json', str(output/'third_person.mp4')],
            capture_output=True, text=True, check=True, timeout=30)
        stream = json.loads(probe.stdout)['streams'][0]
        if int(stream['nb_read_frames']) != len(roots):
            raise RuntimeError('Encoded video frame count differs from stepped frames')
        if (int(stream['height']), int(stream['width'])) != pixels.shape[:2]:
            raise RuntimeError('Encoded video resolution differs from rendered RGB')
        receipt['video'] = {'file': 'third_person.mp4', 'frames_submitted': len(roots),
                            'fps': 1/(cfg.sim.dt*cfg.decimation), 'ffprobe': stream}
        np.savez(output/'trajectory.npz', root_pos_w=np.asarray(roots),
                 root_quat_w=np.asarray(quats), joint_pos=np.asarray(joints),
                 joint_vel=np.asarray(velocities), physics_step=np.asarray(counters))
        # Keep reset in the same inference context as stepping: cached simulator
        # tensors allocated there cannot legally be mutated outside that context.
        # Save the stepped trace first so a reset failure retains its evidence.
        with torch.inference_mode():
            obs, _ = env.reset(seed=17)
        if visual is not None:
            visual.reset()
            receipt.setdefault('button_visual_samples', []).append(visual.update())
        finite(obs, 'final_reset_observations')
        receipt['steps_completed'] = len(roots)
        assert all(check['passed'] for check in receipt.get('camera_mount_checks', [])), (
            'Physical camera mount mismatch; see reset and stepped camera_mount_checks')
        receipt.update(completed=True, steps_completed=len(roots),
                       terminated_count=terminated_count, truncated_count=truncated_count,
                       task_success_assessed=False, finished=time.time())
    except BaseException:
        receipt.update(error=traceback.format_exc(), finished=time.time())
        raise
    finally:
        receipt_path.write_text(json.dumps(receipt, indent=2))
        try:
            if video is not None:
                if video.stdin is not None and not video.stdin.closed:
                    try:
                        video.stdin.close()
                    except BrokenPipeError:
                        pass
                if video.poll() is None:
                    video.terminate()
                    video.wait(timeout=10)
                if video.stderr is not None and not video.stderr.closed:
                    video.stderr.close()
            if env is not None:
                env.close()
        except BaseException:
            receipt.update(completed=False, cleanup_error=traceback.format_exc())
            raise
        finally:
            try:
                if app is not None:
                    receipt_path.write_text(json.dumps(receipt, indent=2))
                    app.close(exit_code=0 if receipt.get('completed') else 1)
            except BaseException:
                receipt.update(completed=False, cleanup_error=traceback.format_exc())
                raise
            finally:
                receipt_path.write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
