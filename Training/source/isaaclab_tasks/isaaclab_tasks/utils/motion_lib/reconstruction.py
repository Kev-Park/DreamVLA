"""Explicit-time reconstruction references in their registered room frame."""
import json
from pathlib import Path

import numpy as np
import pytorch_kinematics as pk
import torch

from .motion_lib_base import MotionLibBase, JointNamesOrder, quaternion_to_matrix


def finger_reference_channels(source):
    motor = np.asarray(source["finger_joint_positions"])
    physical = np.asarray(source.get("finger_physical_joint_positions", motor))
    if motor.shape != (len(source["time"]), 14) or physical.shape != motor.shape or not np.isfinite(motor).all() or not np.isfinite(physical).all():
        raise ValueError("Invalid physical/motor finger reference channels")
    return motor, physical


class ReconstructionMotionLib(MotionLibBase):
    fixed_scene_references = True

    def __init__(self, num_envs, device, motion_file):
        self.num_envs, self._device = num_envs, device
        self._sim_fps, self._motion_fps = 50, 30
        self.has_action, self.mesh_parsers = False, None
        self.path = Path(motion_file)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self._motion_data_list = []
        import hashlib
        for item in self.manifest["clips"]:
            file = self.path / item["reference"]
            if hashlib.sha256(file.read_bytes()).hexdigest() != item["reference_sha256"]:
                raise ValueError("Changed reconstruction reference " + str(file))
            with np.load(file) as z:
                self._motion_data_list.append(dict(z))
        self._num_unique_motions = len(self._motion_data_list)
        if self._num_unique_motions != 6:
            raise ValueError("Expected the six registered reconstruction scenes")
        self.setup_constants(fix_height=False, multi_thread=False)

    def load_motions(self):
        urdf=Path("HumanoidVerse/humanoidverse/data/robots/g1/g1_29dof.urdf").read_text()
        calibrations=[c.get('kinematic_calibration') for c in self.manifest['clips']]
        if any(calibrations):
            # New, explicitly calibrated candidates only. Preserve historical
            # inputs exactly; do not silently reinterpret old checkpoints.
            import hashlib,xml.etree.ElementTree as ET
            from scipy.spatial.transform import Rotation
            if not all(c==calibrations[0] for c in calibrations):
                raise ValueError('Reference clips disagree on robot calibration')
            spec=calibrations[0];file=Path(spec['path']).expanduser()
            if hashlib.sha256(file.read_bytes()).hexdigest()!=spec['sha256']:
                raise ValueError('Robot calibration audit changed')
            audit=json.loads(file.read_text());assert audit['complete']
            xml=ET.fromstring(urdf);updates=[]
            for item in audit['native_joint_frames']:
                name=Path(item['path']).name;joint=xml.find(f"joint[@name='{name}']")
                if joint is None:continue
                if joint.find('parent').get('link')!=Path(item['body0'][0]).name or joint.find('child').get('link')!=Path(item['body1'][0]).name:
                    raise ValueError('Native/reference robot joint topology differs: '+name)
                origin=joint.find('origin');q0=np.asarray(item['local_rot0']);q1=np.asarray(item['local_rot1'])
                native=Rotation.from_quat(q0[[1,2,3,0]])*Rotation.from_quat(q1[[1,2,3,0]]).inv()
                previous=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' '))
                if (native.inv()*previous).magnitude()>1e-5:raise ValueError('Unsupported robot joint rotation difference: '+name)
                position=np.asarray(item['local_pos0'])-native.apply(item['local_pos1'])
                if np.linalg.norm(np.fromstring(origin.get('xyz','0 0 0'),sep=' ')-position)>1e-6:
                    origin.set('xyz',' '.join(map(str,position)));updates.append(name)
            urdf=ET.tostring(xml,encoding='unicode')
            print('[reconstruction] explicit native joint-origin calibration:',updates)
        chain = pk.build_chain_from_urdf(urdf)
        self.fk_chain=chain
        self.joint_names = list(JointNamesOrder)
        fields = {k: [] for k in ("transl", "quats", "dof_pos", "finger_pos", "finger_physical_pos", "local_keypts",
                                  "global_keypts", "global_keypts_vel", "body_ang_vel", "object_poses")}
        lengths, starts, ends = [], [], []
        for source, meta in zip(self._motion_data_list, self.manifest["clips"]):
            if list(source["body_joint_names"]) != self.joint_names:
                raise ValueError("Body joint order differs from the reconstruction export")
            time = source["time"]
            np.testing.assert_allclose(time, np.arange(len(time))/30, atol=1e-5)
            q = torch.as_tensor(source["body_joint_positions"], dtype=torch.float32)
            motor, physical = finger_reference_channels(source)
            root = torch.as_tensor(source["root_pose_wxyz"], dtype=torch.float32)
            local = self.get_keypts(q, self.joint_names, chain)
            world = self.transform_keypts(local, root[:, 3:], root[:, :3])
            rotation = quaternion_to_matrix(root[:, 3:]).unsqueeze(1) @ self.get_link_rots(q, self.joint_names, chain)
            av = torch.zeros((*rotation.shape[:2], 3), dtype=torch.float32)
            av[:-1] = self._matrix_to_axisangle(rotation[1:] @ rotation[:-1].transpose(-1, -2)) * 30
            av[-1] = av[-2]
            values = dict(transl=root[:, :3], quats=root[:, 3:], dof_pos=q,
                          finger_pos=torch.as_tensor(motor, dtype=torch.float32),
                          finger_physical_pos=torch.as_tensor(physical, dtype=torch.float32),
                          local_keypts=local, global_keypts=world,
                          global_keypts_vel=torch.gradient(world, spacing=(1/30,), dim=(0,))[0],
                          body_ang_vel=av,
                          object_poses=torch.as_tensor(source["object_pose_wxyz"], dtype=torch.float32))
            for key in fields:
                fields[key].append(values[key])
            lengths.append(len(time))
            start, end = meta["contact_interval"]
            starts.append(start)
            ends.append(end)
        count = max(lengths)
        for key, seq in fields.items():
            padded = [torch.cat([v, v[-1:].expand(count-len(v), *v.shape[1:])]) for v in seq]
            setattr(self, key, torch.stack(padded).to(self._device))
        self._motion_num_frames = torch.tensor(lengths, device=self._device, dtype=torch.int32)
        self._motion_dt = torch.full((6,), 1/30, device=self._device)
        self._motion_lengths = (self._motion_num_frames-1) * self._motion_dt
        self.switch_idxs = torch.tensor(starts, device=self._device, dtype=torch.float32)
        self.release_idxs = torch.tensor(ends, device=self._device, dtype=torch.float32)
        self.offsets = torch.zeros((6, 3), device=self._device)
        self.grab_pos = self.object_poses[torch.arange(6, device=self._device),
                                        self.switch_idxs.long(), :3].clone()
        self._num_motions = 6
        print("[reconstruction] six explicit 30-Hz references, 14 fingers, fixed room placement")

    def get_motion_state(self, motion_ids, motion_times):
        result = super().get_motion_state(motion_ids, motion_times)
        i, j, t = self._calc_frame_blend(motion_times, self._motion_lengths[motion_ids],
                                       self._motion_num_frames[motion_ids], self._motion_dt[motion_ids])
        result["finger_pos"] = torch.lerp(self.finger_pos[motion_ids, i],
                                          self.finger_pos[motion_ids, j], t.unsqueeze(-1))
        # User-approved reward target (2026-12-30). Motor targets continue to
        # supply observations/actuation; loaded drive deflection is not a
        # desired physical tracking error. Old single-channel files are exact
        # fallbacks to their existing motor targets.
        result["finger_physical_pos"] = torch.lerp(self.finger_physical_pos[motion_ids, i],
                                                   self.finger_physical_pos[motion_ids, j], t.unsqueeze(-1))
        frame = motion_times / self._motion_dt[motion_ids]
        result["is_closed"] = (frame >= self.switch_idxs[motion_ids]) & (frame <= self.release_idxs[motion_ids])
        return result
