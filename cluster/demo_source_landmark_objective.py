"""Confidence-filtered source-image landmark guidance in a fixed camera.

Detector outputs are uncertain human observations, not robot ground truth.
Robust residuals allow embodiment differences. No time-phase labels are used.
"""
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np


class SourceLandmarks:
    def __init__(self, model, report_path, source, frames):
        report_path = Path(report_path)
        report = json.loads(report_path.read_text())
        registration = report['registered_view']
        if registration is None:
            raise ValueError('Exact registered source camera required')
        for path, digest in report['input_sha256'].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Alignment source changed: {path}')
        source_motion = (Path(source)/'g1_motion.npz').resolve()
        if report['input_sha256'][str(source_motion)] != hashlib.sha256(source_motion.read_bytes()).hexdigest():
            raise ValueError('Alignment must belong to the original parent motion')
        arrays_path = report_path.parent/'dense_alignment.npz'
        arrays = np.load(arrays_path)
        self.detector = arrays['detector']
        self.valid = arrays['valid']
        names = list(report['mapping'].values())
        self.indices = [i for i,name in enumerate(names) if any(part in name for part in ('shoulder', 'elbow', 'wrist'))]
        self.bodies = [model.body(names[i]).id for i in self.indices]
        assert len(self.indices) == 6 and len(self.detector) == frames
        assert self.detector.shape == (frames, len(names), 3)
        self.K = np.asarray(registration['camera']['intrinsics'])
        camera_rotation = np.asarray(registration['camera']['camera_to_world_rotation'])
        transform = np.asarray(registration['rigid_transform']['rotation'])
        offset = np.asarray(registration['rigid_transform']['translation'])
        self.rotation = camera_rotation.T@transform
        self.offset = camera_rotation.T@(offset-np.asarray(registration['camera']['position']))
        self.jacobian = np.zeros((3, model.nv))
        self.weight = .2
        self.huber_delta_px = 50.
        self.input_sha256 = {str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (report_path, arrays_path, Path(__file__))}

    def validate_gradient(self, model, data, poses, addresses, dofs):
        checks = []
        direction = np.sin(np.arange(len(dofs))+.37)
        direction /= np.linalg.norm(direction)
        for frame in sorted({0, len(poses)//3, len(poses)//2, len(poses)-1}):
            data.qpos[:] = poses[frame]; mujoco.mj_kinematics(model,data); mujoco.mj_comPos(model,data)
            cost, gradient = self.evaluate(model,data,frame,dofs)
            values = []
            for step in (1e-6,-1e-6):
                data.qpos[:] = poses[frame]; data.qpos[addresses] += step*direction
                mujoco.mj_kinematics(model,data); mujoco.mj_comPos(model,data)
                values.append(self.evaluate(model,data,frame,dofs)[0])
            numerical = (values[0]-values[1])/2e-6
            analytic = float(gradient@direction)
            relative = abs(numerical-analytic)/max(1.,abs(numerical),abs(analytic))
            checks.append(dict(frame=frame,cost=cost,analytic=analytic,numerical=numerical,relative_error=relative))
        data.qpos[:] = poses[0]
        if max(row['relative_error'] for row in checks) > 1e-4:
            raise ValueError(f'Source-image gradient validation failed: {checks}')
        return checks

    def evaluate(self, model, data, frame, dofs):
        cost = 0.; gradient = np.zeros(len(dofs))
        for index, body in zip(self.indices, self.bodies):
            if not self.valid[frame,index]:
                continue
            camera = self.rotation@data.xpos[body]+self.offset
            projected = self.K@camera
            if projected[2] <= .01:
                raise ValueError('Landmark behind registered camera')
            error = projected[:2]/projected[2]-self.detector[frame,index,:2]
            norm = float(np.linalg.norm(error))
            delta = self.huber_delta_px
            weight = self.weight*float(np.clip(self.detector[frame,index,2],0,1))
            if norm <= delta:
                cost += weight*norm*norm
                image_gradient = 2*weight*error
            else:
                cost += weight*(2*delta*norm-delta*delta)
                image_gradient = 2*weight*delta*error/norm
            projection_jacobian = (self.K[:2]*projected[2]-projected[:2,None]*self.K[2])/projected[2]**2
            mujoco.mj_jacBody(model,data,self.jacobian,None,body)
            gradient += image_gradient@projection_jacobian@self.rotation@self.jacobian[:,dofs]
        return cost, gradient
