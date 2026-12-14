"""Transfer the right wrist with an outline-fitted bottle using bounded arm IK.

No phase labels. Root, legs, fingers, left arm, object track and cameras remain
unchanged. This is a pending candidate, not collision-free or accepted motion.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'assembly', 'contact_audit', 'destination'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args(); source = a.source.resolve()
    audit = json.loads(a.contact_audit.read_text())
    if not audit['complete'] or not audit['diagnostic_only']:
        raise ValueError('Expected completed fitted-bottle diagnostic')
    inputs = [source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    inputs += [a.assembly.resolve(), a.contact_audit.resolve()]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    for p in inputs[:-1]:
        if audit['input_sha256'].get(str(p.resolve())) != hashes[str(p.resolve())]:
            raise ValueError('Diagnostic/source mismatch')
    spec = json.loads(a.assembly.read_text())['reference_frame_task_object']
    center = np.asarray(audit['fitted_profile_midpoint_in_mocap_frame_m'])
    axis = np.asarray(audit['fitted_profile_axis_in_mocap_frame'])
    axis /= np.linalg.norm(axis)
    # Shortest axis alignment avoids an arbitrary twist of an axisymmetric bottle.
    cross = np.cross([0.,0.,1.], axis)
    angle = np.arccos(np.clip(axis[2], -1., 1.))
    turn = Rotation.from_rotvec(cross / max(np.linalg.norm(cross), 1e-12) * angle).as_matrix()
    # Clip02's independently measured fitted center is about 12.09cm from
    # the legacy mocap origin; retain a bounded 12.5cm initialization envelope.
    if np.linalg.norm(center) > .125 or angle > np.deg2rad(15):
        raise ValueError('Transfer outside bounded small-placement hypothesis')
    tree = ET.parse(inputs[0]); root = tree.getroot()
    body = root.find(".//body[@name='demo_object']")
    if body is None or body.findall('body'): raise ValueError('Unsupported nested object')
    old_names = {g.get('name') for g in body.findall('geom')}
    for g in list(body.findall('geom')): body.remove(g)
    contact = root.find('contact')
    if contact is not None:
        for pair in list(contact.findall('pair')):
            if pair.get('geom1') in old_names or pair.get('geom2') in old_names:
                contact.remove(pair)
    asset = root.find('asset')
    if asset is None: asset = ET.SubElement(root, 'asset')
    theta = np.arange(128) * 2*np.pi/128; rings = []
    for row in spec['profile']:
        local = np.column_stack((np.cos(theta)*row['radius_fraction'],
                                 np.sin(theta)*row['radius_fraction'],
                                 np.full(128,row['height_fraction']-.5))) * spec['height']
        rings.append(local @ turn.T + center)
    for i in range(len(rings)-1):
        name = f'fitted_bottle_frustum_{i}'
        ET.SubElement(asset, 'mesh', name=name,
                      vertex=' '.join(format(float(v),'.17g') for v in np.concatenate(rings[i:i+2]).ravel()))
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name,
                      contype='1', conaffinity='1', rgba='.025 .13 .30 1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    data = mujoco.MjData(model)
    values = dict(np.load(inputs[1])); original = values['qpos']; proposed = original.copy()
    objects = np.load(inputs[2]); obj = model.body('demo_object').id
    mocap = int(model.body_mocapid[obj]); wrist = model.body('right_wrist_yaw_link').id
    joints = [j for j in range(model.njnt)
              if model.joint(j).name.startswith(('right_shoulder_', 'right_elbow_', 'right_wrist_'))
              and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    if len(joints) != 7 or mocap < 0 or len(original) != len(objects['position']):
        raise ValueError('Unsupported arm or trajectory coverage')
    qa = model.jnt_qposadr[joints]; errors = []; previous_delta = np.zeros(7)
    targets = []; target_rotations = []
    for frame, seed in enumerate(original):
        data.qpos[:] = seed; data.mocap_pos[mocap] = objects['position'][frame]
        data.mocap_quat[mocap] = objects['quaternion_wxyz'][frame]
        mujoco.mj_kinematics(model,data)
        object_rotation = data.xmat[obj].reshape(3,3).copy()
        wrist_position = data.xpos[wrist].copy(); wrist_rotation = data.xmat[wrist].reshape(3,3).copy()
        local = object_rotation.T @ (wrist_position-data.xpos[obj])
        target = data.xpos[obj] + object_rotation @ (turn @ local + center)
        target_rotation = object_rotation @ turn @ object_rotation.T @ wrist_rotation
        targets.append(target.copy()); target_rotations.append(target_rotation.copy())
        lo = np.maximum(model.jnt_range[joints,0], seed[qa]-.5)
        hi = np.minimum(model.jnt_range[joints,1], seed[qa]+.5)
        def residual(x):
            data.qpos[:] = seed; data.qpos[qa] = x; mujoco.mj_kinematics(model,data)
            rotation_error = Rotation.from_matrix(target_rotation @ data.xmat[wrist].reshape(3,3).T).as_rotvec()
            delta = x-seed[qa]
            return np.r_[(data.xpos[wrist]-target)*1000, rotation_error*100,
                         delta, (delta-previous_delta)*.5]
        fit = least_squares(residual,np.clip(seed[qa]+previous_delta,lo,hi),bounds=(lo,hi),
                            max_nfev=80,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        residual(fit.x); proposed[frame,qa] = fit.x; previous_delta = fit.x-seed[qa]
        errors.append(dict(frame=frame,position_error_m=float(np.linalg.norm(data.xpos[wrist]-target)),
                           orientation_error_rad=float(np.linalg.norm(Rotation.from_matrix(target_rotation @ data.xmat[wrist].reshape(3,3).T).as_rotvec())),
                           solver_success=bool(fit.success),evaluations=fit.nfev))
        if frame % 30 == 0: print(json.dumps(errors[-1]),flush=True)
    # The sequential solution is initialization only. Couple the entire sequence
    # so a redundant IK branch cannot change independently in one frame.
    n = len(original); fps = float(values['fps']); calls = 0
    sparsity = lil_matrix((13*n+7*(n-1)+7*(n-2),7*n),dtype=int)
    for f in range(n): sparsity[13*f:13*(f+1),7*f:7*(f+1)] = 1
    offset = 13*n
    for order in (1,2):
        for f in range(n-order):
            for j in range(7):
                for k in range(order+1): sparsity[offset+7*f+j,7*(f+k)+j] = 1
        offset += 7*(n-order)
    def sequence_residual(flat):
        nonlocal calls
        x = flat.reshape(n,7); delta = x-original[:,qa]; rows = []
        for f in range(n):
            data.qpos[:] = original[f]; data.qpos[qa] = x[f]
            mujoco.mj_kinematics(model,data)
            err = Rotation.from_matrix(target_rotations[f] @ data.xmat[wrist].reshape(3,3).T).as_rotvec()
            rows.append(np.r_[(data.xpos[wrist]-targets[f])*1000,err*100,delta[f]])
        result = np.r_[np.concatenate(rows),
                       (np.diff(delta,axis=0)*10*fps/30).ravel(),
                       (np.diff(delta,n=2,axis=0)*20*(fps/30)**2).ravel()]
        calls += 1
        if calls % 250 == 0: print('SEQUENCE_RESIDUAL',calls,float(result@result),flush=True)
        return result
    lower = np.maximum(model.jnt_range[joints,0],original[:,qa]-.5)
    upper = np.minimum(model.jnt_range[joints,1],original[:,qa]+.5)
    sequence_fit = least_squares(sequence_residual,proposed[:,qa].ravel(),
                                 bounds=(lower.ravel(),upper.ravel()),jac_sparsity=sparsity.tocsr(),
                                 max_nfev=80,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    proposed[:,qa] = sequence_fit.x.reshape(n,7); errors = []
    for f,q in enumerate(proposed):
        data.qpos[:] = q; mujoco.mj_kinematics(model,data)
        errors.append(dict(frame=f,position_error_m=float(np.linalg.norm(data.xpos[wrist]-targets[f])),
                           orientation_error_rad=float(np.linalg.norm(Rotation.from_matrix(target_rotations[f] @ data.xmat[wrist].reshape(3,3).T).as_rotvec()))))
    print('SEQUENCE_FIT',sequence_fit.success,sequence_fit.nfev,sequence_fit.message,flush=True)
    unchanged = np.ones(model.nq,dtype=bool); unchanged[qa] = False
    if not np.array_equal(proposed[:,unchanged],original[:,unchanged]):
        raise ValueError('Unauthorized joint/root modification')
    positions = []
    for frame,q in enumerate(proposed):
        data.qpos[:] = q; data.mocap_pos[mocap] = objects['position'][frame]
        data.mocap_quat[mocap] = objects['quaternion_wxyz'][frame]
        mujoco.mj_kinematics(model,data); positions.append(data.xpos.copy())
    for key in ('foot_contact','orientation_errors_radians','fit_errors_m'):
        if key in values: values['inherited_'+key] = values.pop(key)
    values.update(qpos=proposed,root_translation=proposed[:,:3],root_quaternion_wxyz=proposed[:,3:7],
                  joint_positions=proposed[:,7:],body_positions=np.asarray(positions))
    for p in inputs:
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[str(p.resolve())]:
            raise ValueError('Inputs changed during fitting')
    a.destination.mkdir(parents=True,exist_ok=False)
    for name in ('object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json',
                 'hand_model.json','manual_path_edits.json','environment'):
        if (source/name).exists(): (a.destination/name).symlink_to((source/name).resolve(),target_is_directory=(source/name).is_dir())
    tree.write(a.destination/'scene.xml',encoding='unicode')
    np.savez(a.destination/'g1_motion.npz',**values)
    (a.destination/'bottle_parameters.json').write_text(json.dumps(spec,indent=2))
    fps = float(values['fps'])
    report = dict(candidate_only=True,accepted=False,input_sha256=hashes,
                  output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                  changed_joint_names=[model.joint(j).name for j in joints],frames=len(proposed),
                  object_track_unchanged=True,root_legs_fingers_left_arm_unchanged=True,
                  bottle_center_local_m=center.tolist(),bottle_axis_turn_rad=float(angle),
                  objective='Whole sequence: wrist position*1000, orientation rotvec*100, joint delta; first difference of delta*10*(fps/30), second difference*20*(fps/30)^2; no phase labels',
                  optimizer_success=bool(sequence_fit.success),optimizer_message=str(sequence_fit.message),
                  optimizer_evaluations=sequence_fit.nfev,residual_calls=calls,
                  max_joint_change_rad=float(np.abs(proposed-original).max()),
                  max_arm_speed_rad_s=float(np.abs(np.diff(proposed[:,qa],axis=0)*fps).max()),
                  max_target_position_error_m=max(e['position_error_m'] for e in errors),
                  frame_fits=errors,
                  pending=['Dense full collision and clearance audit','Source-image alignment','Temporal/limit audit',
                           'Parent/candidate synchronized three-panel videos','User review'],
                  limitations=['Rigid grasp transfer ignores changed bottle radius; fingers remain unmodified.',
                               'IK has no collision objective; it is initialization for contact repair.',
                               'Parametric profile uses derived convex frustum meshes; texture display is not integrated yet.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(report,indent=2))
    print('ARM_TRANSFER_CANDIDATE_COMPLETE',flush=True)


if __name__ == '__main__': main()
