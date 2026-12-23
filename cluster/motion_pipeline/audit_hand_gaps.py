"""Read-only diagnostics for comparing contact evidence before and after retargeting.

Reconstruct JOSH hands in each depth keyframe's own camera. These distances
are to *visible depth samples*, never a full-surface clearance certificate.
G1 distances instead use all collision parts of the independent object track.
The two measurements must not be subtracted to estimate retargeting error.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .kinematic import moving_frames
from .spec import digest


def read(path):
    return json.loads(path.read_text())


def human(source, view, calibration, moving, sides, model_dir):
    import torch
    from smplx import SMPL
    from smplx.lbs import vertices2joints
    from scipy.spatial import cKDTree

    model = SMPL(model_path=str(model_dir))
    owner = model.lbs_weights.argmax(dim=1).numpy()
    hand_ids = {s:np.flatnonzero(np.isin(owner, [20+j, 22+j]))
                for j,s in enumerate(('left','right')) if s in sides}
    assert all(len(ids) > 50 for ids in hand_ids.values())
    doc = read(calibration/'association.json')
    pts = np.load(calibration/'depth_inliers.npy')
    assert doc['point_columns'][2] == 'JOSH_optical_depth'
    results = []
    validation = read(source/'numeric_validation.json')
    assert validation['passed'] and validation['frames'] == len(moving)
    with np.load(view) as data:
        K = data['K']
        expected = data['camera_joints']
    for k,ch in enumerate(validation['chunks']):
        full, = [t for t in ch['tracks'] if t['frames'] == list(range(ch['start'],ch['start']+ch['frames']))]
        frames = [i for i in full['frames'] if doc['frames'][i].get('chunk') == k
                  and doc['frames'][i]['depth_inliers'] and i >= ch['start']+int(k>0)]
        if not frames:
            continue
        # Only use local JOSH inference exports that passed full-track validation.
        data = np.load(source/ch['directory']/full['file'], allow_pickle=True).item()
        idx = np.array(frames)-ch['start']
        as_tensor = lambda key: torch.as_tensor(data[key][idx],dtype=torch.float32)
        with torch.no_grad():
            pose = as_tensor('pred_rotmat')
            v = model(body_pose=pose[:,1:], global_orient=pose[:,[0]],
                      betas=as_tensor('pred_shape'), transl=as_tensor('pred_trans').reshape(-1,3),
                      pose2rot=False).vertices
            joints = vertices2joints(model.J_regressor,v).numpy()[:,:22]
            np.testing.assert_allclose(joints,expected[frames],atol=2e-5)
            v = v.numpy()
        for row,i in enumerate(frames):
            cloud = pts[pts[:,0] == i]
            assert len(cloud) == doc['frames'][i]['depth_inliers']
            # Original camera intrinsics, unscaled JOSH optical depth.
            xyz = np.c_[cloud[:,1:3],np.ones(len(cloud))] @ np.linalg.inv(K[i]).T * cloud[:,3:4]
            tree = cKDTree(xyz)
            hands = {}
            for s,ids in hand_ids.items():
                hand = v[row,ids]
                closest = float(tree.query(hand)[0].min())
                dz = float(max(0, xyz[:,2].min()-hand[:,2].max(), hand[:,2].min()-xyz[:,2].max()))
                hands[s] = dict(nearest_visible_m=closest, depth_interval_separation_m=dz)
            results.append(dict(frame=i, moving=bool(moving[i]), visible_points=len(cloud), hands=hands))
    return dict(scope='SMPL hand vertices to visible JOSH object samples. Occluded surfaces unavailable.',
                frames=results, hand_vertices={s:len(ids) for s,ids in hand_ids.items()})


def robot(candidate, report, scene, object_world, raw, parent, moving, sides):
    import mujoco as mj
    from scipy.spatial.transform import Rotation

    def transform(q,R,t):
        out = q.copy().astype(float)
        out[:,:3] = q[:,:3] @ R.T + t
        out[:,3:7] = (Rotation.from_matrix(R)*Rotation.from_quat(q[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
        return out

    def rt(spec):
        return np.array(spec['rotation']), np.array(spec['translation'])

    replay, = [Path(k) for k in report['input_sha256'] if k.endswith('/replay_receipt.json')]
    assert digest(replay) == report['input_sha256'][str(replay)]
    R,t = rt(read(replay)['rigid_transform'])
    model = mj.MjModel.from_xml_path(str(scene))
    d = mj.MjData(model)
    with np.load(object_world) as f:
        obj = transform(np.c_[f['position'],f['quaternion_wxyz']],R.T,-R.T@t)
    def motion(path):
        with np.load(path) as f:
            assert list(f['joint_names'][1:]) == [model.joint(i).name for i in range(1,model.njnt)]
            return f['qpos']
    q = dict(registered=transform(motion(raw),*rt(report['robot_transform'])),
             grounded=motion(parent), refined=motion(candidate/'refined.npz'))
    np.testing.assert_allclose(q['registered'][:,7:],q['grounded'][:,7:],atol=1e-6)
    hand = {s:{} for s in sides}
    parts = []
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        body = model.body(model.geom_bodyid[g]).name
        if body == 'demo_object':
            parts.append(g)
        for s in sides:
            if body.startswith(s+'_') and ('hand' in body or 'wrist_yaw' in body):
                group = next((digit for digit in ('thumb','index','middle') if digit in body),'other')
                hand[s].setdefault(group,[]).append(g)
    assert parts and all({'thumb','index','middle'} <= groups.keys() for groups in hand.values())
    reference = read(candidate/'repair.json')['contact_recovery']
    result = {}
    for label,world in q.items():
        rows = []
        for i,row in enumerate(transform(world,R.T,-R.T@t)):
            if not moving[i]:
                continue
            d.qpos[:] = row
            d.mocap_pos[0], d.mocap_quat[0] = obj[i,:3],obj[i,3:]
            mj.mj_fwdPosition(model,d)
            gaps = {s:{group:min(float(mj.mj_geomDistance(model,d,a,b,1.,None)) for a in ids for b in parts)
                       for group,ids in hand[s].items()} for s in sides}
            rows.append(dict(frame=i,hands=gaps))
        if label != 'registered':
            key = 'reference_gap_m' if label == 'grounded' else 'candidate_gap_m'
            for s in sides:
                np.testing.assert_allclose([min(v['hands'][s].values()) for v in rows],
                                           np.asarray(reference[s][key])[moving],atol=1e-5)
        result[label] = rows
    return dict(scope='G1 signed minimum per digit and remaining hand/wrist against calibrated collision parts.',
                stages=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('human','robot'))
    parser.add_argument('source_audits', type=Path)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--josh', type=Path)
    parser.add_argument('--smpl', type=Path)
    a = parser.parse_args()
    if a.mode == 'human' and (a.josh is None or a.smpl is None):
        parser.error('human mode requires --josh and --smpl')
    a.output.mkdir(parents=True,exist_ok=False)
    audits = sorted(a.source_audits.glob('clip*.json'))
    if not audits:
        raise ValueError('No source-view evidence')
    for path in audits:
        audit = read(path)
        clip = audit['clip']
        files = [Path(key) for key in audit['input_sha256']]
        for file in files:
            assert digest(file) == audit['input_sha256'][str(file)]
        view, = [p for p in files if p.name == 'view_inputs.npz']
        scene, = [p for p in files if p.name == 'scene.xml']
        candidate_file, = [p for p in files if p.name == 'refined.npz' and (p.parent/'repair.json').exists()]
        candidate = candidate_file.parent
        report = read(candidate/'report.json')
        parent = Path(report['parent'])/'refined.npz'
        assert parent in files and report['clip'] == clip
        raw, = [Path(k) for k in report['input_sha256'] if k.endswith('/dreamcontrol_motion.npz')]
        assert digest(raw) == report['input_sha256'][str(raw)]
        sides = [s for s,row in read(candidate/'repair.json')['contact_recovery'].items() if row['task_hand']]
        obj = candidate/'object_world.npz'
        calibration = a.calibration/clip
        with np.load(obj) as o, np.load(calibration/'object_world.npz') as c:
            for key in ('position','quaternion_wxyz','time'):
                np.testing.assert_array_equal(o[key],c[key])
            moving = moving_frames(o['position'])
        if a.mode == 'robot':
            result = robot(candidate,report,scene,obj,raw,parent,moving,sides)
        else:
            result = human(a.josh/clip,view,calibration,moving,sides,a.smpl)
        result.update(clip=clip,active=sides,moving_count=int(moving.sum()),inputs=audit['input_sha256'],
                      object_sha256=digest(obj),audit_sha256=digest(Path(__file__)))
        (a.output/path.name).write_text(json.dumps(result,allow_nan=False))
        print(clip,a.mode,'checked',flush=True)


if __name__ == '__main__':
    main()
