"""Default G1 kinematic refinement. All inputs come from the capture, never an IK trial."""
import json
from pathlib import Path
import subprocess

import numpy as np

from .spec import digest
from .source_view import compare


FILES = ('scene', 'registration', 'replay', 'video', 'holosoma', 'human_view', 'object', 'association')


def resolve(path):
    path = path.expanduser().resolve()
    spec = json.loads(path.read_text())
    if set(spec) != {'name','schema_version','clip','hands',*FILES} or spec['schema_version'] != 2:
        raise ValueError('Expected the version 2 capture specification')
    if spec['hands'] not in (['right'], ['left','right']):
        raise ValueError('Supported interactions are right-hand bottle and two-hand crate')
    if not all(isinstance(spec[k],str) and spec[k].strip() for k in ('name','clip',*FILES)):
        raise ValueError('Missing capture name or path')
    for k in FILES:
        spec[k] = (path.parent / Path(spec[k]).expanduser()).resolve(strict=True)
        if (k == 'scene') != spec[k].is_dir():
            raise ValueError('Expected scene directory and individual evidence files')
    return spec


def validate(s):
    import mujoco as mj
    from fractions import Fraction
    assoc = json.loads(s['association'].read_text())
    registration = json.loads(s['registration'].read_text())
    receipt = json.loads((s['scene']/'collision_scene_receipt.json').read_text())
    replay = json.loads(s['replay'].read_text())
    for doc in (assoc, registration, replay, receipt):
        if doc.get('clip',s['clip']) != s['clip']:
            raise ValueError('Clip ID mismatch')
    for k in ('intrinsics','position','camera_to_world_rotation'):
        np.testing.assert_allclose(assoc['camera'][k],registration['camera'][k])
    np.testing.assert_allclose(replay['camera']['intrinsics'],registration['camera']['intrinsics'])
    model = mj.MjModel.from_xml_path(str(s['scene']/'scene.xml'))
    probe = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,nb_frames,r_frame_rate','-of','json',str(s['video'])])
    stream, = json.loads(probe)['streams']
    n = int(stream['nb_frames'])
    if Fraction(stream['r_frame_rate']) != 30 or n < 5:
        raise ValueError('Expected 30 Hz source video')
    if [f['frame'] for f in assoc['frames']] != list(range(n)):
        raise ValueError('Association frame IDs differ from source video')
    onset = assoc['summary']['onset']
    if not isinstance(onset,int) or not 0 <= onset < n:
        raise ValueError('Missing observed motion onset')
    with np.load(s['object']) as obj, np.load(s['holosoma']) as g, np.load(s['human_view']) as view:
        q, pos, quat = g['qpos'], obj['position'], obj['quaternion_wxyz']
        if q.shape != (n,model.nq) or pos.shape != (n,3) or quat.shape != (n,4):
            raise ValueError('Mismatched robot, video or object dimensions')
        if not np.isclose(float(g['fps'].item()),30) or view['camera_joints'].shape[0] != n:
            raise ValueError('Mismatched JOSH or Holosoma timeline')
        if list(g['joint_names'][1:]) != [model.joint(j).name for j in range(1,model.njnt)]:
            raise ValueError('Holosoma joint order differs from the scene')
        if not all(np.isfinite(z).all() for z in (q,pos,quat,view['camera_joints'],view['K'])):
            raise ValueError('Nonfinite motion')
        np.testing.assert_allclose(obj['time'],np.arange(n)/30.,atol=1e-5)
        for rot in (quat,q[:,3:7]):
            np.testing.assert_allclose(np.linalg.norm(rot,axis=1),1.,atol=1e-5)
        if not np.allclose(abs(quat @ quat[0]),1.,atol=1e-5):
            raise ValueError('Moving orientations require object-local reach targets')
        if not moving_frames(pos)[onset:].any():
            raise ValueError('No motion following onset')
    return dict(passed=True,frames=n,onset=onset,width=stream['width'],height=stream['height'])


def moving_frames(pos):
    return np.linalg.norm(np.gradient(pos,axis=0)*30,axis=1) > .05


def execute(path, output, mode):
    spec = resolve(path)
    spec.update(mode=mode,preflight=validate(spec),specification=path)
    (output/'resolved_spec.json').write_text(json.dumps(spec,indent=2,default=str))
    if mode == 'preflight':
        report = dict(stage=mode,preflight=spec['preflight'],status='complete',accepted=False,
                      next_action='Review registration and observed hands before solving')
        (output/'report.json').write_text(json.dumps(report,indent=2))
    else:
        from review_world_motion import run
        run(spec['clip'],output,spec)
    return 0


def refine(inputs,dest,meta,save,review,parent,m,d,set_pose,kinds,R,local,names,gap,support,track,camera):
    from locality_ik import LocalityIK
    here = Path(__file__).resolve()
    for path in [inputs['specification'],here,here.with_name('source_view.py')] + [
            here.parents[1]/name for name in ('window_contact_ik.py','project_contact_path.py',
            'polish_contact_path.py','recover_projected_contacts.py','locality_ik.py')]:
        meta['input_sha256'][str(path)] = digest(path)
    pre = inputs['preflight']
    meta.update(schema_version=2, name=inputs['name'],stage=inputs['mode'],preflight=pre,
                status='running',method='Hierarchical window IK',executable=False,complete=False,
                hands=inputs['hands'],parent='Grounded Holosoma with unchanged joints and XY')
    save()
    solver = LocalityIK(m,d,set_pose,kinds,R,local,parent,names)
    solver.support_geoms = support
    args = gap,track[:,:3],inputs['hands'],pre['onset']
    arm = solver.arm_trial(*args)
    solver.logs.clear()
    (dest/'arm_trial.json').write_text(json.dumps(arm,indent=2,allow_nan=False))
    print('ARM_TRIAL',arm['allow_translation'],flush=True)
    x,log = solver.run_local(*args)
    x,log = solver.reconcile(x,*args,log)
    x,log = solver.finish(x,*args,log)
    np.testing.assert_allclose(x[:,3:7],parent[:,3:7],atol=1e-9)
    delta = x[:,:2]-parent[:,:2]
    np.testing.assert_allclose(delta-delta[0],0.,atol=1e-9)
    if not arm['allow_translation']:
        np.testing.assert_allclose(delta,0.,atol=1e-9)
    log['comparison'] = solver.compare(x,camera)
    audit = compare(m,inputs['human_view'],camera,parent,x,pre['width'],pre['height'])
    (dest/'repair.json').write_text(json.dumps(log,indent=2,allow_nan=False))
    ids = np.where(m.jnt_limited)[0]
    lo,hi = m.jnt_range[ids].T
    angles = x[:,m.jnt_qposadr[ids]]
    moving = moving_frames(track[:,:3])
    distances = np.array([log['contact_recovery'][s]['candidate_gap_m'] for s in inputs['hands']])
    missing = moving & (distances.max(axis=0) > .01)
    meta['metrics'] = dict(nearby_hand_missing_frames=np.flatnonzero(missing).tolist(),
        moving_frames=int(moving.sum()),support_range_m=log['support_range_m'],
        maximum_penetration_m=log['final_240hz']['peak_m'],root_xy_m=delta[0].tolist(),
        maximum_joint_limit_violation_rad=float(max(0,(angles-hi).max(),(lo-angles).max())))
    if inputs['mode'] == 'refine':
        review('grounded',parent)
        review('refined',x)
        # Keep the legacy source audit interface for the articulated grasp CLI.
        paths = [dest / f for f in ('grounded.npz', 'refined.npz', 'object_world.npz',
                                    'arm_trial.json', 'repair.json')]
        paths += [inputs['human_view'], inputs['scene']/'scene.xml', inputs['registration']]
        audit.update(clip=inputs['clip'], input_sha256={str(p):digest(p) for p in paths})
    (dest/'source_view.json').write_text(json.dumps(audit,allow_nan=False))
    for filename,expected in meta['input_sha256'].items():
        if digest(filename) != expected:
            raise ValueError('Input changed during refinement: '+filename)
    meta.update(complete=True,status='complete',next_action=(
        'Numerical check only. No motion exported.' if inputs['mode']=='verify' else
        'Review collision, continuity, contact, source and paired videos. No dynamics certification.'))
    save()
