"""Test source-box agreement versus room clearance along camera-depth samples."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin, belongs
from prepare_demo_crate_placement import object_scene_distances


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'registration', 'tracking', 'output'):
        p.add_argument(name, type=Path)
    # All source frames are included; no task-phase labels.
    a = p.parse_args()
    paths = [a.source/n for n in ('scene.xml', 'g1_motion.npz', 'object_motion.npz')]
    paths += [a.registration, a.tracking, Path(__file__)]
    hashes = {str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    m = mujoco.MjModel.from_xml_path(str(paths[0])); d = mujoco.MjData(m); m.opt.disableflags = 0
    q = np.load(paths[1])['qpos']; objects = np.load(paths[2])
    registration = json.loads(a.registration.read_text()); track = json.loads(a.tracking.read_text())
    k = np.asarray(registration['camera']['intrinsics'])
    rc = np.asarray(registration['camera']['camera_to_world_rotation']).T @ np.asarray(registration['rigid_transform']['rotation'])
    tc = np.asarray(registration['camera']['camera_to_world_rotation']).T @ (np.asarray(registration['rigid_transform']['translation'])-np.asarray(registration['camera']['position']))
    oid = m.body('demo_object').id; mc = m.body_mocapid[oid]; pelvis = m.body('pelvis').id
    og = np.flatnonzero(m.geom_bodyid == oid)
    sg = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] != oid and not belongs(m, int(m.geom_bodyid[g]), pelvis) and m.geom_contype[g]], dtype=int)
    corners = np.array(list(itertools.product((-1., 1.), repeat=3))); vertices = []
    for g in og:
        if m.geom_group[g] > 2 or m.geom_rgba[g, 3] <= 0: continue
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX, 'This diagnostic expects the box-built crate'
        r = Rotation.from_quat(m.geom_quat[g][[1, 2, 3, 0]]).as_matrix()
        vertices.append((corners*m.geom_size[g])@r.T+m.geom_pos[g])
    local = np.concatenate(vertices); results = []
    for frame in range(len(q)):
        rotation = Rotation.from_quat(objects['quaternion_wxyz'][frame][[1, 2, 3, 0]]).as_matrix()
        offsets = local@rotation.T@rc.T; box = np.asarray(track['boxes_xywh'][frame]); center = box[:2]+box[2:]/2
        def bounds(xy, depth):
            camera = offsets+np.r_[xy, depth]
            pixel = camera@k.T; pixel = pixel[:, :2]/pixel[:, 2:]
            return np.r_[pixel.min(0), pixel.max(0)]
        trials = []
        for depth in np.linspace(.6, 6., 109):
            if depth+offsets[:, 2].min() <= .1: continue
            ray = np.linalg.solve(k, np.r_[center, 1.])*depth
            def residual(xy):
                b = bounds(xy, depth); return (b[:2]+b[2:])/2-center
            fit = least_squares(residual, ray[:2], max_nfev=30, ftol=1e-10, xtol=1e-10, gtol=1e-10)
            projected = bounds(fit.x, depth); position = rc.T@(np.r_[fit.x, depth]-tc)
            d.qpos[:] = q[frame]; d.mocap_pos[mc] = position; d.mocap_quat[mc] = objects['quaternion_wxyz'][frame]; kin(m, d)
            gap, pair = object_scene_distances(m, d, og, sg)
            trials.append(dict(depth_m=float(depth), position_m=position.tolist(),
                center_error_px=float(np.linalg.norm(residual(fit.x))),
                bounds_rmse_px=float(np.sqrt(np.mean((projected-np.r_[box[:2], box[:2]+box[2:]])**2))),
                projected_bounds=projected.tolist(), penetration_m=max(0., -gap),
                pair=[m.geom(g).name for g in pair] if pair else None))
        clear = [t for t in trials if t['penetration_m'] <= 1e-8]
        row = dict(frame=frame, trials=trials, best_unconstrained=min(trials, key=lambda t:t['bounds_rmse_px']),
                   best_clear=min(clear, key=lambda t:t['bounds_rmse_px']) if clear else None)
        results.append(row)
        if frame%20==0: print(json.dumps(dict(frame=frame,frames=len(q),clear_candidates=len(clear))),flush=True)
    # Choose a smooth route through the collision-free sampled positions.
    sets=[[t for t in row['trials'] if t['penetration_m']<=1e-8] for row in results]
    assert all(sets), 'At least one frame has no clear depth sample'
    positions=[np.asarray([t['position_m'] for t in group]) for group in sets]
    costs=[np.asarray([t['bounds_rmse_px']**2 for t in group]) for group in sets]
    score=costs[0].copy();back=[]
    for frame in range(1,len(sets)):
        transition=1e4*np.sum((positions[frame][:,None,:]-positions[frame-1][None,:,:])**2,axis=2)
        total=transition+score[None,:];indices=np.argmin(total,axis=1)
        score=costs[frame]+total[np.arange(len(indices)),indices];back.append(indices)
    chosen=[int(np.argmin(score))]
    for indices in reversed(back):chosen.append(int(indices[chosen[-1]]))
    chosen.reverse();seed=np.asarray([positions[f][i] for f,i in enumerate(chosen)])
    np.savez(a.output.with_suffix('.npz'),position=seed,quaternion_wxyz=objects['quaternion_wxyz'])
    selected=[sets[f][i] for f,i in enumerate(chosen)]
    for row in results:row.pop('trials')
    report = dict(complete=True, accepted_trajectory=False, internal_seed_only=True,
                  seed_sha256=hashlib.sha256(a.output.with_suffix('.npz').read_bytes()).hexdigest(),
                  selected=selected,max_step_m=float(np.linalg.norm(np.diff(seed,axis=0),axis=1).max()),
                  input_sha256=hashes, results=results,
                  limitations=['All-frame discrete depth search with first-order smoothness. Interpolated collision clearance and robot coupling remain unchecked.',
                               'Optical-flow boxes are uncertain and not silhouettes. Geometry/orientation unchanged.'])
    a.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
