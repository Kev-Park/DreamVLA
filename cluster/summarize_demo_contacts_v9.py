"""Numerical comparison only; no automatic judgment of motion/task success."""
import json
from pathlib import Path
import mujoco
import numpy as np

ROOT=Path.home()/'kevin/eval_videos'


def main():
    rows=[]
    for clip in range(1,7):
        folder=ROOT/f'demo_reconstruction_v9/clip{clip:02d}'
        fit=json.loads((folder/'contact_fit.json').read_text())
        audit=json.loads((folder.parent/'collision_review'/f'clip{clip:02d}.json').read_text())
        model=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
        motion=dict(np.load(folder/'g1_motion.npz'))
        assert motion['body_positions'].shape[1]==model.nbody
        motion['body_names']=np.array([mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or 'world' for i in range(model.nbody)])
        np.savez(folder/'g1_motion.npz',**motion)
        metadata=json.loads((folder/'retarget_receipt.json').read_text())
        metadata['mean_fit_cm']=float(motion['fit_errors_m'].mean()*100)
        metadata['fit_diagnostics_stage']='after bounded outlier repair'
        (folder/'retarget_receipt.json').write_text(json.dumps(metadata,indent=2))
        metrics={}
        for version in [8,9]:
            p=ROOT/f'demo_reconstruction_v{version}/clip{clip:02d}'
            m=np.load(p/'g1_motion.npz');names=list(m['body_names'])
            wrists=m['body_positions'][:,[names.index('left_wrist_yaw_link'),names.index('right_wrist_yaw_link')]]
            metrics[f'v{version}']=dict(right_wrist_min_z_m=float(wrists[:,1,2].min()),
                root_min_z_m=float(m['qpos'][:,2].min()),
                p95_joint_frame_change_radians=float(np.percentile(np.abs(np.diff(m['qpos'][:,7:],axis=0)),95)),
                max_joint_frame_change_radians=float(np.max(np.abs(np.diff(m['qpos'][:,7:],axis=0)))))
        rows.append(dict(clip=clip,frames=fit['frames'],phase_labels=False,
            fitting_contact_distance_m=fit['human_history'][-1]['contact_m'],
            contact_metric_note='Last logged optimization residual to the clearance-offset object surface; not a measured grasp-quality score',
            robot_mean_target_error_cm=float(motion['fit_errors_m'].mean()*100),
            robot_and_object=audit['robot_and_object'],human=audit['human'],metrics=metrics,
            depth_correction=json.loads((folder/'object_depth_clearance.json').read_text())))
    report=dict(complete=True,clips=rows,review_required=True,
        method='Continuous proximity/motion evidence, geometric contact constraints and pose priors; no grasp/release phase schedule',
        source_revision='v8',room_geometry_and_appearance='shared unchanged v8 assets',
        limitations=['Stored-pose collision audit only, using configured geometry and human capsules',
                     'Occluded object depth and upright orientation remain inferred',
                     'Numerical fitting improvements do not establish behavioral fidelity or dynamic feasibility'])
    (ROOT/'demo_reconstruction_v9/contact_comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps([dict(clip=r['clip'],robot_collision_frames=r['robot_and_object']['frames_with_penetration'],human_collision_frames=r['human']['frames_with_penetration']) for r in rows]))


if __name__=='__main__':main()
