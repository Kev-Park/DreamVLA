"""Numeric integrity and provenance audit, not a behavior or success judgment."""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--version',type=int,default=3)
    args=parser.parse_args(); base=Path.home()/'kevin/eval_videos'
    root=base/f'demo_reconstruction_v{args.version}'
    status=json.loads((root/'environment_controller.json').read_text())
    assert status.get('complete'),status
    appearance=root/'appearance_revision.json'
    if appearance.exists():
        assert json.loads(appearance.read_text()).get('complete'),'Appearance correction is incomplete'
    results=[]
    for number in range(1,7):
        folder=root/f'clip{number:02d}'
        model=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
        q=np.load(folder/'g1_motion.npz')['qpos']
        human=np.load(folder/'human_parameters.npz')['global_joints_smpl24']
        assert np.isfinite(q).all() and np.isfinite(human).all()
        assert q.shape==(len(human),model.nq)
        quaternion_error=float(np.max(np.abs(np.linalg.norm(q[:,3:7],axis=-1)-1)))
        assert quaternion_error<1e-5
        violations=0
        for joint in range(1,model.njnt):
            if model.jnt_limited[joint]:
                values=q[:,model.jnt_qposadr[joint]]; low,high=model.jnt_range[joint]
                violations+=int(((values<low-1e-6)|(values>high+1e-6)).sum())
        assert violations==0
        video=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,width,height,r_frame_rate','-of','json',str(folder/'comparison.mp4')],text=True))['streams'][0]
        assert int(video['nb_frames'])==len(q)
        entry=dict(clip=number,frames=len(q),joint_limit_violations=violations,quaternion_error=quaternion_error,video=video,
                   current_ankle_height_range_cm=(np.ptp(human[:,[7,8],1],axis=0)*100).tolist(),
                   image_fit=json.loads((folder/'human_receipt.json').read_text()),
                   environment=json.loads((folder/'environment/parameters.json').read_text())['provenance'])
        previous=base/f'demo_reconstruction_v2/clip{number:02d}/human_parameters.npz'
        if previous.exists():
            j=np.load(previous)['global_joints_smpl24']
            entry['unconstrained_ankle_height_range_cm']=(np.ptp(j[:,[7,8],1],axis=0)*100).tolist()
        results.append(entry)
    report=dict(complete=True,frames=sum(x['frames'] for x in results),clips=results,
                interpretation='integrity and detector/contact diagnostics only; user must review motion and appearance',
                scope='estimated complete room envelope and visible major objects; not calibrated photorealistic reconstruction')
    (root/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__': main()
