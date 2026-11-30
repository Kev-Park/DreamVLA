"""Bounded collision-driven repair of isolated G1 frames, without action phases.

Only accept a candidate with less penetration; record every changed frame.
Candidates preserve pose or interpolate a short interval between clear neighbors.
"""
import json
from pathlib import Path
import mujoco
import numpy as np
from refine_demo_scene_v4 import contacts
from retarget_demo_g1 import MAP

ROOT=Path.home()/'kevin/eval_videos/demo_reconstruction_v9'


def main():
    for clip in range(1,7):
        folder=ROOT/f'clip{clip:02d}';source=dict(np.load(folder/'g1_motion.npz'));q=source['qpos'].copy()
        objects=np.load(folder/'object_motion.npz');model=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));data=mujoco.MjData(model)
        def error(frame,pose):
            data.qpos[:]=pose;data.mocap_pos[0]=objects['position'][frame];data.mocap_quat[0]=objects['quaternion_wxyz'][frame]
            return max([-c.dist for c in contacts(model,data)],default=0.)
        depths=np.array([error(i,p) for i,p in enumerate(q)]);changes=[]
        for frame in np.flatnonzero(depths>0):
            original=q[frame].copy();candidates=[('unchanged',original)]
            for distance in [.002,.005,.01,.02,.04]:
                for axis in range(3):
                    for sign in [-1,1]:
                        p=original.copy();p[axis]+=sign*distance;candidates.append(('root_clearance',p))
            left=next((i for i in range(frame-1,max(-1,frame-6),-1) if depths[i]==0),None)
            right=next((i for i in range(frame+1,min(len(q),frame+6)) if depths[i]==0),None)
            if left is not None and right is not None:
                delta=np.zeros(model.nv);mujoco.mj_differentiatePos(model,delta,1.,q[left],q[right])
                p=q[left].copy();mujoco.mj_integratePos(model,p,delta,(frame-left)/(right-left));candidates.append(('short_clear_neighbor_interpolation',p))
            scores=[]
            for name,p in candidates:
                penetration=error(frame,p);delta=np.zeros(model.nv);mujoco.mj_differentiatePos(model,delta,1.,original,p)
                scores.append((penetration, float(np.linalg.norm(delta)),name,p))
            best=min(scores,key=lambda x:(x[0]>0,x[0] if x[0]>0 else 0,x[1]))
            if best[0]<depths[frame]:
                q[frame]=best[3];changes.append(dict(frame=int(frame),method=best[2],before_m=float(depths[frame]),after_m=float(best[0]),tangent_change_norm=best[1]))
        bodies=[];after=[]
        for i,p in enumerate(q):after.append(error(i,p));bodies.append(data.xpos.copy())
        source.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.asarray(bodies))
        ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name) for _,name,_ in MAP]
        source['fit_errors_m']=np.linalg.norm(source['target_joints_zup'][:,[i for i,_,_ in MAP]]-source['body_positions'][:,ids],axis=-1)
        # Preserve the pre-repair parametric candidate for an exact comparison.
        original_path=folder/'g1_motion_before_outlier_repair.npz'
        if original_path.exists():raise RuntimeError('Refusing to replace repair provenance')
        np.savez(original_path,**dict(np.load(folder/'g1_motion.npz')))
        np.savez(folder/'g1_motion.npz',**source)
        report=dict(complete=True,changes=changes,remaining_frames=int(np.count_nonzero(after)),max_remaining_m=float(max(after)),review_required=True,
            limitations=['Bounded per-frame repair may change velocities; not continuous collision or dynamic validation'])
        (folder/'contact_outlier_repair.json').write_text(json.dumps(report,indent=2))
        print('REPAIR',clip,'changed',len(changes),'remaining',report['remaining_frames'],flush=True)


if __name__=='__main__':main()
