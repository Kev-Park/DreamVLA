"""Local hand/wrist correction driven by independent native/room audit failures.

No root, proximal-arm, object, scene or timing changes. Wrist edits are allowed
only around independently audited hand/environment failures, not bottle contacts. Quarter-frame checks enter the
fit, but separate dense audits and full video comparisons remain mandatory.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from demo_box_separation import stable_contacts
from demo_fit_room_proxies import build
from fit_demo_dreamcontrol_hands import kin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','registration','room','native_audit','room_audit','destination'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    paths=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.registration,a.room,a.native_audit,a.room_audit,Path(__file__),
              Path(__file__).with_name('demo_fit_room_proxies.py'),Path(__file__).with_name('demo_box_separation.py')]
    hashes={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
    motion=dict(np.load(paths[1]));q=motion['qpos'];obj=np.load(paths[2]);n=len(q)
    native=mujoco.MjModel.from_xml_path(str(paths[0]))
    names=[native.geom(g).name for g in range(native.ngeom)
           if native.body(int(native.geom_bodyid[g])).name.startswith(('left_hand_','right_hand_'))
           and (native.geom_contype[g] or native.geom_conaffinity[g])]
    model,room=build(paths[0],a.room,a.registration,q,names,native_contacts=True)
    model.opt.ccd_tolerance=1e-10;model.opt.ccd_iterations=200
    model.geom_margin[:]=np.maximum(model.geom_margin,.002)
    model.pair_margin[:]=np.maximum(model.pair_margin,.002)
    d=mujoco.MjData(model);mc=model.body_mocapid[model.body('demo_object').id]
    windows={side:set() for side in ('left','right')}
    wrist_windows={side:set() for side in windows}
    for path in (a.native_audit,a.room_audit):
        report=json.loads(path.read_text())
        assert report['samples']>=4*n-3
        for row in report['worst_pairs'].values():
            if row['depth_m']<=1e-7:continue
            bodies=row.get('bodies',[row.get('body','')])
            for side in windows:
                if any(b.startswith(side+'_hand_') for b in bodies):
                    window=set(range(max(0,row['frame']-5),min(n,row['frame']+7)))
                    windows[side].update(window)
                    if 'demo_object' not in bodies:wrist_windows[side].update(window)
    assert any(windows.values()),'No finger failures in supplied audits'
    result=q.copy();records=[];started=time.monotonic()
    for side,frames in windows.items():
        if not frames:continue
        geoms=[g for g in range(model.ngeom) if model.body(int(model.geom_bodyid[g])).name.startswith((side+'_hand_',side+'_wrist_'))
               and (model.geom_contype[g] or model.geom_conaffinity[g])]
        for sweep in range(4):
            order=sorted(frames,reverse=bool(sweep%2))
            for f in order:
                prefixes=(side+'_hand_',side+'_wrist_') if f in wrist_windows[side] else (side+'_hand_',)
                joints=[j for j in range(model.njnt) if model.joint(j).name.startswith(prefixes) and model.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
                qa=model.jnt_qposadr[joints]
                limits=np.radians([3 if model.joint(j).name.startswith(side+'_wrist_') else 10 for j in joints])
                neighbors=[i for i in (f-1,f+1) if 0<=i<n]
                lower=np.maximum(model.jnt_range[joints,0]-q[f,qa],-limits)
                upper=np.minimum(model.jnt_range[joints,1]-q[f,qa],limits)
                for nb in neighbors:
                    offset=result[nb,qa]-q[nb,qa]
                    lower=np.maximum(lower,offset-np.radians(.75))
                    upper=np.minimum(upper,offset+np.radians(.75))
                assert np.all(lower<upper)
                def residual(x):
                    current=result[f].copy();current[qa]=q[f,qa]+x
                    samples=[(current,obj['position'][f],obj['quaternion_wxyz'][f])]
                    for nb in neighbors:
                        velocity=np.zeros(model.nv)
                        mujoco.mj_differentiatePos(model,velocity,1.,current,result[nb])
                        r=obj['quaternion_wxyz'][f];s=obj['quaternion_wxyz'][nb]
                        if r@s<0:s=-s
                        for t in (.25,.5,.75):
                            pose=current.copy();mujoco.mj_integratePos(model,pose,velocity,t)
                            quat=(1-t)*r+t*s;quat=quat/np.linalg.norm(quat)
                            samples.append((pose,(1-t)*obj['position'][f]+t*obj['position'][nb],quat))
                    penalties=[]
                    for pose,pos,quat in samples:
                        d.qpos[:]=pose;d.mocap_pos[mc]=pos;d.mocap_quat[mc]=quat;kin(model,d)
                        depths={g:0. for g in geoms}
                        for c in stable_contacts(model,d):
                            for g in (int(c.geom1),int(c.geom2)):
                                if g in depths:depths[g]=max(depths[g],.00002-float(c.dist))
                        penalties.extend(v*1000 for v in depths.values())
                    return np.r_[penalties,x*.01,
                                 np.concatenate([(x-(result[nb,qa]-q[nb,qa]))*.02 for nb in neighbors])]
                padding=np.minimum(1e-10,(upper-lower)*.1)
                initial=np.clip(result[f,qa]-q[f,qa],lower+padding,upper-padding)
                free=(upper-lower)>1e-8
                initial[~free]=(lower[~free]+upper[~free])*.5
                before=residual(initial)
                if max(before[:len(geoms)*(1+3*len(neighbors))],default=0)<1e-5:continue
                def jacobian(x):
                    columns=[]
                    for j in range(len(x)):
                        left=x.copy();right=x.copy()
                        left[j]=max(lower[j],x[j]-1e-4);right[j]=min(upper[j],x[j]+1e-4)
                        columns.append((residual(right)-residual(left))/(right[j]-left[j]))
                    return np.column_stack(columns)
                if not np.any(free):continue
                def expand(x):
                    value=initial.copy();value[free]=x;return value
                fit=least_squares(lambda x:residual(expand(x)),initial[free],
                                  jac=lambda x:jacobian(expand(x))[:,free],
                                  bounds=(lower[free],upper[free]),max_nfev=50,
                                  ftol=1e-10,xtol=1e-9,gtol=1e-9)
                proposal=expand(fit.x);after=residual(proposal)
                if after@after<before@before:result[f,qa]=q[f,qa]+proposal
                records.append(dict(side=side,sweep=sweep,frame=f,solver_success=bool(fit.success),
                                    residual_before=float(max(before)),residual_after=float(max(after))))
            print(json.dumps(dict(side=side,sweep=sweep,elapsed_seconds=time.monotonic()-started,
                                  max_offset_deg=float(np.degrees(abs(result-q)).max()),latest=records[-1:])),flush=True)
    assert np.array_equal(q[:,:7],result[:,:7])
    for path,digest in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    a.destination.mkdir(parents=True,exist_ok=False)
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json',
                 'retarget_receipt.json','hand_model.json','environment','bottle_parameters.json','contact_targets.json'):
        item=a.source/name
        if item.exists():(a.destination/name).symlink_to(item.resolve(),target_is_directory=item.is_dir())
    motion.update(qpos=result,joint_positions=result[:,7:]);motion.pop('body_positions',None)
    np.savez(a.destination/'g1_motion.npz',**motion)
    receipt=dict(candidate_only=True,accepted=False,input_sha256=hashes,source=str(a.source.resolve()),
                 source_parent_rejected=True,reason='Quarter-frame hand intersections in independent audits',
                 modified_frames_by_hand={k:sorted(v) for k,v in windows.items()},
                 object_scene_camera_root_proximal_arms_and_timing_unchanged=True,
                 wrist_edit_frames_by_hand={k:sorted(v) for k,v in wrist_windows.items()},frame_solver_reports=records,
                 max_offset_deg=float(np.degrees(abs(result-q)).max()),
                 max_joint_step_deg=float(np.degrees(abs(np.diff(result[:,7:],axis=0))).max()),
                 output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                 limitations=['Full independent dense audits and parent/candidate video review pending.',
                              'No dynamic feasibility or grasp success claim.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(complete=True,accepted=False)),flush=True)


if __name__=='__main__':main()
