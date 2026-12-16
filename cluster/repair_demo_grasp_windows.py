"""Fit bounded wrist/finger corrections while retaining observed opposing contact.

Shared correction amplitudes move neighboring samples together, avoiding the
locked neighbor bounds of a per-frame coordinate sweep. No phase objectives.
Root, proximal arms, scene, object path and timestamps are immutable.
"""
import argparse,hashlib,json,time,faulthandler
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from demo_box_separation import stable_contacts
from demo_fit_room_proxies import build
from fit_demo_dreamcontrol_hands import kin


def main():
    faulthandler.enable()
    print(json.dumps(dict(stage='startup')),flush=True)
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','registration','room','native_audit','room_audit','destination'):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    paths=[a.source/n for n in ('scene.xml','g1_motion.npz','object_motion.npz')]
    paths += [a.source/'contact_targets.json',a.registration,a.room,a.native_audit,a.room_audit,Path(__file__),
              Path(__file__).with_name('demo_fit_room_proxies.py'),Path(__file__).with_name('demo_box_separation.py')]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    motion=dict(np.load(paths[1]));original=motion['qpos'];result=original.copy();n=len(result)
    contact_weight=np.asarray(json.loads((a.source/'contact_targets.json').read_text())['contact_weight'])
    assert contact_weight.shape==(n,) and np.all((contact_weight>=0)&(contact_weight<=1))
    objects=np.load(paths[2]);native=mujoco.MjModel.from_xml_path(str(paths[0]))
    names=[native.geom(g).name for g in range(native.ngeom)
           if native.body(int(native.geom_bodyid[g])).name.startswith(('left_hand_','right_hand_','left_wrist_','right_wrist_'))
           and (native.geom_contype[g] or native.geom_conaffinity[g])]
    collision_receipt=paths[0].resolve().parent/'collision_scene_receipt.json'
    if collision_receipt.exists():
        integrated=json.loads(collision_receipt.read_text())
        assert integrated['complete'] and integrated['moving_geometry_and_sampled_kinematics_preserved']
        assert integrated['output_scene_sha256']==hashlib.sha256(paths[0].read_bytes()).hexdigest()
        assert integrated['input_sha256'][str(a.room.resolve())]==hashlib.sha256(a.room.read_bytes()).hexdigest()
        # The canonical scene already contains the verified room. Adding it
        # again would duplicate contacts; retaining old static furniture would
        # reintroduce the mismatched table that this integration superseded.
        hashes[str(collision_receipt.resolve())]=hashlib.sha256(collision_receipt.read_bytes()).hexdigest()
        m=native
    else:
        m,room=build(paths[0],a.room,a.registration,result,names,native_contacts=True)
    m.opt.disableflags=0;m.opt.ccd_tolerance=1e-10;m.opt.ccd_iterations=200
    # Expanded detection margins expose near-pad gaps without the direct
    # mesh-distance query that segfaulted on this original object collider.
    # Signed physical separation and geometry remain unchanged.
    m.geom_margin[:]=np.maximum(m.geom_margin,.02);m.pair_margin[:]=np.maximum(m.pair_margin,.02)
    d=mujoco.MjData(m);mc=m.body_mocapid[m.body('demo_object').id]
    events={side:[] for side in ('left','right')}
    for p in (a.native_audit,a.room_audit):
        audit=json.loads(p.read_text());assert audit['samples']>=4*n-3
        for row in audit['worst_pairs'].values():
            if row['depth_m']<=1e-7:continue
            bodies=row.get('bodies',[row.get('body','')])
            for side in events:
                if any(b.startswith(side+'_hand_') for b in bodies):
                    events[side].append((row['frame']+row.get('fraction',0),True))
    groups=[]
    for side,items in events.items():
        for point,wrists in sorted(set(items)):
            if groups and groups[-1]['side']==side and point-groups[-1]['last']<5:
                groups[-1]['last']=point;groups[-1]['wrists'] |= wrists
            else:groups.append(dict(side=side,first=point,last=point,wrists=wrists))
    assert groups
    print(json.dumps(dict(stage='model_ready',frames=n,groups=len(groups))),flush=True)
    reports=[];started=time.monotonic()
    for group in groups:
        side=group['side'];center=(group['first']+group['last'])/2;radius=(group['last']-group['first'])/2+9
        basis=np.maximum(0,1-abs(np.arange(n)-center)/radius)
        basis=.5-.5*np.cos(np.pi*basis)
        prefixes=(side+'_hand_',side+'_wrist_') if group['wrists'] else (side+'_hand_',)
        joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(prefixes) and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
        qa=m.jnt_qposadr[joints]
        limit=np.radians([6 if m.joint(j).name.startswith(side+'_wrist_') else 10 for j in joints])
        lower=-limit;upper=limit
        for f in np.flatnonzero(basis>1e-8):
            lower=np.maximum(lower,(m.jnt_range[joints,0]-result[f,qa])/basis[f])
            upper=np.minimum(upper,(m.jnt_range[joints,1]-result[f,qa])/basis[f])
        assert np.all(lower<=0) and np.all(upper>=0)
        free=upper-lower>1e-8
        geoms=[g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith((side+'_hand_',side+'_wrist_'))
               and (m.geom_contype[g] or m.geom_conaffinity[g])]
        object_geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g]==m.body('demo_object').id and (m.geom_contype[g] or m.geom_conaffinity[g])]
        pads=[[g for g in geoms if m.body(int(m.geom_bodyid[g])).name==side+'_hand_'+part] for part in ('thumb_2_link','middle_1_link')]
        assert object_geoms and all(pads)
        samples=[]
        for f in range(max(0,int(np.floor(center-radius))-1),min(n,int(np.ceil(center+radius))+2)):
            for t in ([0,.25,.5,.75] if f<n-1 else [0]):
                nb=min(f+1,n-1);pose=result[f].copy();velocity=np.zeros(m.nv)
                mujoco.mj_differentiatePos(m,velocity,1.,result[f],result[nb]);mujoco.mj_integratePos(m,pose,velocity,t)
                r=objects['quaternion_wxyz'][f];s=objects['quaternion_wxyz'][nb]
                if r@s<0:s=-s
                quat=(1-t)*r+t*s;quat/=np.linalg.norm(quat)
                samples.append((pose,(1-t)*objects['position'][f]+t*objects['position'][nb],quat,(1-t)*basis[f]+t*basis[nb],(1-t)*contact_weight[f]+t*contact_weight[nb]))
        def residual(z):
            x=np.zeros(len(joints));x[free]=z;errors=[]
            for pose,pos,quat,w,cue in samples:
                d.qpos[:]=pose;d.qpos[qa]+=w*x;d.mocap_pos[mc]=pos;d.mocap_quat[mc]=quat;kin(m,d)
                depths={g:0. for g in geoms}
                contacts=list(stable_contacts(m,d))
                for c in contacts:
                    for g in (int(c.geom1),int(c.geom2)):
                        if g in depths:depths[g]=max(depths[g],.00002-float(c.dist))
                errors.extend(v*1000 for v in depths.values())
                # Continuous observed contact cue, not phase labels. Keep both
                # opposing distal pads near the object; clearing intersections
                # by simply opening the hand is not the intended solution.
                for group_geoms in pads:
                    gap=min([float(c.dist) for c in contacts
                             if ((int(c.geom1) in group_geoms and int(c.geom2) in object_geoms)
                                 or (int(c.geom2) in group_geoms and int(c.geom1) in object_geoms))]+[.02])
                    errors.append((gap-.0001)*1000*cue)

            return np.r_[errors,x*.01]
        def jacobian(z):
            columns=[]
            for j in range(len(z)):
                left=z.copy();right=z.copy();left[j]=max(lower[free][j],z[j]-1e-4);right[j]=min(upper[free][j],z[j]+1e-4)
                columns.append((residual(right)-residual(left))/(right[j]-left[j]))
            return np.column_stack(columns)
        print(json.dumps(dict(stage='fit_window',side=side,center=center,radius=radius,samples=len(samples))),flush=True)
        initial=np.zeros(int(free.sum()));before=residual(initial)
        fit=least_squares(residual,initial,jac=jacobian,bounds=(lower[free],upper[free]),max_nfev=70,ftol=1e-10,xtol=1e-9,gtol=1e-9)
        after=residual(fit.x);accepted=bool(after@after<before@before)
        amplitude=np.zeros(len(joints));amplitude[free]=fit.x
        if accepted:result[:,qa]+=basis[:,None]*amplitude
        record=dict(**group,center=center,radius=radius,solver_success=bool(fit.success),numerically_improved=accepted,
                    max_penalty_before_mm=float(max(before)),max_penalty_after_mm=float(max(after)),
                    joints=[m.joint(j).name for j in joints],amplitude_deg=np.degrees(amplitude).tolist(),evaluations=fit.nfev,
                    elapsed_seconds=time.monotonic()-started)
        reports.append(record);print(json.dumps(record),flush=True)
    for p,h in hashes.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    assert np.array_equal(result[:,:7],original[:,:7])
    a.destination.mkdir(parents=True,exist_ok=False)
    for name in ('scene.xml','object_motion.npz','human_parameters.npz','scene_parameters.json','retarget_receipt.json',
                 'hand_model.json','environment','bottle_parameters.json','contact_targets.json'):
        item=a.source/name
        if item.exists():(a.destination/name).symlink_to(item.resolve(),target_is_directory=item.is_dir())
    motion.update(qpos=result,joint_positions=result[:,7:]);motion.pop('body_positions',None)
    np.savez(a.destination/'g1_motion.npz',**motion)
    receipt=dict(candidate_only=True,accepted=False,source=str(a.source.resolve()),input_sha256=hashes,
                 object_scene_root_proximal_arms_and_timing_unchanged=True,corrections=reports,
                 output_motion_sha256=hashlib.sha256((a.destination/'g1_motion.npz').read_bytes()).hexdigest(),
                 max_joint_step_deg=float(np.degrees(abs(np.diff(result[:,7:],axis=0))).max()),
                 limitations=['Smooth compact diagnostic offsets; not an accepted trajectory.',
                              'Near-pad residuals do not prove force closure; independent grasp support, full collisions, room, continuity and full video review required.'])
    (a.destination/'motion_adaptation_receipt.json').write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
