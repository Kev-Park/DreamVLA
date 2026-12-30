"""Calibrate observed release support against a fixed reconstructed surface.

Correct only the independent object's surface-normal position. Preserve its
horizontal trajectory, orientation, clock, scene and robot. An explicit reviewed
support annotation is required. This separate reconstruction candidate must be
compared visually before regenerating hand targets; it is not physics feedback
or a substitution of a failed simulated object path for the reference.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','visual-evidence','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--support-node',required=True)
    a=p.parse_args();review=json.loads(a.visual_evidence.read_text())
    assert review['clip']==a.clip and review['observed_supported_release'] and review['source_video_review']
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.clip)
    assert not c.get('finger_motor_reference'),'Calibrate the independent object before fitting virtual motor references'
    model=RegisteredModel(refs,c);t,Q,O,names=model.load();model.pose(Q[0],O[0],names,collisions=False)
    receipt=Path(model.scene).parent/'collision_scene_receipt.json';scene=json.loads(receipt.read_text())
    geom,=[x['geom_name'] for x in scene['parametric_room_proxy_coverage'] if x['node']==a.support_node]
    surface=model.vertices(model.m.geom(geom).id);center=surface.mean(0);_,_,axes=np.linalg.svd(surface-center,full_matrices=False);normal=axes[-1];normal*=1 if normal[2]>0 else -1
    assert normal[2]>.9,'Review non-horizontal support orientation separately'
    top=float((surface@normal).max());vertices=np.concatenate([model.vertices(g) for g in model.object_geoms]);local=(vertices-O[0,:3])@Rotation.from_quat(O[0,[4,5,6,3]]).as_matrix()
    first=review['first_supported_frame'];assert first==c['contact_release_evidence']['finger_opening_interval_frames'][0]
    support_xy=(surface-center)@axes[:2].T
    object_centers=np.array([Rotation.from_quat(o[[4,5,6,3]]).apply(local.mean(0))+o[:3] for o in O[first:]])
    object_xy=(object_centers-center)@axes[:2].T
    assert ((object_xy>=support_xy.min(0)+.005)&(object_xy<=support_xy.max(0)-.005)).all(),'Observed release is not over this support footprint'
    start=max(0,first-9);u=np.clip((t-t[start])/(t[first]-t[start]),0,1);strength=u*u*u*(10+u*(-15+6*u))
    gaps=np.array([float(((Rotation.from_quat(o[[4,5,6,3]]).apply(local)+o[:3])@normal).min()-top) for o in O])
    shift=strength*(.0003-gaps);assert abs(shift).max()<.04,'Support calibration exceeds the reviewed four-centimeter envelope'
    candidate=O.copy();candidate[:,:3]+=shift[:,None]*normal
    np.testing.assert_array_equal(candidate[:start+1],O[:start+1]);np.testing.assert_array_equal(candidate[:,3:],O[:,3:])
    assert np.linalg.norm((candidate[:,:3]-O[:,:3])-np.outer(shift,normal),axis=1).max()<1e-12
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir()
    evidence=dict(method=__doc__,source_reference_sha256=c['reference_sha256'],review=str(a.visual_evidence.resolve()),review_sha256=digest(a.visual_evidence),support_receipt_sha256=digest(receipt),support_node=a.support_node,support_geom=geom,support_normal_world=normal.tolist(),support_plane_offset_m=top,first_supported_frame=first,transition_frames=[start,first],maximum_normal_displacement_m=float(abs(shift).max()),original_gap_at_first_support_m=float(gaps[first]),supported_clearance_m=.0003,scene_clock_horizontal_path_orientation_and_robot_unchanged=True,requires_regenerated_hand_targets=True)
    new=copy.deepcopy(manifest)
    for v in new['clips']:
        target=outrefs/v['reference'];f=refs/v['reference']
        if v['clip']!=a.clip:target.symlink_to(f.resolve());continue
        with np.load(f) as z:data={k:z[k].copy() for k in z.files}
        data['object_pose_wxyz']=candidate;np.savez(target,**data);v.update(reference_sha256=digest(target),object_support_calibration=evidence)
        # Targets from the former independent object track are invalid here.
        for key in ['grasp_motion_targets','grasp_posture_lock','native_tracking_clearance','retained_native_grasp']:
            if key in v:v.setdefault('superseded_object_bound_specs',[]).append(dict(field=key,evidence=v.pop(key)))
    metrics={};cases=[]
    for label,objects in [('parent',O),('candidate',candidate)]:
        f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=t,qpos=Q,object_pose_wxyz=objects,joint_names=np.array(names));metrics[label]=audit(model,t,Q,objects,names,True)
        cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),kinematic_calibration=c['kinematic_calibration'],termination=['Independent object support calibration; no pickup claim']))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,executable=False,training_gate_passed=False,method=__doc__,object_support_calibration=evidence,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2));print('OBJECT_SUPPORT_CALIBRATION',a.clip,evidence,flush=True)


if __name__=='__main__':main()
