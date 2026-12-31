"""Export an attributed unfinished supported-body fit for visual review only.

Retain independent source clock/object and the complete root/support provenance.
Completion refers to the export; no optimizer, collision or pickup acceptance
is inherited. A frozen receipt/state pair prevents mixed checkpoint reads.
"""
import argparse,copy,hashlib,io,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','worker','fit','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();receipt_bytes=(a.fit/'window_checkpoint.json').read_bytes();receipt=json.loads(receipt_bytes)
    state_bytes=(a.fit/'window_checkpoint.npz').read_bytes();assert hashlib.sha256(state_bytes).hexdigest()==receipt['state_sha256']
    with np.load(io.BytesIO(state_bytes)) as z:t=z['time'];Q=z['qpos'];O=z['object_pose_wxyz'];names=z['joint_names'].tolist()
    b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    c=copy.deepcopy(receipt['reference_metadata']);name=c['clip'];source=next(v for v in manifest['clips'] if v['clip']==name)
    with np.load(refs/source['reference']) as z:data={k:z[k].copy() for k in z.files}
    np.testing.assert_array_equal(t,data['time']);np.testing.assert_array_equal(O,data['object_pose_wxyz'])
    with np.load(a.worker/'states'/(name+'_candidate.npz')) as z:parent=z['qpos'].copy()
    with np.load(c['grasp_motion_targets']['path']) as z:parent[:,36:]=z['finger_physical_target']
    np.testing.assert_array_equal(Q[:,3:7],parent[:,3:7]);np.testing.assert_array_equal(Q[:,36:],parent[:,36:])
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir()
    metrics={};cases=[];model=RegisteredModel(refs,c)
    for label,V in [('parent',parent),('candidate',Q)]:
        file=states/(name+'_'+label+'.npz');np.savez(file,time=t,qpos=V,object_pose_wxyz=O,joint_names=np.array(names))
        metrics[label]=audit(model,t,V,O,names,True);cases.append(dict(clip=name,label=label,motion=int(name[-2:]),data=file.name,data_sha256=digest(file),kinematic_calibration=c['kinematic_calibration'],termination=['Unfinished supported-body fit; review only']))
    new=copy.deepcopy(manifest)
    for v in new['clips']:
        target=outrefs/v['reference']
        if v['clip']!=name:target.symlink_to((refs/v['reference']).resolve());continue
        data.update(root_pose_wxyz=Q[:,:7],body_joint_positions=Q[:,7:36],finger_physical_joint_positions=Q[:,36:])
        np.savez(target,**data);v.update(c,reference_sha256=digest(target))
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2))
    (states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));(a.output/'source_checkpoint.json').write_bytes(receipt_bytes)
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,snapshot_export_complete=True,upstream_optimizer_complete=False,accepted=False,training_gate_passed=False,method=__doc__,source_fit=str(a.fit),source_snapshot_sha256=receipt['state_sha256'],source_worker_report_sha256=digest(a.worker/'report.json'),clips=[dict(clip=name,metrics=metrics)]),indent=2))
    print('SUPPORTED_SNAPSHOT',name,receipt['round'],receipt['window_center'],flush=True)


if __name__=='__main__':main()
