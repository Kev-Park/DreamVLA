"""Dense explicit object/room distance audit, including static mocap geometry."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import RegisteredModel,digest
from .propose_carried_object_clearance import broad_phase_pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','proposal','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();spec=json.loads((a.proposal/'report.json').read_text());assert spec['complete']
    b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);c=next(c for c in json.loads((refs/'manifest.json').read_text())['clips'] if c['clip']==spec['clip'])
    assert c['reference_sha256']==spec['source_reference_sha256'];model=RegisteredModel(refs,c);clock,Q,parent,names=model.load()
    file=a.proposal/'object_path.npz';assert digest(file)==spec['object_path_sha256']
    with np.load(file) as z:np.testing.assert_array_equal(clock,z['time']);candidate=z['object_pose_wxyz'].copy()
    room=np.array([g for g,k in enumerate(model.kinds) if k=='room' and model.enabled(g)]);objects=np.array(model.object_geoms)
    times=np.arange((len(clock)-1)*8+1)/240;rows={};anchor=clock[spec['anchor_frame']];handoff=spec.get('reference_sustained_support_start_s')
    for label,O in [('parent',parent),('candidate',candidate)]:
        rotations=Slerp(clock,Rotation.from_quat(O[:,[4,5,6,3]]));gaps=[];worst=None
        for stamp in times:
            i=min(int(np.floor(stamp*30)),len(clock)-2);u=stamp*30-i
            pose=(1-u)*O[i]+u*O[i+1];pose[3:]=rotations(stamp).as_quat()[[3,0,1,2]]
            model.pose(Q[i],pose,names,collisions=False);pairs=broad_phase_pairs(model.m,model.d,objects,room)
            value=1.
            for aidx,bidx in pairs:
                ga,gb=int(objects[aidx]),int(room[bidx]);distance=mj.mj_geomDistance(model.m,model.d,ga,gb,1.,None)
                if distance<value:value=float(distance)
                if worst is None or distance<worst['signed_gap_m']:worst=dict(time_s=float(stamp),signed_gap_m=float(distance),object_geom=model.m.geom(ga).name,room_geom=model.m.geom(gb).name)
            gaps.append(value)
        gaps=np.array(gaps);carry=(times>=anchor)&(times<(handoff-.5 if handoff is not None else times[-1]+1))
        rows[label]=dict(minimum_signed_gap_m=float(gaps.min()),maximum_overlap_m=float(max(0.,-gaps.min())),minimum_gap_before_support_transition_m=float(gaps[carry].min()),worst=worst)
        print('DENSE_OBJECT_ROOM',label,rows[label],flush=True)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,method=__doc__,proposal_sha256=digest(a.proposal/'report.json'),sample_rate_hz=240.,samples=len(times),metrics=rows,simulation_physics_changed=False,accepted=False,training_gate_passed=False),indent=2))


if __name__=='__main__':main()
