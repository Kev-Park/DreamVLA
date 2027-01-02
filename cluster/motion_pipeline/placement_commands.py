"""Apply one fixed command bank to an independently qualified stance change.

Refuse changed scene, prop, hand controls, finger poses, load timing, feet or
root rotation. Report any limits that prevent transferring identical offsets.
Require both source and destination to pass the ordinary six-witness gate.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .pickup_training_gate import validate
from .reference_diagnostics import RegisteredModel,digest
from .repair_reference_support import wrists


def same_pose_except_placement(src,dst,one,two):
    assert one["reference_sha256"]!=two["reference_sha256"]
    detail=two["root_placement_history"][-1]
    assert detail["source_reference_sha256"]==one["reference_sha256"]
    shift=np.array(detail["root_translation_world_m"])
    assert shift[2]==0 and np.linalg.norm(shift)<=.050001
    for k in ("clip","active_hands","kinematic_calibration","mass_kg","contact_interval","capture_inputs"):
        assert one[k]==two[k]
    with np.load(src/one["reference"]) as x,np.load(dst/two["reference"]) as y:
        assert set(x.files)==set(y.files)
        for k in x.files:
            if k not in ("root_pose_wxyz","body_joint_positions"):
                np.testing.assert_array_equal(x[k],y[k])
    m=RegisteredModel(src,one)
    new=RegisteredModel(dst,two)
    t,Q,o,names=m.load()
    t2,V,o2,names2=new.load()
    assert names==names2
    np.testing.assert_array_equal(t,t2)
    np.testing.assert_array_equal(o,o2)
    np.testing.assert_allclose(V[:,:3],Q[:,:3]+shift,rtol=0.,atol=1e-7)
    frozen=[3,4,5,6]+[j+7 for j,n in enumerate(names) if not any(
                          s in n for s in ("waist","shoulder","elbow","wrist"))]
    np.testing.assert_array_equal(V[:,frozen],Q[:,frozen])
    oldwr=wrists(m,Q,o,names)
    newwr=wrists(new,V,o2,names2)
    start=int(detail["measured_timing"]["closure_frame"])-12
    assert start>0
    matches=[]
    for side in one["active_hands"]:
        for (p,A),(r,B) in zip(oldwr[side][start:],newwr[side][start:]):
            matches.append((np.linalg.norm(p-r),Rotation.from_matrix(A@B.T).magnitude()))
    err=np.max(matches,axis=0)
    assert err[0]<.00035 and err[1]<.002
    return new,V,names,dict(shift_world_m=shift.tolist(),grip_pose_m_rad=err.tolist(),
                            grip_from_frame=start,reference_sha256=two["reference_sha256"])


def transfer(source,target,bank,output):
    bundles=[json.loads(p.read_text()) for p in (source,target)]
    proofs=[validate(p) for p in (source,target)]
    refs=[Path(b["reference_dir"]) for b in bundles]
    src,dst=refs
    a,b=[p/"manifest.json" for p in refs]
    old,new=[json.loads(p.read_text()) for p in (a,b)]
    raw=json.loads(bank.read_text())
    assert raw["complete"] and raw["manifest_sha256"]==digest(a) and not raw.get("online")
    out=copy.deepcopy(raw)
    out.update(complete=False,manifest_sha256=digest(b),parent_bank_sha256=digest(bank),
               transfer=__doc__,placement_changes=[],qualification=proofs)
    output.mkdir(parents=True,exist_ok=False)
    for rec in out["clips"]:
        clip=rec["clip"]
        one,two=[next(c for c in v["clips"] if c["clip"]==clip) for v in (old,new)]
        for key in ("object","room"):
            assert len({digest(next(x for x in spec["clips"] if x["clip"]==clip)[key]) for spec in bundles})==1
        path=bank.parent/rec["file"]
        assert digest(path)==rec["sha256"]
        dest=output/path.name
        if one["reference_sha256"]==two["reference_sha256"]:
            dest.symlink_to(path.resolve())
            continue
        m,q,names,info=same_pose_except_placement(src,dst,one,two)
        with np.load(path) as z:
            d=dict(z)
        assert names[:29]==list(d["names"]) and names[29:]==list(d["finger_names"])
        delta=d["delta"]
        cols=np.flatnonzero(np.max(abs(delta),axis=(0,1))>0.)
        assert all(any(s in names[k] for s in ("waist","shoulder","elbow","wrist")) for k in cols)
        ids=[m.m.joint(names[k]).id for k in cols]
        lo,hi=m.m.jnt_range[ids].T
        prior=q[:,cols+7]
        ok=delta[:,:,cols]
        bounded=np.clip(ok,lo-prior,hi-prior)
        change=np.where(ok==0.,0.,bounded-ok)
        delta[:,:,cols]+=change
        assert abs(delta).max()<=.40001
        for k,v in enumerate(rec["variants"]):
            if v=="control":
                assert not delta[k].any() and not d["motor"][k].any()
        np.savez(dest,**d)
        info.update(clip=clip,peak_clipping_rad=float(abs(change).max()),changed_values=int(np.count_nonzero(change)),
                    clipped_by_slot_rad=np.max(abs(change),axis=(1,2)).tolist())
        rec.update(sha256=digest(dest),file=dest.name)
        out["placement_changes"].append(info)
    assert len(out["placement_changes"])==1
    out["complete"]=True
    results=output/"bank.json"
    results.write_text(json.dumps(out,indent=2,allow_nan=False))
    study=dict(copies=len(out["clips"][0]["variants"]),checkpoints=["4999"],
               command_bank=dict(path=str(results.resolve()),sha256=digest(results)))
    (output/"study.json").write_text(json.dumps(study,indent=2))
    print("TRANSFERRED",out["placement_changes"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","target","bank","output"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    transfer(**vars(args))
