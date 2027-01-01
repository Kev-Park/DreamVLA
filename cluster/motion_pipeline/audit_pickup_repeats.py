"""Measure repeated pickup witnesses without changing the controls or the gate.

For one fixed-reference native replay, report the task screen, native contact
screen and dense independent geometry check as separate counts. No per-trial
selection, visual approval or training authority is inferred by this utility.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .reference_diagnostics import digest


def cases_for_repeats(report,clip):
    if not report["complete"] or not report["body_prescribed"] or report["policy_evaluated"]:
        raise ValueError("Requires completed prescribed-body pickup replay")
    if any(report.get(k) for k in ("unmaterialized_arm_reference_variants",
            "unmaterialized_finger_reference_variants","unmaterialized_time_reference_bank",
            "diagnostic_body_feedback","diagnostic_finger_feedback","diagnostic_body_velocity_target",
            "prescribed_body_constraint_diagnostic","disabled_colliders","artificial_support",
            "object_pose_writes_after_initialization")):
        raise ValueError("Diagnostic or modified references cannot count as repeats")
    rows=[v for v in report["cases"] if v["clip"]==clip]
    profiles={json.dumps({k:x for k,x in v["profile"].items() if k!="label"},sort_keys=True) for v in rows}
    if (len(rows)<2 or len(profiles)!=1 or len({v["reference_sha256"] for v in rows})!=1 or
            len({v["data"] for v in rows})!=len(rows) or len({v["env_id"] for v in rows})!=len(rows)):
        raise ValueError("Expected distinct samples of one immutable reference and control profile")
    p=rows[0]["profile"]
    if p["parameters"]!=[0.]*8 or p.get("playback_rate",1.)!=1. or any(
            p.get(k) for k in ("velocity_lead_s","diagnostic_preload_scale","finger_reference_advance_frames")):
        raise ValueError("Expected ordinary zero-residual commands")
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe",type=Path,required=True)
    parser.add_argument("--clip",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    folder=args.probe.resolve()
    rep=folder/"report.json"
    sha=digest(rep)
    report=json.loads(rep.read_text())
    rows=cases_for_repeats(report,args.clip)
    assets=Path(report["assets_path"])
    assert digest(assets)==report["assets_sha256"]
    refs=Path(json.loads(assets.read_text())["reference_dir"])
    assert digest(refs/"manifest.json")==report["reference_manifest_sha256"]
    args.output.mkdir(parents=True,exist_ok=False)
    result=[]
    for c in rows:
        source=folder/c["data"]
        assert source.parent==folder and digest(source)==c["data_sha256"]
        task=bool(c["numeric_pickup_screen_only"])
        hand=c["maximum_native_hand_object_penetration_m"]
        other=c["maximum_native_nonhand_object_penetration_m"]
        first=task and hand<.003 and other<.001
        record=dict(env_id=c["env_id"],case_data=c["data"],raw_sha256=c["data_sha256"],
            task_ok=task,task_and_native_ok=first,hand_depth_m=hand,other_depth_m=other,dense_audit=None)
        if first:
            out=args.output/source.stem
            subprocess.run([sys.executable,"-m","cluster.motion_pipeline.audit_pickup_trial",
                "--probe",str(folder),"--references",str(refs),"--clip",args.clip,
                "--case-data",c["data"],"--output",str(out)],check=True)
            doc=json.loads((out/"report.json").read_text())
            assert doc["complete"] and doc["raw_data_sha256"]==c["data_sha256"]
            assert doc["raw_report_sha256"]==sha and doc["geometry_sample_rate_hz"]>=199.
            record["dense_audit"]=dict(report=str(out.resolve()/"report.json"),
                sha256=digest(out/"report.json"),passed=doc["mechanical_screen_passed"],
                hand_depth_m=doc["metrics"]["maximum_hand_object_penetration_m"],
                unwanted_depth_m=doc["metrics"]["maximum_unwanted_penetration_m"])
        result.append(record)
    assert digest(rep)==sha
    counts=dict(attempts=len(result),task=sum(v["task_ok"] for v in result),
                task_and_native=sum(v["task_and_native_ok"] for v in result),
                all_mechanical=sum(bool(v["dense_audit"] and v["dense_audit"]["passed"]) for v in result))
    summary=dict(complete=True,clip=args.clip,probe=str(rep),probe_sha256=sha,reference_sha256=rows[0]["reference_sha256"],
        counts=counts,cases=result,training_gate_passed=False,policy_evaluated=False,
        scope="Repetitions in different environment slots of the same run. Only task and native survivors need the dense audit.")
    (args.output/"report.json").write_text(json.dumps(summary,indent=2))
    print("PICKUP_REPEATS",args.clip,counts,flush=True)


if __name__=="__main__":
    main()
