"""Place bounded motion-command corrections before the G1 encoder at evaluation.

The actor, physical reward targets, episode clock and decoder remain
unchanged. A control row traverses the original encoder. Leg commands
require a specific ankle IK receipt. A changed starting stance also needs
the separately verified, explicitly initialized reference.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def motor_reference(lib, motor_delta, source, report):
    """Per-slot diagnostic trajectory. Identical motor channel in observation and actuator."""
    height, length, dim = motor_delta.shape
    assert dim==14 and height==source.num_envs and not motor_delta[:,:31].any()
    tensor = torch.tensor(motor_delta,device=source.device)
    ids = source.motion_ids.clone()
    rows = torch.arange(height,device=source.device)
    table = lib.finger_pos[ids]+tensor
    assert table.shape==tensor.shape and torch.isfinite(table).all()
    default = lib.get_motion_state
    selected = (tensor.abs().amax(dim=(1,2))>0)[:,None]
    report["motor_reference_variant"] = "Open-loop PD reference and its usual observation. Physical pose target, action law, joint limits, reset and rewards are unchanged."
    def state(motion_ids,motion_times):
        out = default(motion_ids,motion_times)
        # Full environment calls provide the active observation and drive.
        # The only subset calls are zero-time resets where all commands agree.
        # Encoder lookahead uses the original body channels exclusively.
        if motion_ids.shape==ids.shape:
            i,j,t = lib._calc_frame_blend(motion_times,lib._motion_lengths[motion_ids],
                            lib._motion_num_frames[motion_ids],lib._motion_dt[motion_ids])
            active = selected & (motion_ids==ids)[:,None]
            changed = torch.lerp(table[rows,i],table[rows,j],t[:,None])
            out["finger_pos"]=torch.where(active,changed,out["finger_pos"])
        return out
    lib.get_motion_state=state


def command_encoder(env, bank, groups, refs, report):
    path = Path(bank["path"])
    assert sha(path)==bank["sha256"]
    doc = json.loads(path.read_text())
    assert doc["manifest_sha256"]==sha(refs/"manifest.json")
    approach=doc.get("ramp_approach")
    assert approach in (None,"after_reset_v1")
    coupled=doc.get("coupled")
    assert coupled in (None,"waist_wrist_v1")
    support=any("support_ik" in c for c in doc["clips"])
    if support:
        assert coupled and approach and not doc.get("online")
        assert all("support_ik" in c for c in doc["clips"])
    assert env.pt_mode and env.encoder_mode=="g1" and env._future_offsets.numel()==10
    source = env.unwrapped
    lib = source.motion_lib
    n = source.num_envs
    count = len(groups[0])
    rows = np.zeros((n,int(lib._motion_num_frames.max().item()),29),np.float32)
    drives = np.zeros((n,rows.shape[1],14),np.float32)
    initial_legs = np.zeros((n,29),bool)
    clocks=np.zeros(rows.shape[:2],np.float32)
    warp=np.zeros(n,bool)
    labels = ["control"]*n
    covered = set()
    for spec in doc["clips"]:
        mid, = [i for i,c in enumerate(lib.manifest["clips"]) if c["clip"]==spec["clip"]]
        assert mid not in covered
        covered.add(mid)
        p = path.parent/spec["file"]
        assert sha(p)==spec["sha256"]
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["names"],lib.joint_names)
            delta=z["delta"]
            length=int(lib._motion_num_frames[mid].item())
            assert delta.shape==(count,length,29)
            assert np.isfinite(delta).all() and np.abs(delta).max()<=.4
            keep=[i for i,name in enumerate(lib.joint_names) if not any(t in name for t in ("shoulder","elbow","wrist"))]
            if coupled:
                waist=[i for i,name in enumerate(lib.joint_names) if name.startswith("waist_")]
                assert len(waist)==3 and np.max(np.abs(delta[:,:,waist]))<=.20001
                keep=[i for i in keep if i not in waist]
            if support:
                legs=[i for i,n in enumerate(lib.joint_names) if any(k in n for k in ("hip_","knee_","ankle_"))]
                assert len(legs)==12 and sorted(legs)==sorted(keep)
                for i,label in enumerate(spec["variants"]):
                    check=spec["support_ik"][label]
                    d=np.ascontiguousarray(delta[i,:,legs].T,dtype="<f8")
                    assert check["leg_sha256"]==hashlib.sha256(d.tobytes()).hexdigest()
                    assert check["max_position_mm"]<1. and check["max_rotation_rad"]<.004
                    leg_reset=check.get("reset_frames",31)
                    if label in spec.get("starting_stance",{}):
                        assert leg_reset==0 and approach=="after_reset_v1"
                        assert hasattr(source,"_reconstruction_refit")
                        initial_legs[groups[mid][i],legs]=True
                    else:
                        assert leg_reset==31 or (leg_reset==4 and approach=="after_reset_v1")
                    assert np.max(np.abs(d))<=.395 and not d[:leg_reset].any()
                keep=[]
            assert not delta[:,:,keep].any()
            # Pre-grasp body contacts may occur before one second. Preserve
            # the physical reset and smoothly ramp the full lookahead window.
            reset_frames=4 if approach else 31
            exempt=initial_legs[groups[mid]][:,None,:]
            assert not np.where(exempt,0.,delta[:, :reset_frames, :]).any(), (spec["clip"], "nonzero reset window")
            assert len(spec["variants"])==count and "control" in spec["variants"]
            if "motor" in z:
                from vla_sonic.digit_control import FINGER_NAMES
                np.testing.assert_array_equal(z["finger_names"],FINGER_NAMES)
                motor=z["motor"]
                assert motor.shape==(count,length,14) and np.isfinite(motor).all()
                assert not motor[:,:31].any() and abs(motor).max()<=.401
                for k,idx in enumerate(groups[mid]):
                    if spec["variants"][k]=="control": assert not motor[k].any()
                    drives[idx,:length]=motor[k]
                    drives[idx,length:]=motor[k,-1]
            for k,idx in enumerate(groups[mid]):
                labels[idx]=spec["variants"][k]
                if labels[idx]=="control":
                    assert not delta[k].any()
                if labels[idx] in spec.get("settle_time_s",{}):
                    assert support and labels[idx] not in ("control","incumbent")
                    # A pre-grasp balance cue may finish before lift. No
                    # time-shifted sample may contain a fitted leg delta.
                    query=np.asarray(spec["settle_time_s"][labels[idx]],dtype=float)
                    assert query.shape==(length,) and np.isfinite(query).all()
                    original_times=np.arange(length)/30.
                    first=spec["timing"]["first_lift_frame"]
                    assert first>1 and not delta[k,first-1:,legs].any()
                    np.testing.assert_allclose(query[:first+1],original_times[:first+1],atol=1e-6)
                    assert query[-1]<=original_times[-1]+1.e-6
                    assert np.diff(query).min()>=-1e-6 and np.diff(query).max()<=.1
                    clocks[idx,:length]=query
                    clocks[idx,length:]=query[-1]
                    warp[idx]=True
                rows[idx,:length]=delta[k]
                rows[idx,length:]=delta[k,-1]
    report["command_bank_sha256"]=bank["sha256"]
    if approach:
        report["early_command_ramp_s"]=.28
    report["command_scope"]="Arm commands only. Frozen encoder and decoder, unchanged physical reference and observations apart from the re-encoded base token."
    if drives.any():
        motor_reference(lib,drives,source,report)
        report["command_scope"]="Diagnostic arm and finger motor references. Same target, observations schema, residual actions, policy, plant and scoring."
    if coupled:
        report["command_scope"]="Arm, bounded waist and digit commands. Unmodified leg commands, reset, actor, decoder, goals, collisions and scoring."
    if support:
        report["command_scope"]="Bounded ankle-IK, waist, arm and digit commands. Unmodified reset, actor, decoder, goals, collisions and scoring. Planned pelvis displacements are not imposed on the robot."
    delta = torch.tensor(rows,device=source.device)
    immediate = torch.tensor(initial_legs[:,None,:],device=source.device) if initial_legs.any() else None
    irow = torch.arange(n,device=source.device)[:,None]
    active = (delta.abs().amax(dim=(1,2))>0).view(n,1)
    retime=bool(warp.any())
    if retime:
        import isaaclab.utils.math as math_utils
        query_table=torch.as_tensor(clocks,device=source.device)
        use_query=torch.as_tensor(warp,device=source.device)[:,None]
        active=active|use_query
        source._diagnostic_queries=[]
        report["command_clock"]="Monotone body cue after target lift. Goals, physics time, tracked object, episode duration and scoring stay on the original clock. Current and last preview time plus commanded joint angles after each step."
    servo = None
    if doc.get("online"):
        from contact_servo import Servo
        servo = Servo(source,doc,path,labels,report)
        active = active | servo.active
        source._diagnostic_servo = servo
        report["command_scope"]="Bounded encoder arm commands with live wrist feedback and identified open-loop finger reference. Frozen controller and actor."
    perm = env._ref_to_sonic_perm
    original = env.encoder

    def encode(buf):
        assert buf.shape==(n,640)
        now=source.episode_length_buf*source.step_dt+source.start_motion_times
        f=((now[:,None]+env._future_offsets.reshape(1,10))*30).clamp(0,delta.shape[1]-1)
        lo=f.long()
        if retime:
            new_time=torch.lerp(query_table[irow,lo],query_table[irow,(lo+1).clamp_max(delta.shape[1]-1)],f-lo)
            changed=use_query & ((new_time-f/30.).abs()>1.e-6)
            new_time=torch.where(changed,new_time,f/30.)
            f=(new_time*30.).clamp(0,delta.shape[1]-1)
            lo=f.long()
        dif=torch.lerp(delta[irow,lo],delta[irow,(lo+1).clamp_max(delta.shape[1]-1)],(f-lo).unsqueeze(2))
        if approach:
            u=(now/.28).clamp(0.,1.)
            scaled=dif*(u*u*(3.-2.*u))[:,None,None]
            dif=scaled if immediate is None else torch.where(immediate,dif,scaled)
        window=buf.view(n,10,64)
        original_cmd=window[:,:,:58].reshape(n,580)
        pos=original_cmd[:,:290].reshape(n,10,29).clone()
        anchor=window[:,:,58:]
        if retime:
            # Use exactly the wrapper's G1 state sampler and yaw normalization.
            # Only the lookahead command uses the new clock. Do not change
            # the episode time buffer, library reference or observation code.
            state=lib.get_motion_state(source.motion_ids.repeat_interleave(10),new_time.reshape(-1))
            pos[...,perm]=torch.where(changed[:,:,None],state["dof_pos"].reshape(n,10,29),pos[...,perm])
            yaw=math_utils.yaw_quat(source.scene["robot"].data.root_quat_w)
            rel=math_utils.quat_mul(math_utils.quat_conjugate(yaw.repeat_interleave(10,dim=0)),state["root_rot"])
            alternate=math_utils.matrix_from_quat(rel)[:,:,:2].reshape(n,10,6)
            anchor=torch.where(changed[:,:,None],alternate,anchor)
        if servo is not None:
            dif=servo.apply(now,pos[...,perm],dif,lo,f-lo)
        pos[...,perm]+=dif
        vel=torch.empty_like(pos)
        vel[:,1:-1]=(pos[:,2:]-pos[:,:-2])/.2
        vel[:,0]=(pos[:,1]-pos[:,0])/.1
        vel[:,-1]=(pos[:,-1]-pos[:,-2])/.1
        cmd=torch.cat([pos.reshape(n,-1),vel.reshape(n,-1)],dim=1)
        packed=torch.cat([cmd.view(n,10,58),anchor],dim=2).reshape(n,640)
        if retime:
            selected=torch.where(active,packed,buf)
            first=selected.view(n,10,64)[:,0,:29][:,perm]
            source._diagnostic_queries.append(torch.cat([now[:,None],new_time[:,[0,-1]],first],1))
        return original(torch.where(active,packed,buf))
    env.encoder=encode
    return labels
