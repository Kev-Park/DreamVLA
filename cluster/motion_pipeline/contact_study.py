"""Matched free-body pickup traces. All measurements precede simulator auto-reset.

Keep the original goals, policy and physics. An explicit diagnostic placement
table can translate the robot in the floor plane at reset. Capture both initial
poses and require a zero-offset control. No state edits during the episode.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def add_filtered_object(cfg):
    from isaaclab.sensors import ContactSensorCfg
    from pxr import Usd, UsdPhysics
    parts = [f"{s}_hand_{d}_{j}_link" for s in ("left","right")
             for d,n in (("thumb",3),("index",2),("middle",2)) for j in range(n)]
    stage = Usd.Stage.Open(cfg.scene.robot.spawn.usd_path)
    names = sorted({p.GetName() for p in Usd.PrimRange(stage.GetDefaultPrim(),Usd.TraverseInstanceProxies())
                    if p.HasAPI(UsdPhysics.RigidBodyAPI)})
    assert set(parts).issubset(names)
    filters = parts + [n for n in names if n not in parts]
    cfg.scene.object.spawn.activate_contact_sensors = True
    cfg.scene.pickup_object_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Object",update_period=0.,history_length=1,
        track_contact_points=True,max_contact_data_count_per_prim=512,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/"+name for name in filters])
    return filters


class ContactStudy:
    def __init__(self, path):
        self.path = path
        self.spec = json.loads(path.read_text())
        self.copies = int(self.spec["copies"])
        assert 1 <= self.copies <= 32
        self.nenv = self.copies*6
        assert self.spec["checkpoints"] and len(set(self.spec["checkpoints"]))==len(self.spec["checkpoints"])
        self.filters = None

    def add_sensor(self, cfg):
        self.filters = add_filtered_object(cfg)
        self.placement = None
        self.stance = None
        bank = self.spec.get("command_bank")
        if bank:
            file = Path(bank["path"])
            if sha(file) != bank["sha256"]:
                raise ValueError("Command bank changed before environment construction")
            doc = json.loads(file.read_text())
            if any("initial_xy_m" in v for v in doc["clips"]):
                from placement_table import offsets
                self.placement = offsets(doc, self.copies)
                cfg.events.reset.params = {**cfg.events.reset.params,
                                           "initial_robot_xy":self.placement.tolist()}
            if any("starting_stance" in v for v in doc["clips"]):
                from placement_table import stance_table
                self.stance = stance_table(doc,file.parent,self.copies)
                cfg.events.reset.params = {**cfg.events.reset.params,
                                           "initial_robot_stance":self.stance}

    def record(self, args, env, runner, report, save, names, order, digest):
        raw = env.unwrapped
        robot, obj = raw.scene["robot"],raw.scene["object"]
        sensor = raw.scene["pickup_object_contacts"]
        view, n, dt = sensor.contact_physx_view, self.nenv, raw.physics_dt
        assert not robot.is_fixed_base and abs(dt-.005)<1.e-7
        nf = len(self.filters)
        assert view.filter_count==nf
        refs = Path(json.loads(args.assets.read_text())["reference_dir"])
        clips = raw.motion_lib.manifest["clips"]
        assert [x["clip"] for x in clips]==[f"clip{i:02}" for i in range(1,7)]
        report.update(protocol="six_contact_trials_v1",body_prescribed=False,
                      episode_protocol="Deterministic first episode per slot. Full native physics, original training terminations.",
                      sampling="Every 200 Hz physics step before autoreset. Terminal observation included.",
                      reference_dir=str(refs),manifest_sha256=sha(refs/"manifest.json"),
                      study=self.spec,study_sha256=sha(self.path),copies_per_clip=self.copies,
                      contact_filter_bodies=self.filters[:14],robot_contact_filter_bodies=self.filters,
                      physics_dt=dt,control_dt=raw.step_dt,object_pose_writes_after_initialization=0,
                      artificial_support=False,disabled_colliders=[],checkpoints={},gravity=list(raw.cfg.sim.gravity))
        assert list(raw.cfg.sim.gravity)==[0.,0.,-9.81]
        save()
        for ck in self.spec["checkpoints"]:
            assert ck=="initial" or str(ck).isdigit()
            checkpoint=args.run_dir/f"model_{ck}.pt"
            runner.load(str(checkpoint),load_optimizer=False)
            policy=runner.get_inference_policy(device=raw.device)
            torch.manual_seed(0)
            raw._contact_sample=None
            with torch.inference_mode():
                obs,_=env.reset()
            ids=raw.motion_ids.cpu().numpy().copy()
            groups=[np.flatnonzero(ids==i) for i in range(6)]
            assert all(len(g)==self.copies for g in groups)
            np.testing.assert_allclose(obj.root_physx_view.get_masses().cpu().numpy().ravel(),
                                       [clips[i]["mass_kg"] for i in ids],rtol=1.e-5,atol=1.e-5)
            variants=["control"]*n
            if self.spec.get("command_bank"):
                from contact_command import command_encoder
                assert len(self.spec["checkpoints"])==1
                variants=command_encoder(env, self.spec["command_bank"], groups, refs, report)
            if self.placement is not None:
                from placement_table import verify_reset
                starts = robot.data.root_pos_w - raw.scene.env_origins
                objects = obj.data.root_pos_w - raw.scene.env_origins
                report["initial_placement"] = verify_reset(
                    refs, clips, groups, self.placement, starts.cpu().numpy(), objects.cpu().numpy())
                report["command_scope"] = (
                    "Bounded body and motor commands, plus listed initial planar robot translations. "
                    "Original floor, object, camera, goals, time, physics, policy and scoring.")
                report["motor_reference_variant"] = (
                    "Same bounded motor reference in the observation and actuator. "
                    "No finger displacement at reset.")
            if self.stance is not None:
                from placement_table import verify_stance
                starts = robot.data.root_pos_w - raw.scene.env_origins
                objects = obj.data.root_pos_w - raw.scene.env_origins
                report["initial_stance"] = verify_stance(
                    refs,clips,groups,self.stance,starts.cpu().numpy(),objects.cpu().numpy(),
                    robot.data.joint_pos.cpu().numpy(),robot.joint_names)
                report["command_scope"] = (
                    "Planted-foot reference stance, initialized from the first two leg and pelvis samples. "
                    "Original object, goals, episode clock, contact model, controller and scoring.")
            report["checkpoints"][str(ck)]={"path":str(checkpoint),"sha256":digest(checkpoint)}
            active=np.ones(n,dtype=bool)
            data, motor, ends, link_positions, finger_inputs = [], [], {}, [], []
            report["native_link_names"] = list(robot.body_names)
            origins=raw.scene.env_origins
            def capture():
                # This callback runs *before* scene.update. Read live PhysX views
                # instead of the scene's cached one-substep-old tensors.
                rv=robot.root_physx_view
                r=rv.get_root_transforms()
                o=obj.root_physx_view.get_transforms()
                q=rv.get_dof_positions()[:,order]
                if len(data)%10==0:
                    link_positions.append(rv.get_link_transforms()[:,:,:3]-origins[:,None,:])
                net=sensor._view_rows(view.get_net_contact_forces(dt=dt),3)[:,0]
                forces=sensor._view_rows(view.get_contact_force_matrix(dt=dt),nf,3)[:,0]
                _,points,normals,d,counts,starts=view.get_contact_data(dt=dt)
                counts=counts.flatten().long()
                starts=starts.flatten().long()
                rows=torch.repeat_interleave(torch.arange(len(counts),device=raw.device),counts)
                flat=starts[rows]+torch.arange(rows.numel(),device=raw.device)-(counts.cumsum(0)-counts)[rows]
                sep=torch.ones(len(counts),device=raw.device,dtype=q.dtype)
                sep.scatter_reduce_(0,rows,d.flatten()[flat],reduce="amin",include_self=True)
                # One deepest contact position per digit link for patch assignment.
                sel=torch.where(d.flatten()[flat]==sep[rows],flat,torch.full_like(flat,len(d)))
                idx=torch.full_like(counts,len(d))
                idx.scatter_reduce_(0,rows,sel,reduce="amin",include_self=True)
                idx=sensor._view_rows(idx,nf)[:,0,:14]
                pos=points.reshape(-1,3)[idx.clamp_max(len(d)-1)]-origins[:,None,:]
                norm=normals.reshape(-1,3)[idx.clamp_max(len(d)-1)]
                valid=(idx<len(d)).unsqueeze(-1)
                xyz=torch.where(valid,pos,0.)
                normal=torch.where(valid,norm,0.)
                data.append(torch.cat((r[:,:3]-origins,r[:,[6,3,4,5]],q,
                              o[:,:3]-origins,o[:,[6,3,4,5]],forces[:,:14].flatten(1),
                              net-forces.sum(1),sensor._view_rows(sep,nf)[:,0],
                              xyz.flatten(1),normal.flatten(1),robot.data.applied_torque[:,order[-14:]]),dim=1))
            with torch.inference_mode():
                raw._contact_sample=capture
                for step in range(int(np.ceil(float(raw.motion_lib._motion_lengths.max())/raw.step_dt))+5):
                    if report.get("motor_reference_variant"):
                        t = raw.episode_length_buf*raw.step_dt+raw.start_motion_times
                        finger_inputs.append(raw.motion_lib.get_motion_state(raw.motion_ids,t)["finger_pos"].clone())
                    actions=policy(obs)
                    if not torch.isfinite(actions).all():
                        raise ValueError("Nonfinite action")
                    motor.append(actions.clone())
                    obs,_,dones,_=env.step(actions)
                    ended=active & dones.cpu().numpy().astype(bool)
                    for i in np.flatnonzero(ended):
                        active[i]=False
                        terms=[k for k in raw.termination_manager.active_terms if raw.termination_manager.get_term(k)[i].item()]
                        ends[i]=(len(data),terms)
                    if not active.any(): break
                    if step%100==0:print("REC",ck,step,len(data),int(active.sum()),flush=True)
                raw._contact_sample=None
            assert len(ends)==n and len(data)==len(motor)*raw.cfg.decimation
            actions=torch.stack(motor).cpu().numpy()
            sent=torch.stack(finger_inputs).cpu().numpy() if finger_inputs else None
            feedback=None
            command_trace=None
            if "command_clock" in report:
                command_trace=torch.stack(raw._diagnostic_queries).cpu().numpy()
                assert command_trace.shape==(len(motor),n,32) and np.isfinite(command_trace).all()
            if "servo" in report:
                feedback=torch.stack(raw._diagnostic_servo.log).cpu().numpy()
                assert feedback.shape==(len(motor),n,2,19) and np.isfinite(feedback).all()
            link_xyz=torch.stack(link_positions).cpu().numpy()
            block=torch.stack(data).cpu().numpy()
            fields={"qpos":50,"object_pose_wxyz":7,"object_hand_force":42,"object_environment_contact_force":3,
                    "native_contact_min_separation":nf,"contact_point":42,"contact_normal":42,"finger_torque":14}
            assert sum(fields.values())==block.shape[2]
            for i,(length,terms) in sorted(ends.items()):
                mid=int(ids[i])
                slot=int(np.flatnonzero(groups[mid]==i)[0])
                c=clips[mid]
                file=args.output/f"model_{ck}_m{mid+1}_s{slot:02}.npz"
                buf=block[:length,i]
                assert np.isfinite(buf).all()
                arr={}
                col=0
                for key,width in fields.items():
                    span=buf[:,col:col+width]
                    arr[key]=span.reshape(length,14,3) if width==42 and key!="native_contact_min_separation" else span
                    col+=width
                if sent is not None:
                    arr["finger_motor_input"]=sent[:length//raw.cfg.decimation,i]
                if feedback is not None:
                    arr["servo_after_step"]=feedback[:length//raw.cfg.decimation,i]
                if command_trace is not None:
                    arr["command_clock_after_step"]=command_trace[:length//raw.cfg.decimation,i]
                np.savez(file,time=(np.arange(length)+1)*dt,actions=actions[:length//raw.cfg.decimation,i],
                         joint_names=np.array(names),native_link_position=link_xyz[:(length+9)//10,i],
                         native_link_index=np.arange(0,length,10),**arr)
                report["cases"].append(dict(clip=c["clip"],motion=mid+1,env_id=int(i),slot=slot,label=f"m{ck}s{slot:02}",
                    checkpoint=str(ck),variant=variants[i],termination=terms,frames=length,duration_s=length*dt,
                    reference_duration_s=float(raw.motion_lib._motion_lengths[mid]),reference_sha256=c["reference_sha256"],
                    data=file.name,data_sha256=digest(file)))
            del data,block,motor
            save()
            print("CHECKPOINT_RECORDED",ck,n,flush=True)
        report.update(complete=True,finished=time.time())
        save()
