"""Record paired deterministic tracker episodes without assigning task success."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--assets",type=Path,required=True)
parser.add_argument("--run-dir",type=Path,required=True)
parser.add_argument("--sonic",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
parser.add_argument("--previous-results",type=Path)
parser.add_argument("--contact-study",type=Path)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
os.environ["HS_RECONSTRUCTION_ASSETS"]=str(args.assets.resolve())
launcher=AppLauncher(args)
app=launcher.app
env=None
args.output.mkdir(parents=True,exist_ok=False)
report=dict(complete=False,started=time.time(),cases=[],success_assessed=False)

def save():
    p=args.output/"report.json"
    p.with_suffix(".tmp").write_text(json.dumps(report,indent=2,allow_nan=False))
    p.with_suffix(".tmp").replace(p)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

try:
    import gymnasium as gym
    import numpy as np
    import torch
    import isaaclab_tasks
    from isaaclab.managers import RecorderTerm, RecorderTermCfg
    from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg, DatasetExportMode
    from isaaclab.utils import configclass
    from isaaclab.utils.io import dump_yaml
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_tasks.manager_based.motion_tracking.g1.motion_tracking_env import HOI_BODY_NAMES,HOI_BODY_KEYPT_IDXS
    from isaaclab_tasks.manager_based.interactive_motion_tracking.g1.reconstruction_env import ReconstructionPPORunnerCfg,reference
    from vla_sonic.digit_control import FINGER_NAMES
    from vla_sonic.physics_overrides import apply_sonic_physics_overrides,apply_hand_gain_override
    from vla_sonic.robot_29dof import apply_29dof_waist_override
    from vla_sonic.sonic_pt import load_sonic_pt
    from vla_sonic.token_adapter_wrapper import TokenAdapterVecEnvWrapper
    from vla_sonic.adapter_actor_critic import AdapterActorCritic
    from rsl_rl.runners import OnPolicyRunner
    import rsl_rl.runners.on_policy_runner as runner_module
    runner_module.AdapterActorCritic=AdapterActorCritic

    class Observer(RecorderTerm):
        def record_post_physics_decimation_step(self):
            callback=getattr(self._env,"_contact_sample",None)
            if callback is not None:
                callback()
            return None,None

        def record_post_step(self):
            callback=getattr(self._env,"_tracker_review_observer",None)
            if callback is not None:
                callback()
            return None,None

    @configclass
    class ObserversCfg(RecorderManagerBaseCfg):
        dataset_export_mode=DatasetExportMode.EXPORT_NONE
        review=RecorderTermCfg(class_type=Observer)

    save()
    study=None
    if args.contact_study:
        from contact_study import ContactStudy
        study=ContactStudy(args.contact_study)
    cfg=parse_env_cfg("Isaac-Motion-Tracking-Reconstruction-v0",device=args.device,num_envs=6 if study is None else study.nenv)
    cfg.seed=0
    cfg.observations.policy.enable_corruption=False
    cfg.recorders=ObserversCfg()
    apply_sonic_physics_overrides(cfg)
    apply_hand_gain_override(cfg)
    apply_29dof_waist_override(cfg)
    if study:
        study.add_sensor(cfg)
    dump_yaml(str(args.output/"eval.env.yaml"),cfg)
    env=gym.make("Isaac-Motion-Tracking-Reconstruction-v0",cfg=cfg)
    encoder,decoder=load_sonic_pt(str(args.sonic),args.device,encoder="g1")
    env=TokenAdapterVecEnvWrapper(env,decoder,encoder,args.device,
        residual_scale=.1,residual_transform="additive_free",clip_actions=None,pt_mode=True,encoder_mode="g1")
    raw=env.unwrapped
    robot,obj=raw.scene["robot"],raw.scene["object"]
    body_ids=[robot.joint_names.index(n) for n in raw.motion_lib.joint_names]
    finger_ids=[robot.joint_names.index(n) for n in FINGER_NAMES]
    tracked_ids=[robot.body_names.index(n) for n in HOI_BODY_NAMES]
    joint_names=list(raw.motion_lib.joint_names)+list(FINGER_NAMES)
    order=body_ids+finger_ids
    agent=ReconstructionPPORunnerCfg()
    agent.policy.class_name="AdapterActorCritic"
    agent.policy.actor_hidden_dims=[256,128]
    agent.policy.critic_hidden_dims=[512,256,256]
    agent.device=args.device
    runner=OnPolicyRunner(env,agent.to_dict(),log_dir=None,device=args.device)
    report.update(task="Isaac-Motion-Tracking-Reconstruction-v0",seed=0,
        episode_protocol="One first deterministic episode per registered clip, unchanged training terminations",
        sampling="50 Hz, frame zero and post-control states, including terminal state before autoreset",
        observation_noise=False,policy="actor mean, checkpoint normalization, no exploration noise",
        body_names=list(HOI_BODY_NAMES),root_alignment="pelvis translation only",
        source_run=str(args.run_dir),assets_path=str(args.assets),assets_sha256=digest(args.assets),sonic_sha256=digest(args.sonic))
    if study:
        study.record(args,env,runner,report,save,joint_names,order,digest)
        raise SystemExit(0)
    if args.previous_results is not None:
        previous=args.previous_results.resolve()
        old=json.loads((previous/"report.json").read_text())
        for key in ("task","seed","episode_protocol","sampling","observation_noise","policy",
                    "body_names","root_alignment","source_run","assets_sha256","sonic_sha256"):
            if old[key]!=report[key]:
                raise ValueError("Prior evaluation differs: "+key)
        for label in ("initial","final"):
            cases=[c for c in old["cases"] if c["label"]==label]
            if not cases:
                continue
            assert len(cases)==6 and {c["motion"] for c in cases}==set(range(1,7))
            ckpt=old["checkpoints"][label]
            assert digest(ckpt["path"])==ckpt["sha256"]
            for case in cases:
                assert Path(case["data"]).name==case["data"]
                origin=previous/case["data"]
                assert digest(origin)==case["data_sha256"]
                (args.output/case["data"]).symlink_to(origin.resolve())
            report["cases"].extend(cases)
            report.setdefault("checkpoints",{})[label]=ckpt
        report["resumed_from"]=dict(path=str(previous),report_sha256=digest(previous/"report.json"))
    save()
    for label,checkpoint_name in (("initial","model_initial.pt"),("final","model_4999.pt")):
        if sum(c["label"]==label for c in report["cases"])==6:
            print("REUSED_VERIFIED_EPISODES",label,6,flush=True)
            continue
        checkpoint=args.run_dir/checkpoint_name
        runner.load(str(checkpoint),load_optimizer=False)
        policy=runner.get_inference_policy(device=args.device)
        torch.manual_seed(0)
        raw._tracker_review_observer=None
        with torch.inference_mode():
            obs,_=env.reset()
        active=np.ones(6,dtype=bool)
        rows=[[] for _ in range(6)]
        motion_ids=raw.motion_ids.cpu().tolist()
        assert sorted(motion_ids)==list(range(6))

        def capture():
            ref=reference(raw)
            actual=torch.cat([robot.data.root_pos_w-raw.scene.env_origins,
                robot.data.root_quat_w,robot.data.joint_pos[:,order]],dim=-1)
            objects=torch.cat([obj.data.root_pos_w-raw.scene.env_origins,obj.data.root_quat_w],dim=-1)
            sim=robot.data.body_pos_w[:,tracked_ids]-raw.scene.env_origins[:,None,:]
            target=ref["global_keypts"][:,HOI_BODY_KEYPT_IDXS]
            world=(sim-target).norm(dim=-1).mean(-1)*100
            aligned=((sim-sim[:,:1])-(target-target[:,:1])).norm(dim=-1).mean(-1)*100
            distance=(objects[:,:3]-ref["object_poses"][:,:3]).norm(dim=-1)*100
            cosine=(objects[:,3:]*ref["object_poses"][:,3:]).sum(-1).abs().clamp(0,1)
            angle=2*torch.acos(cosine)*180/torch.pi
            hand=(robot.data.joint_pos[:,finger_ids]-ref["finger_pos"]).abs().mean(-1)
            metrics=torch.stack([world,aligned,distance,angle,hand],dim=-1).cpu().numpy()
            q=actual.cpu().numpy();o=objects.cpu().numpy()
            times=(raw.episode_length_buf*raw.step_dt).cpu().numpy()
            for i in range(6):
                if active[i]:
                    rows[i].append((float(times[i]),q[i].copy(),o[i].copy(),metrics[i].copy()))

        with torch.inference_mode():
            capture()
            raw._tracker_review_observer=capture
            for step in range(int(np.ceil(float(raw.motion_lib._motion_lengths.max())/raw.step_dt))+5):
                actions=policy(obs)
                if not torch.isfinite(actions).all():
                    raise ValueError("Nonfinite policy action")
                obs,_,dones,_=env.step(actions)
                ended=dones.cpu().numpy().astype(bool)&active
                for i in np.flatnonzero(ended):
                    active[i]=False
                    mid=motion_ids[i]
                    clip=raw.motion_lib.manifest["clips"][mid]["clip"]
                    data=rows[i]
                    ts=np.array([x[0] for x in data]);q=np.stack([x[1] for x in data])
                    objects=np.stack([x[2] for x in data]);values=np.stack([x[3] for x in data])
                    assert np.all(np.diff(ts)>0) and all(np.isfinite(x).all() for x in (ts,q,objects,values))
                    file=args.output/f"tracker6_{label}_m{mid+1}.npz"
                    np.savez(file,time=ts,qpos=q,object_pose_wxyz=objects,joint_names=np.array(joint_names),
                        metrics=values,metric_names=np.array(["world_mpjpe_cm","root_aligned_mpjpe_cm",
                            "object_error_cm","object_orientation_error_deg","finger_mae_rad"]))
                    terms=[n for n in raw.termination_manager.active_terms if raw.termination_manager.get_term(n)[i].item()]
                    entry=dict(label=label,clip=clip,motion=mid+1,frames=len(ts),duration_s=float(ts[-1]),
                        reference_duration_s=float(raw.motion_lib._motion_lengths[mid]),termination=terms,
                        data=file.name,data_sha256=digest(file),
                        mean=dict(zip(["world_mpjpe_cm","root_aligned_mpjpe_cm","object_error_cm",
                                       "object_orientation_error_deg","finger_mae_rad"],map(float,values.mean(0)))))
                    report["cases"].append(entry)
                    save()
                    print("EPISODE_RECORDED",label,clip,len(ts),terms,flush=True)
                if not active.any():
                    break
                if step%100==0:
                    print("EVAL_PROGRESS",label,step,"active",int(active.sum()),flush=True)
        raw._tracker_review_observer=None
        if active.any():
            raise ValueError("Evaluation bound reached before all first episodes terminated")
        report.setdefault("checkpoints",{})[label]=dict(path=str(checkpoint),sha256=digest(checkpoint))
        save()
    report.update(complete=True,finished=time.time())
    save()
    print("TRACKER_EVALUATION_COMPLETE",flush=True)
except SystemExit as e:
    if e.code or not report.get("complete"):
        raise
except BaseException:
    report.update(error=traceback.format_exc(),finished=time.time())
    print(report["error"],flush=True)
    save()
    raise
finally:
    if env is not None:
        env.close()
    app.close()
