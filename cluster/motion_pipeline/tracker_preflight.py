"""Check imported scene bindings, native reference playback and hand control."""
import argparse
import json
import os
import subprocess
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--assets",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
os.environ["HS_RECONSTRUCTION_ASSETS"]=str(args.assets.resolve())
args.enable_cameras=True
launcher=AppLauncher(args)
app=launcher.app
env=None
try:
    import cv2
    import gymnasium as gym
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from pxr import PhysxSchema, UsdPhysics
    import isaaclab_tasks
    import isaaclab.sim as sim
    from isaaclab.sensors import CameraCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from vla_sonic.digit_control import FINGER_NAMES, closure_residual_targets
    from vla_sonic.physics_overrides import apply_sonic_physics_overrides, apply_hand_gain_override
    from vla_sonic.robot_29dof import apply_29dof_waist_override
    from isaaclab_tasks.manager_based.interactive_motion_tracking.g1.reconstruction_env import reference

    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,training_started=False,checks=[])
    def save():
        (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    save()
    cfg=parse_env_cfg("Isaac-Motion-Tracking-Reconstruction-v0",device=args.device,num_envs=6)
    cfg.seed=0
    apply_sonic_physics_overrides(cfg)
    apply_hand_gain_override(cfg)
    apply_29dof_waist_override(cfg)
    cfg.scene.camera=CameraCfg(prim_path="{ENV_REGEX_NS}/ReviewCamera",height=480,width=610,
        spawn=sim.PinholeCameraCfg(focal_length=26.6,horizontal_aperture=20.955,
                                  clipping_range=(.025,30.)),update_period=0.)
    env=gym.make("Isaac-Motion-Tracking-Reconstruction-v0",cfg=cfg).unwrapped
    env.reset()
    robot,obj=env.scene["robot"],env.scene["object"]
    camera=env.scene["camera"]
    body_idx=[robot.joint_names.index(n) for n in env.motion_lib.joint_names]
    finger_idx=[robot.joint_names.index(n) for n in FINGER_NAMES]
    ref=reference(env)
    torch.testing.assert_close(robot.data.joint_pos[:,body_idx],ref["dof_pos"],atol=1e-5,rtol=0)
    torch.testing.assert_close(robot.data.joint_pos[:,finger_idx],ref["finger_pos"],atol=1e-5,rtol=0)
    torch.testing.assert_close(robot.data.root_pos_w-env.scene.env_origins,ref["root_pos"],atol=1e-4,rtol=0)
    torch.testing.assert_close(obj.data.root_pos_w-env.scene.env_origins,ref["object_poses"][:,:3],atol=1e-4,rtol=0)
    limits=robot.data.joint_pos_limits[:,finger_idx]
    commands=closure_residual_targets(ref["finger_pos"],torch.zeros((6,6),device=env.device),
                                      limits[...,0],limits[...,1])
    torch.testing.assert_close(commands,ref["finger_pos"],atol=1e-5,rtol=0)
    report["reset_mapping"]="body29, fingers14, robot and free-object world poses matched"
    report["motion_frames"]=env.motion_lib._motion_num_frames.cpu().tolist()
    report["motion_durations_s"]=env.motion_lib._motion_lengths.cpu().tolist()
    report["observation_shapes"]={k:list(v.shape) for k,v in env.observation_manager.compute().items()}
    report["body_action_joints"]=env.action_manager.get_term("joint_pos")._joint_names
    report["finger_action_joints"]=[env.action_manager.get_term(s+"_hand_action")._joint_names for s in ("left","right")]
    doc=json.loads(args.assets.read_text())
    masses=obj.data.default_mass.reshape(-1).cpu().numpy()
    expected=np.array([c["mass_kg"] for c in doc["clips"]])[env.motion_ids.cpu().numpy()]
    np.testing.assert_allclose(masses,expected,atol=1e-4,rtol=0)
    report["object_masses_kg"]=masses.tolist()
    report["finger_weight"]=cfg.rewards.tracking_fingers.weight
    report["object_weight"]=cfg.rewards.object_tracking.weight
    save()
    for i,clip in enumerate(env.motion_lib.manifest["clips"]):
        env_id=int((env.motion_ids==i).nonzero()[0,0])
        ids=torch.tensor([env_id],device=env.device)
        sources=clip["capture_inputs"]
        audit,=[Path(f) for f in sources if Path(f).name=="audit.json"]
        video,=[Path(f) for f in sources if Path(f).name==clip["clip"]+".mov"]
        registration=json.loads(audit.read_text())["camera"]
        C=np.array(registration["position"])
        V=np.array(registration["camera_to_world_rotation"])
        K=np.array(registration["intrinsics"])
        focal=float(K[0,0]/(K[0,2]*2)*20.955)
        Kscaled=K.copy()
        Kscaled[:2,:]*=.5
        camera.set_intrinsic_matrices(Kscaled[None].astype(float),
                                       focal_length=focal,env_ids=ids)
        rows=[]
        total=clip["frames"]
        alt=C+.85*V[:,0]+[0,0,.3]
        aim=env.motion_lib.transl[i,:total].mean(0).cpu().numpy()-alt
        aim/=np.linalg.norm(aim)
        right=np.cross(aim,[0,0,1.])
        right/=np.linalg.norm(right)
        altV=np.column_stack([right,np.cross(aim,right),aim])
        for frame in (0,total//2,total-1):
            ids=torch.tensor([env_id],device=env.device)
            state=env.motion_lib.get_motion_state(torch.tensor([i],device=env.device),
                                                 torch.tensor([frame/30],device=env.device))
            positions=robot.data.joint_pos[ids].clone()
            positions[:,body_idx]=state["dof_pos"]
            positions[:,finger_idx]=state["finger_pos"]
            robot.write_joint_state_to_sim(positions,torch.zeros_like(positions),env_ids=ids)
            robot.set_joint_position_target(positions,env_ids=ids)
            q=torch.cat([state["root_pos"]+env.scene.env_origins[ids],state["root_rot"]],-1)
            robot.write_root_pose_to_sim(q,env_ids=ids)
            op=state["object_poses"].clone()
            op[:,:3]+=env.scene.env_origins[ids]
            obj.write_root_pose_to_sim(op,env_ids=ids)
            env.sim.forward()
            encoded=subprocess.check_output([
                "ffmpeg","-v","error","-threads","1","-i",str(video),
                "-vf",f"select=eq(n\\,{frame})","-frames:v","1","-threads","1",
                "-f","image2pipe","-vcodec","png","-"],timeout=30)
            image=cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Missing source frame")
            panels=[cv2.resize(image,(610,480))]
            for pos,rot in ((C,V),(alt,altV)):
                xyz=pos+env.scene.env_origins[env_id].cpu().numpy()
                quat=Rotation.from_matrix(rot@np.diag([1,-1,-1])).as_quat()[[3,0,1,2]]
                camera.set_world_poses(torch.tensor(xyz[None],device=env.device,dtype=torch.float32),
                                      torch.tensor(quat[None],device=env.device,dtype=torch.float32),
                                      convention="opengl",env_ids=ids)
                env.sim.render()
                env.sim.render()
                camera.update(0.,force_recompute=True)
                rgb=camera.data.output["rgb"][env_id,:,:,:3].cpu().numpy()
                if np.std(rgb)<1:
                    raise ValueError("Reconstruction camera is blank")
                panels.append(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            rows.append(np.hstack(panels))
        cv2.imwrite(str(args.output/(clip["clip"]+".jpg")),np.vstack(rows))
        report["checks"].append(dict(clip=clip["clip"],frames=[0,total//2,total-1],source=str(audit)))
        save()
    report["complete"]=True
    report["physics_validation"]=False
    save()
except BaseException:
    error=traceback.format_exc()
    print(error,flush=True)
    if "report" in globals():
        report["error"]=error
        save()
    raise
finally:
    if env is not None:
        env.close()
    app.close()
