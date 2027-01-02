"""Owned GPU reservation and terminal receipt for reconstruction tracker jobs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode",choices=("preflight","pilot","train","evaluate","support-check","grasp-check","grasp-hold","grasp-search","pickup-check","kinematics-check","geometry-export","render"))
parser.add_argument("output",type=Path)
parser.add_argument("--gpu",type=int,help="Required for simulation. Omit for CPU-only rendering via OSMesa.")
parser.add_argument("--sonic",type=Path)
parser.add_argument("--run-dir",type=Path)
parser.add_argument("--previous-results",type=Path)
parser.add_argument("--contact-study",type=Path,help="Paired contact recording protocol for evaluation only")
parser.add_argument("--evaluation-dir",type=Path)
parser.add_argument("--native-contact-record",type=Path)
parser.add_argument("--assets",type=Path,default=Path.home()/"kevin/eval_videos/residual_tracker6_20261227/scenes_analytic_boxes/bundle.json")
parser.add_argument("--num-envs",type=int,default=768)
args=parser.parse_args()
software = args.mode=="render" and args.gpu is None
if not software and (args.gpu is None or args.gpu<0):
    parser.error("A physical GPU index is required except for software rendering.")
if args.contact_study and (args.mode!="evaluate" or args.previous_results is not None):
    parser.error("Contact studies require a fresh evaluation.")
if args.mode!='render':
    from cluster.motion_pipeline.assemble_reference_context import validate_six_scene_references
    validate_six_scene_references(json.loads(args.assets.expanduser().read_text()))
pickup_validation=None
if args.mode in ("pilot", "train"):
    from cluster.motion_pipeline.pickup_training_gate import validate
    try:pickup_validation=validate(args.assets)
    except (AssertionError,KeyError,ValueError,OSError) as error:
        parser.error(f"Training blocked: full-motion pickup evidence is incomplete, inconsistent or changed ({error}).")
repo=Path(__file__).resolve().parents[2]
args.output=args.output.expanduser().resolve()
args.output.mkdir(parents=True,exist_ok=False)
assets=args.assets.expanduser().resolve()
state=dict(pid=os.getpid(),mode=args.mode,gpu=args.gpu,started=time.time(),status="reserving",
           boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
           start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],
           revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip())
if pickup_validation:state['pickup_validation']=pickup_validation
if args.mode in ('pilot','train'):
    state['hand_reward_reference']=dict(channel='finger_physical_pos',legacy_fallback='finger_joint_positions',user_approved='2026-12-30',hand_weight=1.,object_weight=2.,motor_observation_action_law_unchanged=True)
def save():
    f=args.output/"job.json"
    t=f.with_suffix(".tmp")
    t.write_text(json.dumps(state,indent=2))
    t.replace(f)
save()
slots=repo/"cluster/gpu_slots.py"
reservation_mb=32000 if args.mode=="train" else 8000 if args.mode=="pickup-check" else 12000
if args.mode=="pickup-check":
    proposal_count=len(json.loads(assets.read_text())['pickup_probe']['profiles'])
    # Full 192-environment probes repeatedly measured about 3.5 GiB. Reserve
    # over twice that footprint; 32 GiB hid usable memory without improving
    # safety. Keep linear headroom for any future larger diagnostic bank.
    reservation_mb=max(8000,250*proposal_count)
# Full six-scene/48-environment pickup probes measured about 3.4GiB. Retain
# over twice that footprint rather than reserving 12GiB for this bounded mode.
# GPU/account reviews remain mandatory; this does not enforce or change caps.
state['reservation_mb']=0 if software else reservation_mb
if args.mode=="render":
    state['render_backend']="osmesa" if software else "egl"
save()
reserve=[sys.executable,str(slots),"reserve","--owner",str(os.getpid()),
         "--count","1","--mb",str(reservation_mb),"--gpu",str(args.gpu)]
if not software and subprocess.check_output(reserve,text=True).strip()!=str(args.gpu):
    state.update(status="no_reservation",finished=time.time())
    save()
    raise SystemExit(4)
try:
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="" if software else str(args.gpu),XLA_PYTHON_CLIENT_PREALLOCATE="false",
               OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
               PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",
               HS_RECONSTRUCTION_ASSETS=str(assets))
    for k in ("HS_OBJ_MASS","HS_HAND_STIFFNESS","HS_HAND_DAMPING","HS_HAND_EFFORT","HS_HAND_VELOCITY"):
        env.pop(k,None)
    cache=Path.home()/"kevin/.cache"
    env.update(XDG_CACHE_HOME=str(cache),XDG_CONFIG_HOME=str(cache/"config"),
               XDG_DATA_HOME=str(cache/"data"),CUDA_CACHE_PATH=str(cache/"cuda"),
               TRITON_CACHE_DIR=str(cache/"triton"))
    packages=[repo/"Training/source"/p for p in
              ("isaaclab","isaaclab_tasks","isaaclab_assets","isaaclab_rl")]
    packages.append(repo/"Training/scripts/reinforcement_learning/rsl_rl")
    env["PYTHONPATH"]=os.pathsep.join(map(str,packages))
    common=["--headless","--device","cuda:0","--kit_args",
            f"--/renderer/activeGpu={args.gpu} --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"]
    if args.mode=="geometry-export":
        command=[sys.executable,str(repo/"cluster/motion_pipeline/export_tracker_collision_geometry.py"),"--assets",str(assets),"--output",str(args.output/"geometry"),*common]
        if args.native_contact_record:command.extend(["--native-contact-record",str(args.native_contact_record)])
    elif args.mode=="support-check":
        command=[sys.executable,str(repo/"cluster/motion_pipeline/tracker_support.py"),
                 "--assets",str(assets),"--output",str(args.output/"support"),*common]
    elif args.mode in ("grasp-check","grasp-hold","grasp-search"):
        command=[sys.executable,str(repo/"cluster/motion_pipeline/tracker_grasp_fixture.py"),
                 "--assets",str(assets),"--output",str(args.output/"grasp"),
                 "--protocol","hold" if args.mode in ("grasp-hold","grasp-search") else "moving",*common]
        if args.mode=="grasp-search":command.append("--search")
    elif args.mode=="pickup-check":
        command=[sys.executable,str(repo/"cluster/motion_pipeline/tracker_pickup_probe.py"),
                 "--assets",str(assets),"--output",str(args.output/"pickup"),*common]
    elif args.mode=="kinematics-check":
        command=[sys.executable,str(repo/"cluster/motion_pipeline/tracker_fk_audit.py"),
                 "--assets",str(assets),"--output",str(args.output/"kinematics"),*common]
    elif args.mode=="render":
        if args.evaluation_dir is None:
            raise ValueError("Rendering requires an existing evaluation directory")
        if software:
            env.update(MUJOCO_GL="osmesa",PYOPENGL_PLATFORM="osmesa",
                       LP_NUM_THREADS=str(min(4,len(os.sched_getaffinity(0)))))
            env.pop("MUJOCO_EGL_DEVICE_ID",None)
        else:
            env.update(MUJOCO_GL="egl",MUJOCO_EGL_DEVICE_ID=str(args.gpu))
        command=[sys.executable,str(repo/"cluster/motion_pipeline/tracker_render.py"),
                 "--evaluation",str(args.evaluation_dir),
                 "--references",json.loads(assets.read_text())["reference_dir"],
                 "--output",str(args.output/"videos")]
    elif args.mode=="preflight":
        command=[sys.executable,str(repo/"cluster/motion_pipeline/tracker_preflight.py"),
                 "--assets",str(assets),"--output",str(args.output/"review"),*common]
    elif args.mode=="evaluate":
        if args.sonic is None or not args.sonic.is_file() or args.run_dir is None:
            raise ValueError("Evaluation requires an existing SONIC file and training run directory")
        command=[sys.executable,str(repo/"cluster/motion_pipeline/tracker_evaluate.py"),
                 "--assets",str(assets),"--output",str(args.output/"results"),
                 "--sonic",str(args.sonic),"--run-dir",str(args.run_dir),*common]
        if args.previous_results is not None:
            command.extend(["--previous-results",str(args.previous_results)])
        if args.contact_study:
            command.extend(["--contact-study",str(args.contact_study.resolve())])
    else:
        if args.sonic is None or not args.sonic.is_file():
            raise ValueError("An existing frozen SONIC checkpoint must be supplied")
        command=[sys.executable,str(repo/"Training/scripts/reinforcement_learning/rsl_rl/train_sonic_adapter.py"),
                 "--task","Isaac-Motion-Tracking-Reconstruction-v0","--waist-dof","29",
                 "--num_envs",str(6 if args.mode=="pilot" else args.num_envs),
                 "--max_iterations",str(2 if args.mode=="pilot" else 5000),
                 "--sonic-pt",str(args.sonic),"--residual-transform","additive_free",
                 "--residual-scale","0.1","--logger","tensorboard","--seed","0",
                 "--run_name","reconstruction6_perdigit_"+args.mode,*common]
    with (args.output/"worker.log").open("w") as log:
        process=subprocess.Popen(command,cwd=repo/"Training",env=env,stdout=log,stderr=subprocess.STDOUT)
        state.update(status="running",stage="rollouts" if args.mode=="evaluate" else args.mode,
                     child_pid=process.pid,command=command)
        save()
        result=process.wait()
    if args.mode=="preflight" and result==0:
        receipt=args.output/"review/report.json"
        if not receipt.is_file() or not json.loads(receipt.read_text()).get("complete"):
            result=1
    if args.mode in ("support-check","grasp-check","grasp-hold","grasp-search","pickup-check","kinematics-check","geometry-export","render") and result==0:
        receipt=args.output/({"support-check":"support/report.json","grasp-check":"grasp/report.json","grasp-hold":"grasp/report.json","grasp-search":"grasp/report.json","pickup-check":"pickup/report.json","kinematics-check":"kinematics/report.json","geometry-export":"geometry/native_cooked_hand_geometry.json","render":"videos/render.json"}[args.mode])
        if not receipt.is_file() or not json.loads(receipt.read_text()).get("complete"):
            result=1
        if args.mode=="geometry-export" and args.native_contact_record:
            query=args.output/"geometry/frozen_native_contact_query.json"
            if not query.is_file() or not json.loads(query.read_text()).get('complete'):result=1
    if args.contact_study and result==0:
        receipt=args.output/"results/report.json"
        if not receipt.is_file() or not json.loads(receipt.read_text()).get("complete"):
            result=1
    if args.mode=="evaluate" and result==0 and not args.contact_study:
        receipt=args.output/"results/report.json"
        if not receipt.is_file() or not json.loads(receipt.read_text()).get("complete"):
            result=1
        else:
            env.update(MUJOCO_GL="egl",MUJOCO_EGL_DEVICE_ID=str(args.gpu))
            render_command=[sys.executable,str(repo/"cluster/motion_pipeline/tracker_render.py"),
                "--evaluation",str(args.output/"results"),
                "--references",json.loads(assets.read_text())["reference_dir"],
                "--output",str(args.output/"videos")]
            with (args.output/"render.log").open("w") as log:
                process=subprocess.Popen(render_command,cwd=repo/"Training",env=env,stdout=log,stderr=subprocess.STDOUT)
                state.update(stage="rendering",rollouts_complete=True,child_pid=process.pid,render_command=render_command)
                save()
                result=process.wait()
            receipt=args.output/"videos/render.json"
            if result==0 and (not receipt.is_file() or not json.loads(receipt.read_text()).get("complete")):
                result=1
    state.update(status="complete" if result==0 else "failed",exit_code=result,finished=time.time())
    save()
except Exception as error:
    state.update(status="failed",error=f"{type(error).__name__}: {error}",finished=time.time())
    save()
    raise
finally:
    if not software:
        subprocess.run([sys.executable,str(slots),"release","--owner",str(os.getpid()),
                        "--gpu",str(args.gpu)],check=True)
if state.get("exit_code",0):
    raise SystemExit(state["exit_code"])
