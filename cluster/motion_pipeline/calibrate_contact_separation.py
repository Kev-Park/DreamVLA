"""Compare SDK contact separation with an analytical sphere/box surface gap.

Measurement diagnostic only. No reconstruction, tracker or training parameters
are modified, and this fixture cannot qualify a motion or change a gate.
"""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);AppLauncher.add_app_launcher_args(p);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False);slots=Path(__file__).resolve().parents[1]/'gpu_slots.py';owner=str(os.getpid());app=None
r=dict(complete=False,method=__doc__,started_unix=time.time(),physics_dt_s=.005,sphere_radius_m=.02,sphere_mass_kg=.1,support_top_m=.1,additional_downward_load_N=[0.,1.,5.,20.],training_gate_passed=False)
def save():(a.output/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False))
save()
selected=subprocess.check_output([sys.executable,str(slots),'reserve','--owner',owner,'--count','1','--mb','12000','--gpu',str(a.gpu)],text=True).strip();assert selected==str(a.gpu)
try:
    launcher=AppLauncher(a);app=launcher.app
    import numpy as np,torch
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveScene,InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.utils import configclass
    @configclass
    class Scene(InteractiveSceneCfg):
        support=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Support',spawn=sim.CuboidCfg(size=(.5,.5,.1),rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.)),init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,0.,.05)))
        sphere=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Sphere',spawn=sim.SphereCfg(radius=.02,activate_contact_sensors=True,rigid_props=sim.RigidBodyPropertiesCfg(solver_position_iteration_count=8,solver_velocity_iteration_count=4,max_depenetration_velocity=1.),mass_props=sim.MassPropertiesCfg(mass=.1),collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.)),init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,0.,.121)))
        contacts=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Sphere',update_period=0.,history_length=1,track_contact_points=True,max_contact_data_count_per_prim=128,filter_prim_paths_expr=['{ENV_REGEX_NS}/Support'])
    context=sim.SimulationContext(sim.SimulationCfg(dt=.005,device=a.device));scene=InteractiveScene(Scene(num_envs=4,env_spacing=2.,replicate_physics=False));context.reset();scene.reset()
    sphere=scene['sphere'];sensor=scene['contacts'];forces=torch.zeros((4,1,3),device=context.device);torques=torch.zeros_like(forces);loads=torch.tensor(r['additional_downward_load_N'],device=context.device);frames=[]
    for i in range(301):
        forces[:,0,2]=-loads if i>=50 else 0.
        sphere.set_external_force_and_torque(forces,torques)
        scene.write_data_to_sim();context.step(render=False);scene.update(.005)
        _=sensor.data
        _,_,_,sep,counts,starts=sensor.contact_physx_view.get_contact_data(dt=.005)
        sep=sep.cpu().numpy().reshape(-1);counts=counts.cpu().numpy().reshape(-1);starts=starts.cpu().numpy().reshape(-1)
        separation=np.array([float(sep[start:start+count].min()) if count else 1. for start,count in zip(starts,counts)])
        gap=(sphere.data.root_pos_w[:,2]-scene['support'].data.root_pos_w[:,2]-.05-.02).cpu().numpy()
        frames.append((gap,separation,counts.copy(),sensor.data.net_forces_w[:,0].cpu().numpy().copy()))
    gap=np.array([v[0] for v in frames]);separation=np.array([v[1] for v in frames]);counts=np.array([v[2] for v in frames]);force=np.array([v[3] for v in frames]);np.savez(a.output/'states.npz',time=np.arange(1,302)*.005,analytic_gap_m=gap,sdk_separation_m=separation,contact_counts=counts,normal_force_world_N=force)
    r['cases']=[]
    for j,load in enumerate(r['additional_downward_load_N']):
        active=counts[100:,j]>0;r['cases'].append(dict(additional_downward_load_N=load,minimum_analytic_gap_m=float(gap[100:,j].min()),minimum_sdk_separation_m=float(separation[100:,j].min()),maximum_same_sample_separation_difference_m=float(abs(separation[100:,j][active]-gap[100:,j][active]).max()),mean_normal_force_z_N=float(force[100:,j,2].mean())))
    r['complete']=True;save();print('CONTACT_SEPARATION_CALIBRATION',r['cases'],flush=True)
except BaseException:
    r['error']=traceback.format_exc();save();raise
finally:
    if app is not None:app.close()
    subprocess.run([sys.executable,str(slots),'release','--owner',owner,'--gpu',str(a.gpu)],check=True)
