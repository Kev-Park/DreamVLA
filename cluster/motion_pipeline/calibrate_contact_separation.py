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
    from isaaclab.assets import RigidObjectCfg,ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sim.converters import UrdfConverterCfg
    import isaaclab.utils.math as math_utils
    from isaaclab.scene import InteractiveScene,InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.utils import configclass
    urdf=a.output/'hinged_sphere.urdf'
    urdf.write_text('''<robot name="hinged_probe"><link name="base"><inertial><mass value="1"/><inertia ixx=".001" iyy=".001" izz=".001" ixy="0" ixz="0" iyz="0"/></inertial></link><link name="finger"><inertial><origin xyz=".1 0 0"/><mass value=".05"/><inertia ixx=".000008" iyy=".000008" izz=".000008" ixy="0" ixz="0" iyz="0"/></inertial><collision><origin xyz=".1 0 0"/><geometry><sphere radius=".02"/></geometry></collision><visual><origin xyz=".1 0 0"/><geometry><sphere radius=".02"/></geometry></visual></link><joint name="hinge" type="revolute"><parent link="base"/><child link="finger"/><axis xyz="0 1 0"/><limit lower="-.5" upper="1.5" effort="3" velocity="3"/></joint></robot>''')
    @configclass
    class Scene(InteractiveSceneCfg):
        support=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Support',spawn=sim.CuboidCfg(size=(.5,.5,.1),rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.)),init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,0.,.05)))
        sphere=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Sphere',spawn=sim.SphereCfg(radius=.02,activate_contact_sensors=True,rigid_props=sim.RigidBodyPropertiesCfg(solver_position_iteration_count=8,solver_velocity_iteration_count=4,max_depenetration_velocity=1.),mass_props=sim.MassPropertiesCfg(mass=.1),collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.)),init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,0.,.121)))
        contacts=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Sphere',update_period=0.,history_length=1,track_contact_points=True,max_contact_data_count_per_prim=128,filter_prim_paths_expr=['{ENV_REGEX_NS}/Support'])
        probe=ArticulationCfg(prim_path='{ENV_REGEX_NS}/Probe',spawn=sim.UrdfFileCfg(asset_path=str(urdf.resolve()),usd_dir=str((a.output/'probe_usd').resolve()),fix_base=True,joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=15.,damping=1.25)),activate_contact_sensors=True,collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),articulation_props=sim.ArticulationRootPropertiesCfg(solver_position_iteration_count=8,solver_velocity_iteration_count=4)),init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,.15),joint_pos={'hinge':0.}),actuators={'drive':ImplicitActuatorCfg(joint_names_expr=['hinge'],effort_limit_sim=3.,velocity_limit_sim=3.,stiffness=15.,damping=1.25)})
        probe_contacts=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Probe/finger',update_period=0.,history_length=1,track_contact_points=True,max_contact_data_count_per_prim=128,filter_prim_paths_expr=['{ENV_REGEX_NS}/Support'])
    context=sim.SimulationContext(sim.SimulationCfg(dt=.005,device=a.device));scene=InteractiveScene(Scene(num_envs=4,env_spacing=2.,replicate_physics=False));context.reset();scene.reset()
    sphere=scene['sphere'];sensor=scene['contacts'];probe=scene['probe'];probe_sensor=scene['probe_contacts'];finger=probe.body_names.index('finger');forces=torch.zeros((4,1,3),device=context.device);torques=torch.zeros_like(forces);loads=torch.tensor(r['additional_downward_load_N'],device=context.device);frames=[];probe_frames=[];targets=torch.tensor([.35,.5,.8,1.2],device=context.device)[:,None]
    def separations(view):
        _,_,_,sep,counts,starts=view.get_contact_data(dt=.005)
        sep=sep.cpu().numpy().reshape(-1);counts=counts.cpu().numpy().reshape(-1);starts=starts.cpu().numpy().reshape(-1)
        return np.array([float(sep[start:start+count].min()) if count else 1. for start,count in zip(starts,counts)]),counts
    for i in range(301):
        forces[:,0,2]=-loads if i>=50 else 0.
        sphere.set_external_force_and_torque(forces,torques)
        u=max(0.,min(1.,(i-50)/100));u=u*u*u*(10+u*(-15+6*u));probe.set_joint_position_target(u*targets)
        scene.write_data_to_sim();context.step(render=False);scene.update(.005)
        _=sensor.data
        separation,counts=separations(sensor.contact_physx_view)
        gap=(sphere.data.root_pos_w[:,2]-scene['support'].data.root_pos_w[:,2]-.05-.02).cpu().numpy()
        frames.append((gap,separation,counts.copy(),sensor.data.net_forces_w[:,0].cpu().numpy().copy()))
        _=probe_sensor.data;ps,pc=separations(probe_sensor.contact_physx_view);center=probe.data.body_pos_w[:,finger]+math_utils.quat_apply(probe.data.body_quat_w[:,finger],torch.tensor([.1,0.,0.],device=context.device).expand(4,3));pgap=(center[:,2]-scene['support'].data.root_pos_w[:,2]-.05-.02).cpu().numpy();probe_frames.append((pgap,ps,pc,probe.data.joint_pos[:,0].cpu().numpy().copy()))
    gap=np.array([v[0] for v in frames]);separation=np.array([v[1] for v in frames]);counts=np.array([v[2] for v in frames]);force=np.array([v[3] for v in frames]);np.savez(a.output/'states.npz',time=np.arange(1,302)*.005,analytic_gap_m=gap,sdk_separation_m=separation,contact_counts=counts,normal_force_world_N=force)
    r['cases']=[]
    for j,load in enumerate(r['additional_downward_load_N']):
        active=counts[100:,j]>0;r['cases'].append(dict(additional_downward_load_N=load,minimum_analytic_gap_m=float(gap[100:,j].min()),minimum_sdk_separation_m=float(separation[100:,j].min()),maximum_same_sample_separation_difference_m=float(abs(separation[100:,j][active]-gap[100:,j][active]).max()),mean_normal_force_z_N=float(force[100:,j,2].mean())))
    pgap,ps,pc,pq=[np.array([v[k] for v in probe_frames]) for k in range(4)];np.savez(a.output/'articulated_states.npz',time=np.arange(1,302)*.005,analytic_gap_m=pgap,sdk_separation_m=ps,contact_counts=pc,joint_position_rad=pq);r['articulated_cases']=[]
    for j,target in enumerate(targets[:,0].cpu().tolist()):
        active=pc[100:,j]>0;r['articulated_cases'].append(dict(joint_target_rad=target,minimum_analytic_gap_m=float(pgap[100:,j].min()),minimum_sdk_separation_m=float(ps[100:,j].min()),maximum_same_sample_separation_difference_m=float(abs(ps[100:,j][active]-pgap[100:,j][active]).max())))
    r['complete']=True;save();print('CONTACT_SEPARATION_CALIBRATION',r['cases'],flush=True)
except BaseException:
    r['error']=traceback.format_exc();save();raise
finally:
    if 'context' in locals():
        context.clear_all_callbacks();context.clear_instance()
    if app is not None:app.close(wait_for_replicator=False)
    subprocess.run([sys.executable,str(slots),'release','--owner',owner,'--gpu',str(a.gpu)],check=True)
