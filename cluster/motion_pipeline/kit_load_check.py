"""Estimate motion-dependent grip margins from measured, loaded hand patches.

Forces, contact centroids and joint kinematics come from the native acquisition
trace. The patch model is a one-point-per-link approximation. We solve on
uniformly spaced, unsupported frames. The LP is a ranking diagnostic only.
"""
from pathlib import Path
import argparse,json,re
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog
import mujoco as mj

from .reference_diagnostics import RegisteredModel,digest
from .contact_score import supports


def inertial(path):
    # The scene exporter writes a literal native MassAPI in the object layer.
    text=Path(path).read_text()
    def prop(key):
        match,=re.findall(r"physics:"+key+r" = \(([^)]+)\)",text)
        return np.fromstring(match,sep=",")
    mass=float(re.findall(r"physics:mass = ([^\n]+)",text)[0])
    axes=Rotation.from_quat(prop("principalAxes")[[1,2,3,0]]).as_matrix()
    return mass,prop("centerOfMass"),axes@np.diag(prop("diagonalInertia"))@axes.T


def demand(poses,dt,mass,offset,inertia):
    # Express linear and angular quantities in the same world basis.
    rot=Rotation.from_quat(poses[:,[4,5,6,3]])
    center=poses[:,:3]+rot.apply(offset)
    half=min(15,len(center)//2-1)
    accel=savgol_filter(center,2*half+1,3,deriv=2,delta=dt,axis=0)
    omega=(rot[1:]*rot[:-1].inv()).as_rotvec()/dt
    omega=np.r_[omega[:1],.5*(omega[1:]+omega[:-1]),omega[-1:]]
    alpha=savgol_filter(omega,2*half+1,3,deriv=1,delta=dt,axis=0)
    vel=savgol_filter(omega,2*half+1,3,axis=0)
    I=rot.as_matrix()@inertia@rot.as_matrix().transpose(0,2,1)
    apply=lambda x:np.einsum("tij,tj->ti",I,x)
    return center,np.c_[mass*(accel+[0,0,9.81]),apply(alpha)+np.cross(vel,apply(vel))]


def patch_frame(m, q, obj, names, fingers, positions, forces, center, wrench, mu):
    m.pose(q,obj,names)
    dofs=m.m.jnt_dofadr[[m.m.joint(n).id for n in names[-14:]]]
    columns=[]
    torque=[]
    links=[]
    for k,name in enumerate(fingers):
        normal=forces[k]
        size=np.linalg.norm(normal)
        if size<.1 or not np.isfinite(positions[k]).all():continue
        normal=normal/size
        u=np.cross(normal,np.eye(3)[np.argmin(abs(normal))])
        u/=np.linalg.norm(u)
        v=np.cross(normal,u)
        a=np.arange(8)*np.pi/4
        rays=normal+mu*(np.cos(a)[:,None]*u+np.sin(a)[:,None]*v)
        arm=positions[k]-center
        columns.extend(np.c_[rays,np.cross(arm,rays)])
        links.append(name)
        J=np.zeros((3,m.m.nv))
        mj.mj_jac(m.m,m.d,J,None,m.R.T@(positions[k]-m.t),m.m.body(name).id)
        torque.extend(rays@m.R@J[:,dofs])
    if not links:return dict(contacts=[],feasible=False,within_effort=False)
    W=np.array(columns).T
    H=np.array(torque).T
    # Minimize peak (absolute) finger effort. All forces are unilateral.
    # Include static bias. Neither substrate compliance nor inertial forces
    # on the fingers are recovered by this proxy.
    bias=m.d.qfrc_bias[dofs]
    U=np.c_[np.r_[H,-H],-np.ones(2*len(dofs))]
    res=linprog(np.r_[np.full(W.shape[1],1.e-7),1.],A_ub=U,b_ub=np.r_[-bias,bias],
                A_eq=np.c_[W,np.zeros(6)],b_eq=wrench,bounds=(0,None),method="highs")
    if not res.success:return dict(contacts=links,feasible=False,within_effort=False)
    tau=float(res.x[-1])
    return dict(contacts=links,feasible=True,min_peak_Nm=tau,within_effort=tau<=3.)


def audit(folder,refs,c,bundle,proof):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    probe=Path(proof["probe_report"]["path"])
    assert digest(probe)==proof["probe_report"]["sha256"]
    doc=json.loads(probe.read_text())
    file=probe.parent/proof["case_data"]
    assert digest(file)==proof["raw_data_sha256"]
    with np.load(file) as z:
        time=z["time"]
        x=z["qpos"]
        bodies=doc["contact_filter_bodies"]
        force=z["object_hand_force"]
        point=z["object_robot_contact_position"][:,:len(bodies)]
        measured=z["object_pose_wxyz"]
        target=z["reference_object"]
        finger=z["finger_torque"]
        support=z["object_environment_contact_force"][:,2]>.1*c["mass_kg"]*9.81
        native=z["native_contact_min_separation"]
        np.testing.assert_array_equal(z["joint_names"],names)
        # Lookup the physical hand frames for the contact record.
        link_idx=[doc["native_link_names"].index(k) for k in bodies]
        ph=z["native_link_position"][:,link_idx]
        wrists=z["native_link_position"][:,[doc["native_link_names"].index(s+"_wrist_yaw_link") for s in ("left","right")]]
        wr=z["native_link_quaternion_wxyz"][:,[doc["native_link_names"].index(s+"_wrist_yaw_link") for s in ("left","right")]]
    mass,offset,inertia=inertial(bundle["object"])
    assert abs(mass-c["mass_kg"])<1e-5
    dt=float(np.median(np.diff(time)))
    center,wrench=demand(measured,dt,mass,offset,inertia)
    td,required=demand(target,dt,mass,offset,inertia)
    ok=(target[:,2]-target[0,2]>.01)&~supports(m,names,q,obj)(target)&(time<=t[-1])
    assert ok.any()
    eligible=np.flatnonzero(ok&~support)
    ri=Rotation.from_quat(measured[:,[4,5,6,3]]).inv().as_matrix()
    # Use measured object-local hand placement to retain the grasp while
    # keeping the independent registered object motion as the goal.
    transform=lambda a:np.einsum("tij,tkj->tki",ri,a-measured[:,None,:3])
    patch=transform(point)
    marked=(np.linalg.norm(force,axis=2)>.1)&np.isfinite(patch).all(axis=2)
    w_axes=Rotation.from_quat(wr[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(time),2,3,3)
    local_axes=ri[:,None]@w_axes
    pick=np.searchsorted(time,t).clip(0,len(time)-1)
    path=folder/(c["clip"]+".npz")
    np.savez(path,time=t,body_names=np.array(bodies),object_local_xyz=transform(ph)[pick],
             wrist_xyz=transform(wrists)[pick],wrist_axes=local_axes[pick],
             contact_position=np.nan_to_num(patch[pick]),contact_mask=marked[pick],
             contact_fraction=savgol_filter(marked.astype(float),21,2,axis=0).clip(0,1)[pick],
             carry=ok[pick],target_object_pose=obj)
    available=[]
    for i in eligible[np.linspace(0,len(eligible)-1,32,dtype=int)]:
        desired_rot=Rotation.from_quat(target[i,[4,5,6,3]]).as_matrix()
        delta=ri[i].T@desired_rot.T
        # Project the demand for demonstrated transport onto the observed
        # orientation. Gravity stays vertical.
        f=required[i,:3]
        gravity=np.array([0,0,mass*9.81])
        demand_here=np.r_[delta@(f-gravity)+gravity,delta@required[i,3:]]
        args=(m,x[i],measured[i],names,bodies,point[i],force[i],center[i])
        rows=[patch_frame(*args,demand_here,mu) for mu in (1.,.5)]
        available.append(dict(time_s=float(time[i]),mu1=rows[0],mu05=rows[1],
                              recorded_peak_Nm=float(abs(finger[i]).max()),required_world_wrench=demand_here.tolist()))
    stats={k:sum(int(r[k]["within_effort"]) for r in available) for k in ("mu1","mu05")}
    stats.update(frames=len(available),peak_demand_N=float(np.linalg.norm(required[ok,:3],axis=1).max()),
                 fraction_effort_cap=float((abs(finger[ok]).max(1)>=2.999).mean()),
                 unsupported_fraction=float((~support[ok]).mean()))
    return dict(clip=c["clip"],mass_kg=mass,center_of_mass=offset.tolist(),input_sha256=digest(file),
                object_sha256=digest(bundle["object"]),record=path.name,record_sha256=digest(path),
                stats=stats,frames=available)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    bundle=json.loads(a.bundle.read_text())
    proof=Path(bundle["full_pickup_validation"]["path"])
    assert digest(proof)==bundle["full_pickup_validation"]["sha256"]
    evidence=json.loads(proof.read_text())
    refs=Path(bundle["reference_dir"])
    report=dict(scope=__doc__,manifest_sha256=digest(refs/"manifest.json"),clips=[],
                limitations="Contact centers are aggregate per rigid link. Ignore soft contact area, palm and finger inertial demand. Sampled 32 unsupported instants, not all physics steps. Effort bound is necessary only. No policy outcome inferred.")
    for c in json.loads((refs/"manifest.json").read_text())["clips"]:
        asset,=[x for x in bundle["clips"] if x["clip"]==c["clip"]]
        source,=[x for x in evidence["clips"] if x["clip"]==c["clip"]]
        assert source["reference_sha256"]==c["reference_sha256"]
        row=audit(a.output,refs,c,asset,source)
        report["clips"].append(row)
        print(c["clip"],row["stats"],flush=True)
    report["complete"]=True
    (a.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
