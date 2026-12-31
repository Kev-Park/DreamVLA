"""Geometry-only diagnostics of frozen tracker references and recorded states.

No policy is executed or behavior scored. MuJoCo geometry measurements are not
PhysX contact-force measurements or a dynamic feasibility certificate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_frame_bounds(model,pose):
    """Exact axis-aligned bounds in the prop body frame, not an assumed origin."""
    inverse=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix().T;bounds=[]
    for g in model.object_geoms:
        kind=model.m.geom_type[g];size=model.m.geom_size[g]
        center=inverse@(model.R@model.d.geom_xpos[g]+model.t-pose[:3])
        axes=inverse@model.R@model.d.geom_xmat[g].reshape(3,3)
        if kind==mj.mjtGeom.mjGEOM_CYLINDER:
            extent=size[0]*np.sqrt(np.maximum(0.,1-axes[:,2]**2))+size[1]*abs(axes[:,2])
        elif kind==mj.mjtGeom.mjGEOM_CAPSULE:extent=size[0]+size[1]*abs(axes[:,2])
        elif kind==mj.mjtGeom.mjGEOM_SPHERE:extent=np.full(3,size[0])
        elif kind==mj.mjtGeom.mjGEOM_ELLIPSOID:extent=np.sqrt((axes**2)@(size**2))
        else:
            points=(model.vertices(g)-pose[:3])@inverse.T;bounds.extend([points.min(0),points.max(0)]);continue
        bounds.extend([center-extent,center+extent])
    points=np.array(bounds);return np.array([points.min(0),points.max(0)])


def calibrate_model(model,spec):
    """Bind reconstruction joint origins to independently measured native USD.

    Rotation, topology and child-frame discrepancies fail rather than being
    silently approximated. Position changes are derived from the frozen audit.
    """
    path=Path(spec['path']).expanduser();assert digest(path)==spec['sha256']
    audit=json.loads(path.read_text());assert audit['complete']
    changes=[]
    for item in audit['native_joint_frames']:
        name=Path(item['path']).name
        if name not in [model.joint(j).name for j in range(model.njnt)]:continue
        j=model.joint(name).id;b=int(model.jnt_bodyid[j]);parent=int(model.body_parentid[b])
        assert model.body(b).name==Path(item['body1'][0]).name
        assert model.body(parent).name==Path(item['body0'][0]).name
        q0=np.array(item['local_rot0']);q1=np.array(item['local_rot1'])
        rotation=Rotation.from_quat(q0[[1,2,3,0]])*Rotation.from_quat(q1[[1,2,3,0]]).inv()
        delta=(rotation.inv()*Rotation.from_quat(model.body_quat[b][[1,2,3,0]])).magnitude()
        assert delta<1e-5,(name,'unsupported frame rotation',delta)
        assert np.linalg.norm(model.jnt_pos[j])<1e-7
        position=np.array(item['local_pos0'])-rotation.apply(item['local_pos1'])
        if np.linalg.norm(position-model.body_pos[b])>1e-6:
            changes.append(dict(joint=name,previous=model.body_pos[b].copy().tolist(),native=position.tolist()))
            model.body_pos[b]=position
    return changes


def native_hand_proxy(spec,original,document):
    """Use exported native hull vertices for geometry only; preserve inertial data."""
    assert document['complete'] and document['schema']=='native_cooked_hand_collision_v1'
    grouped={}
    for row in document['rows']:grouped.setdefault(row['body'],[]).extend(row['hulls'])
    for i,(body_name,hulls) in enumerate(grouped.items()):
        body=original.body(body_name).id
        ids=[g for g in range(original.ngeom) if original.geom_bodyid[g]==body and (original.geom_contype[g] or original.geom_conaffinity[g])]
        assert len(ids)>=len(hulls)>0,('Native hull count exceeds available source collider slots',body_name)
        contype=int(np.bitwise_or.reduce(original.geom_contype[ids]));conaffinity=int(np.bitwise_or.reduce(original.geom_conaffinity[ids]))
        for j,gid in enumerate(ids):
            geom=spec.geom(original.geom(gid).name)
            if j>=len(hulls):geom.contype=0;geom.conaffinity=0;geom.rgba[3]=0.;continue
            vertices=np.asarray(hulls[j]['vertices_body']);assert vertices.ndim==2 and vertices.shape[1]==3 and np.isfinite(vertices).all()
            name=f'native_cooked_hand_{i}_{j}';spec.add_mesh(name=name,uservert=vertices.ravel().tolist())
            geom.type=mj.mjtGeom.mjGEOM_MESH;geom.meshname=name;geom.pos=[0.,0.,0.];geom.quat=[1.,0.,0.,0.];geom.size=[0.,0.,0.];geom.contype=contype;geom.conaffinity=conaffinity
    model=spec.compile();assert (model.nq,model.nv,model.nbody,model.ngeom)==(original.nq,original.nv,original.nbody,original.ngeom)
    for field in ['body_mass','body_inertia','body_ipos','body_iquat']:getattr(model,field)[:]=getattr(original,field)
    mj.mj_setConst(model,mj.MjData(model));return model


class RegisteredModel:
    def __init__(self, references, clip):
        self.clip = clip
        self.references = Path(references)
        def one(name):
            p, = [Path(k) for k in clip['capture_inputs'] if Path(k).name == name]
            assert digest(p) == clip['capture_inputs'][str(p)], p
            return p
        self.scene = one('scene.xml')
        rt = json.loads(one('replay_receipt.json').read_text())['rigid_transform']
        self.R, self.t = np.array(rt['rotation']), np.array(rt['translation'])
        self.m = mj.MjModel.from_xml_path(str(self.scene))
        if clip.get('planning_joint_adjacency'):
            correction=clip['planning_joint_adjacency'];assert digest(correction['path'])==correction['sha256']
            evidence=json.loads(Path(correction['path']).read_text())
            assert evidence['source_scene_sha256']==digest(self.scene)
            assert evidence['native_robot_sha256']==digest(evidence['native_robot'])
            native=json.loads(Path(clip['kinematic_calibration']['path']).read_text())['robot_usd']
            assert Path(native).resolve()==Path(evidence['native_robot']).resolve()
            spec=mj.MjSpec.from_file(str(self.scene))
            for pair in evidence['virtual_marker_joint_pairs']:
                marker,foot=pair['bodies'];body=self.m.body(marker).id;side=marker.split('_')[0]
                assert marker in [side+'_ankle_intermediate_1_link',side+'_ankle_intermediate_2_link'] and foot==side+'_ankle_roll_link'
                assert self.m.body_jntnum[body]==0 and self.m.body(self.m.body_parentid[body]).name==side+'_knee_link'
                geoms=[g for g in range(self.m.ngeom) if self.m.geom_bodyid[g]==body]
                assert geoms and all(self.m.geom_type[g]==mj.mjtGeom.mjGEOM_SPHERE and abs(self.m.geom_size[g,0]-.01)<1e-8 for g in geoms)
                assert pair['native_marker_prims']==[]
                spec.add_exclude(bodyname1=marker,bodyname2=foot)
            self.m=spec.compile()
        self.native_hand_proxy_source=clip.get('native_cooked_hand_collision')
        if self.native_hand_proxy_source:
            proxy=self.native_hand_proxy_source;assert digest(proxy['path'])==proxy['sha256'];doc=json.loads(Path(proxy['path']).read_text())
            assert digest(doc['native_robot'])==doc['native_robot_sha256']
            native=json.loads(Path(clip['kinematic_calibration']['path']).read_text())['robot_usd'];assert digest(native)==doc['native_robot_sha256'],'Native collision asset bytes differ from the calibrated robot'
            if not clip.get('planning_joint_adjacency'):spec=mj.MjSpec.from_file(str(self.scene))
            self.m=native_hand_proxy(spec,self.m,doc)
        self.calibration_changes=calibrate_model(self.m,clip['kinematic_calibration']) if clip.get('kinematic_calibration') else []
        self.m.opt.disableflags = 0
        self.d = mj.MjData(self.m)
        self.root = self.m.body('pelvis').id
        self.obj = self.m.body('demo_object').id
        self.mocap = int(self.m.body_mocapid[self.obj])
        assert self.mocap >= 0
        self.kinds = []
        for b in self.m.geom_bodyid:
            self.kinds.append('robot' if self.belongs(int(b), self.root) else
                              'object' if self.belongs(int(b), self.obj) else 'room')
        self.object_geoms = np.array([g for g,k in enumerate(self.kinds) if k == 'object' and self.enabled(g)])
        self.hands = {}
        for side in ['left','right']:
            groups = {}
            for digit in ['thumb','index','middle','palm']:
                groups[digit] = np.array([g for g,k in enumerate(self.kinds) if k == 'robot' and self.enabled(g)
                    and (f'{side}_hand_{digit}_' in self.m.body(self.m.geom_bodyid[g]).name if digit != 'palm'
                         else self.m.body(self.m.geom_bodyid[g]).name in (side+'_wrist_yaw_link',side+'_rubber_hand'))],dtype=int)
            self.hands[side] = groups
        self.ankles = {s:self.m.body(s+'_ankle_roll_link').id for s in ['left','right']}
        self.feet = {s:[g for g in range(self.m.ngeom) if self.belongs(int(self.m.geom_bodyid[g]),b) and self.enabled(g)]
                     for s,b in self.ankles.items()}

    def enabled(self,g):
        return bool(self.m.geom_contype[g] or self.m.geom_conaffinity[g])

    def belongs(self,body,owner):
        while body:
            if body == owner: return True
            body = int(self.m.body_parentid[body])
        return False

    def load(self):
        path = self.references/self.clip['reference']
        assert digest(path) == self.clip['reference_sha256']
        with np.load(path) as z:
            names = z['body_joint_names'].tolist()+z['finger_joint_names'].tolist()
            # Geometry uses desired physical poses, never compensated motor
            # targets. Native actuation reads its motor channel independently.
            finger = z['finger_physical_joint_positions'] if 'finger_physical_joint_positions' in z else z['finger_joint_positions']
            assert finger.shape==z['finger_joint_positions'].shape and np.isfinite(finger).all()
            q = np.c_[z['root_pose_wxyz'],z['body_joint_positions'],finger]
            return z['time'].copy(),q,z['object_pose_wxyz'].copy(),names

    def pose(self,q,obj,names,collisions=True):
        self.d.qpos[:3] = self.R.T@(q[:3]-self.t)
        rot = Rotation.from_matrix(self.R.T)*Rotation.from_quat(q[[4,5,6,3]])
        self.d.qpos[3:7] = rot.as_quat()[[3,0,1,2]]
        for j,name in enumerate(names):self.d.qpos[self.m.jnt_qposadr[self.m.joint(name).id]] = q[7+j]
        self.d.mocap_pos[self.mocap] = self.R.T@(obj[:3]-self.t)
        self.d.mocap_quat[self.mocap] = (Rotation.from_matrix(self.R.T)*Rotation.from_quat(obj[[4,5,6,3]])).as_quat()[[3,0,1,2]]
        if collisions:mj.mj_fwdPosition(self.m,self.d)
        else:
            mj.mj_kinematics(self.m,self.d)
            mj.mj_comPos(self.m,self.d)

    def vertices(self,g):
        from itertools import product
        typ = self.m.geom_type[g]
        if typ == mj.mjtGeom.mjGEOM_MESH:
            i = self.m.geom_dataid[g];a,n = self.m.mesh_vertadr[i],self.m.mesh_vertnum[i]
            local = self.m.mesh_vert[a:a+n]
        elif typ == mj.mjtGeom.mjGEOM_BOX:
            local = np.array(list(product((-1.,1.),repeat=3)))*self.m.geom_size[g]
        elif typ == mj.mjtGeom.mjGEOM_SPHERE:
            center=self.R@self.d.geom_xpos[g]+self.t
            return center+np.r_[np.eye(3),-np.eye(3)]*self.m.geom_size[g,0]
        else:
            raise ValueError('Unsupported sole collider '+str(self.m.geom(g).name))
        return (local@self.d.geom_xmat[g].reshape(3,3).T+self.d.geom_xpos[g])@self.R.T+self.t

    def gaps(self,geoms,distance_limit=.3):
        best = distance_limit; pair = None; witness = np.zeros(6)
        for a in geoms:
            lower = np.linalg.norm(self.d.geom_xpos[self.object_geoms]-self.d.geom_xpos[a],axis=1)
            lower -= self.m.geom_rbound[self.object_geoms]+self.m.geom_rbound[a]
            for k in np.argsort(lower):
                if lower[k] > best:break
                b = self.object_geoms[k];pts = np.zeros(6)
                value = mj.mj_geomDistance(self.m,self.d,int(a),int(b),distance_limit,pts)
                if value < best:best,pair,witness = float(value),[self.m.geom(a).name,self.m.geom(b).name],pts.copy()
        return dict(gap_m=best,pair=pair,witness_world=(witness.reshape(2,3)@self.R.T+self.t).tolist() if pair else None)

    def feet_state(self):
        out = {}
        for side,ids in self.feet.items():
            vertices = np.concatenate([self.vertices(g) for g in ids])
            # Actual collider sole, not a proxy ankle-origin height.
            sole = vertices[vertices[:,2] <= vertices[:,2].min()+.002]
            out[side] = dict(min_z_m=float(vertices[:,2].min()),sole_world=sole.mean(0).tolist(),
                             ankle_world=(self.R@self.d.xpos[self.ankles[side]]+self.t).tolist(),
                             ankle_rotation_world=(self.R@self.d.xmat[self.ankles[side]].reshape(3,3)).tolist())
        return out

    def collisions(self):
        out = []
        for c in self.d.contact:
            if c.dist >= -1e-6:continue
            a,b = int(c.geom1),int(c.geom2)
            if not self.enabled(a) or not self.enabled(b):continue
            kinds = sorted([self.kinds[a],self.kinds[b]])
            if kinds == ['room','room']:continue
            out.append(dict(category='_'.join(kinds),depth_m=float(-c.dist),
                geoms=[self.m.geom(a).name,self.m.geom(b).name],
                bodies=[self.m.body(self.m.geom_bodyid[a]).name,self.m.body(self.m.geom_bodyid[b]).name],
                world_position=(self.R@c.pos+self.t).tolist()))
        return out


def summarize(rows,clock,q):
    feet = {}
    for side in ['left','right']:
        p = np.array([r['feet'][side]['ankle_world'] for r in rows])
        z = np.array([r['feet'][side]['min_z_m'] for r in rows])
        speed = np.linalg.norm(np.diff(p[:,:2],axis=0)/np.diff(clock)[:,None],axis=1)
        supported = (z[:-1]<.012)&(z[1:]<.012)
        feet[side] = dict(ankle_xy_range_m=np.ptp(p[:,:2],axis=0).tolist(),
            maximum_xy_displacement_from_initial_m=float(np.linalg.norm(p[:,:2]-p[0,:2],axis=1).max()),
            total_supported_xy_travel_m=float(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)[supported].sum()),
            maximum_supported_speed_m_s=float(speed[supported].max()) if supported.any() else None,
            minimum_sole_z_m=float(z.min()),maximum_sole_z_m=float(z.max()),
            supported_intervals=int(supported.sum()))
    contacts = [dict(frame=i,time_s=float(clock[i]),**c) for i,r in enumerate(rows) for c in r['penetrations']]
    v = np.diff(q[:,7:],axis=0)/np.diff(clock)[:,None]
    acc = np.diff(v,axis=0)/np.diff(clock[:-1])[:,None]
    return dict(feet=feet,maximum_joint_speed_rad_s=float(abs(v).max()),maximum_joint_acceleration_rad_s2=float(abs(acc).max()),
        penetrations=dict(events=len(contacts),maximum_depth_m=max([0.]+[c['depth_m'] for c in contacts]),
                          worst=sorted(contacts,key=lambda r:r['depth_m'],reverse=True)[:25]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--references',type=Path,required=True)
    p.add_argument('--evaluation',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((a.references/'manifest.json').read_text())
    result=dict(complete=False,started=time.time(),reference_manifest_sha256=digest(a.references/'manifest.json'),clips=[],
       limitations=['MuJoCo collision model; does not certify native PhysX forces or dynamic feasibility.',
                    'Foot support is inferred only from sole height within 12 mm of global floor; source-video steps require review.',
                    '30 Hz diagnostic samples; not continuous collision detection.'],trained_policy_success_assessed=False)
    def save():(a.output/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    save()
    for clip in manifest['clips']:
        model=RegisteredModel(a.references,clip)
        clock,q,objects,names=model.load()
        cases=[('reference',clock,q,objects,names)]
        if a.evaluation:
            report=json.loads((a.evaluation/'report.json').read_text())
            for c in report['cases']:
                if c['clip'] != clip['clip']:continue
                f=a.evaluation/c['data'];assert digest(f)==c['data_sha256']
                with np.load(f) as z:cases.append((c['label'],z['time'].copy(),z['qpos'].copy(),z['object_pose_wxyz'].copy(),z['joint_names'].tolist()))
        for label,clock,q,objects,names in cases:
            rows=[]
            for i,stamp in enumerate(clock):
                model.pose(q[i],objects[i],names)
                hands={s:{digit:model.gaps(ids) for digit,ids in model.hands[s].items() if len(ids)} for s in clip['active_hands']}
                rows.append(dict(time_s=float(stamp),feet=model.feet_state(),hands=hands,penetrations=model.collisions()))
            name=clip['clip']+'_'+label
            (a.output/(name+'.json')).write_text(json.dumps(rows,allow_nan=False))
            np.savez(a.output/(name+'_feet.npz'),time=clock,**{s:np.array([r['feet'][s]['ankle_world'] for r in rows]) for s in ['left','right']})
            result['clips'].append(dict(clip=clip['clip'],label=label,samples=len(rows),**summarize(rows,clock,q)))
            save();print('AUDIT_COMPLETE',name,json.dumps(result['clips'][-1]),flush=True)
    result.update(complete=True,finished=time.time());save()


if __name__=='__main__':main()
