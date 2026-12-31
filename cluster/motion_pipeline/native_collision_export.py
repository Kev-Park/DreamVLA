"""Read the live cooked collision hulls without changing the simulation stage."""
import hashlib,json,traceback
from pathlib import Path


def export_native_hand_hulls(env,output):
    import numpy as np
    import omni.usd
    from omni.physx import get_physx_cooking_interface
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
    stage=omni.usd.get_context().get_stage();cache=UsdGeom.XformCache();cooking=get_physx_cooking_interface();rows=[];errors=[]
    root=stage.GetPrimAtPath('/World/envs/env_0/Robot');assert root.IsValid()
    robot=Path(env.cfg.scene.robot.spawn.usd_path).resolve()
    for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.IsA(UsdGeom.Mesh):continue
        body=prim
        while body.IsValid() and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
        if not body.IsValid() or not ('_hand_' in body.GetName() or body.GetName().endswith('_wrist_yaw_link')):continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
        paths=[str(prim.GetPath())]
        if prim.IsInstanceProxy():paths.append(str(prim.GetPrimInPrototype().GetPath()))
        try:
            count=0;key=None
            for path in paths:
                count=cooking.get_nb_convex_mesh_data(path)
                if count:key=path;break
            assert count>0,'No live cooked hull for '+str(prim.GetPath())
            transform=cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(body).GetInverse();hulls=[]
            for index in range(count):
                data=cooking.get_convex_mesh_data(key,index);assert data['num_polygons']>0
                vertices=np.array([transform.Transform(Gf.Vec3d(*map(float,v))) for v in data['vertices']]);assert vertices.ndim==2 and vertices.shape[1]==3 and np.isfinite(vertices).all()
                hulls.append(dict(vertices_body=vertices.tolist(),polygons=int(data['num_polygons'])))
            api=PhysxSchema.PhysxCollisionAPI(prim)
            rows.append(dict(body=body.GetName(),source_prim=str(prim.GetPath()),cooking_lookup=key,approximation=UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get(),contact_offset_m=api.GetContactOffsetAttr().Get(),rest_offset_m=api.GetRestOffsetAttr().Get(),hulls=hulls))
        except Exception:errors.append(dict(prim=str(prim.GetPath()),error=traceback.format_exc()))
    report=dict(schema='native_cooked_hand_collision_v1',complete=bool(rows) and not errors,method=__doc__,native_robot=str(robot),native_robot_sha256=hashlib.sha256(robot.read_bytes()).hexdigest(),coordinate_frame='Owning rigid-body local frame, including the source mesh-to-body transform',stage_not_modified=True,rows=rows,errors=errors,training_gate_passed=False)
    path=Path(output)/'native_cooked_hand_geometry.json';path.write_text(json.dumps(report,indent=2));print('NATIVE_COOKED_HAND_HULLS',report['complete'],len(rows),len(errors),flush=True)
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),complete=report['complete'],meshes=len(rows),errors=len(errors))
