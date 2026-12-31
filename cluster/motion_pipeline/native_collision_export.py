"""Read current-stage PhysX collision cooking representations without stage edits."""
import hashlib,json,traceback
from pathlib import Path


def export_native_hand_hulls(env,output):
    import numpy as np
    import omni.usd
    from omni.physx import get_physx_cooking_interface
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,PhysicsSchemaTools,Sdf,Gf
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
            meshes=[];key=None;attempts=[]
            for path in paths:
                if hasattr(cooking,'request_convex_collision_representation'):
                    received=[]
                    def on_result(result,convexes):
                        received.append((result.name,[dict(vertices=[list(v) for v in c.vertices],num_polygons=len(c.polygons)) for c in convexes]))
                    cooking.request_convex_collision_representation(stage_id=omni.usd.get_context().get_stage_id(),collision_prim_id=PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path)),run_asynchronously=False,on_result=on_result)
                    assert len(received)==1,'Synchronous cooking callback missing'
                    status,meshes=received[0];attempts.append(dict(path=path,result=status))
                    if status!='RESULT_VALID':meshes=[]
                else:
                    count=cooking.get_nb_convex_mesh_data(path);meshes=[cooking.get_convex_mesh_data(path,index) for index in range(count)]
                if meshes:key=path;break
            assert meshes,'No cooked representation for '+str(prim.GetPath())+': '+str(attempts)
            transform=cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(body).GetInverse();hulls=[]
            for data in meshes:
                assert data['num_polygons']>0
                vertices=np.array([transform.Transform(Gf.Vec3d(*map(float,v))) for v in data['vertices']]);assert vertices.ndim==2 and vertices.shape[1]==3 and np.isfinite(vertices).all()
                hulls.append(dict(vertices_body=vertices.tolist(),polygons=int(data['num_polygons'])))
            api=PhysxSchema.PhysxCollisionAPI(prim)
            rows.append(dict(body=body.GetName(),source_prim=str(prim.GetPath()),cooking_lookup=key,approximation=UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get(),contact_offset_m=api.GetContactOffsetAttr().Get(),rest_offset_m=api.GetRestOffsetAttr().Get(),hulls=hulls))
        except Exception:errors.append(dict(prim=str(prim.GetPath()),error=traceback.format_exc()))
    bindings=[];object_paths=env.scene['object'].root_physx_view.prim_paths;robot_paths=env.scene['robot'].root_physx_view.prim_paths
    for index,path in enumerate(object_paths):
        prim=stage.GetPrimAtPath(path);tag=prim.GetAttribute('reconstruction:clip').Get();expected=env.motion_lib.manifest['clips'][int(env.motion_ids[index])]['clip']
        bindings.append(dict(tensor_row=index,expected_clip=expected,object_prim_path=path,object_clip_tag=tag,robot_prim_path=robot_paths[index],object_clip_matches_motion=tag==expected))
    report=dict(schema='native_cooked_hand_collision_v1',complete=bool(rows) and not errors,method=__doc__,native_robot=str(robot),native_robot_sha256=hashlib.sha256(robot.read_bytes()).hexdigest(),coordinate_frame='Owning rigid-body local frame, including the source mesh-to-body transform',stage_not_modified=True,rows=rows,errors=errors,asset_bindings=bindings,asset_pairing_passed=all(v['object_clip_matches_motion'] for v in bindings),training_gate_passed=False)
    path=Path(output)/'native_cooked_hand_geometry.json';path.write_text(json.dumps(report,indent=2));print('NATIVE_COOKED_HAND_HULLS',report['complete'],len(rows),len(errors),flush=True)
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),complete=report['complete'],meshes=len(rows),errors=len(errors))
