"""Compare actual USD hand collision vertices in body frames to MuJoCo shapes.

Uses primitive/mesh points and complete transforms, not USD bounding-box caches.
Support-function differences are sampled shape diagnostics, not a force test.
"""
import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from .reference_diagnostics import RegisteredModel,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['references','native-audit','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();audit=json.loads(a.native_audit.read_text());stage=Usd.Stage.Open(audit['robot_usd']);cache=UsdGeom.XformCache()
    manifest=json.loads((a.references/'manifest.json').read_text());model=RegisteredModel(a.references,manifest['clips'][0]);clock,Q,objects,names=model.load();model.pose(Q[0],objects[0],names,collisions=False)
    root=stage.GetDefaultPrim();body_names={model.m.body(b).name for b in range(model.m.nbody)};native={};sources={}
    for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetAttribute('physics:collisionEnabled').Get() is False:continue
        ancestors=[x for x in str(prim.GetPath()).split('/') if x in body_names]
        if not ancestors:continue
        name=ancestors[-1]
        if not ('_hand_' in name or name.endswith('_wrist_yaw_link')):continue
        body=prim
        while body.GetName()!=name:body=body.GetParent()
        transform=cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(body).GetInverse()
        if prim.IsA(UsdGeom.Mesh):points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
        elif prim.IsA(UsdGeom.Cube):points=np.array(list(product([-1.,1.],repeat=3)))*float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
        else:raise ValueError('Unimplemented native hand primitive '+str(prim.GetTypeName()))
        values=np.array([transform.Transform(Gf.Vec3d(*map(float,x))) for x in points])
        native.setdefault(name,[]).append(values);sources.setdefault(name,[]).append(str(prim.GetPath()))
    i=np.arange(256);z=1-2*(i+.5)/len(i);theta=i*np.pi*(3-np.sqrt(5));directions=np.c_[np.sqrt(1-z*z)*np.cos(theta),np.sqrt(1-z*z)*np.sin(theta),z];directions=np.r_[directions,np.eye(3),-np.eye(3)]
    rows=[]
    for name,parts in native.items():
        body=model.m.body(name).id;geoms=[g for g in range(model.m.ngeom) if model.m.geom_bodyid[g]==body and model.enabled(g)]
        if not geoms:rows.append(dict(body=name,missing_mujoco=True));continue
        world=np.concatenate([model.vertices(g) for g in geoms]);origin=model.R@model.d.xpos[body]+model.t;rotation=model.R@model.d.xmat[body].reshape(3,3)
        local=(world-origin)@rotation;points=np.concatenate(parts)
        error=abs((points@directions.T).max(0)-(local@directions.T).max(0))
        rows.append(dict(body=name,native_primitives=sources[name],native_vertices=len(points),mujoco_vertices=len(local),maximum_sampled_support_error_m=float(error.max()),native_bounds=np.array([points.min(0),points.max(0)]).tolist(),mujoco_bounds=np.array([local.min(0),local.max(0)]).tolist()))
    result=dict(complete=True,native_usd=audit['robot_usd'],native_audit_sha256=digest(a.native_audit),reference_manifest_sha256=digest(a.references/'manifest.json'),directions=len(directions),bodies=rows,method=__doc__)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print([(v['body'],round(v.get('maximum_sampled_support_error_m',-1)*1000,4)) for v in rows])


if __name__=='__main__':main()
