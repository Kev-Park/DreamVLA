"""Replace only numerically cuboidal convex meshes with equivalent USD cubes.

Thin PhysX convex meshes can fail support despite correct displayed bounds.
Recognize the eight corners in any local basis, preserve placement/materials,
and record numerical vertex error. Arbitrary meshes are left untouched.
"""
import argparse,copy,json
from itertools import combinations,product
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def oriented_box(points):
    points=np.asarray(points,dtype=float)
    if points.shape!=(8,3):return None
    center=points.mean(0);span=float(np.linalg.norm(np.ptp(points,axis=0)));tol=max(1e-6,span*2e-6);best=None
    def consider(B):
        nonlocal best
        B=B.copy()
        if np.linalg.det(B)<0:B[:,0]*=-1
        local=(points-center)@B;low,high=local.min(0),local.max(0);half=(high-low)/2;origin=center+B@((low+high)/2)
        corners=np.array(list(product([-1.,1.],repeat=3)))*half@B.T+origin
        distances=np.linalg.norm(corners[:,None,:]-points[None,:,:],axis=-1)
        error=max(float(distances.min(0).max()),float(distances.min(1).max()))
        if error<=tol and (best is None or error<best[3]):best=(origin,half,B,error)
    consider(np.eye(3))
    # Long-axis evidence avoids amplifying micrometre vertex noise along a very
    # thin edge into a rotation of an otherwise rectangular tabletop.
    consider(np.linalg.svd(points-center,full_matrices=False)[2].T)
    edges=points[1:]-points[0]
    for ids in combinations(range(7),3):
        E=edges[list(ids)].T;length=np.linalg.norm(E,axis=0)
        if length.min()<1e-7:continue
        B=E/length
        if np.max(abs(B.T@B-np.eye(3)))>1e-3:continue
        U,_,V=np.linalg.svd(B);B=U@V
        consider(B)
    return best


def main():
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);doc=json.loads(a.assets.read_text());new=copy.deepcopy(doc);rows=[]
    scope=doc.get('primitive_repair_scope')
    if scope is None:raise ValueError('Declare primitive_repair_scope per clip; unrelated contact geometry must remain unchanged')
    for c in new['clips']:
        source=Path(c['room']);folder=a.output/c['clip'];folder.mkdir();path=folder/'room.usda'
        original=Usd.Stage.Open(str(source));original.Export(str(path));stage=Usd.Stage.Open(str(path));changes=[]
        for prim in Usd.PrimRange(stage.GetDefaultPrim()):
            if str(prim.GetPath()) not in scope.get(c['clip'],[]):continue
            if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
            if prim.GetAttribute('physics:collisionEnabled').Get() is False:continue
            mesh=UsdGeom.Mesh(prim);points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float);box=oriented_box(points)
            if box is None:continue
            center,half,B,error=box;old=UsdGeom.Xformable(prim).GetLocalTransformation();M=np.eye(4);M[:3,:3]=np.diag(half)@B.T;M[3,:3]=center
            transform=Gf.Matrix4d(M.tolist())*old
            prim.SetTypeName('Cube');prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
            for name in ['physics:approximation','points','faceVertexCounts','faceVertexIndices','subdivisionScheme','normals','extent']:
                prim.RemoveProperty(name)
            cube=UsdGeom.Cube(prim);cube.CreateSizeAttr(2.)
            xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.AddTransformOp().Set(transform)
            # Check authored cube vertices in the original parent frame.
            actual=np.array([transform.Transform(Gf.Vec3d(*v)) for v in product([-1.,1.],repeat=3)])
            expected=np.array([old.Transform(Gf.Vec3d(*map(float,v))) for v in points]);distance=np.linalg.norm(actual[:,None,:]-expected[None,:,:],axis=-1)
            parent_error=max(float(distance.min(0).max()),float(distance.min(1).max()));assert parent_error<max(2e-6,np.linalg.norm(np.ptp(expected,axis=0))*3e-6)
            changes.append(dict(prim=str(prim.GetPath()),mesh_local_error_m=error,parent_frame_error_m=parent_error,center=center.tolist(),half_extent=half.tolist(),orientation=B.tolist()))
        stage.GetRootLayer().Save();c['room']=str(path.resolve());rows.append(dict(clip=c['clip'],source_room=str(source),source_sha256=digest(source),new_room=str(path),new_sha256=digest(path),changes=changes))
        print('PRIMITIVE_COLLIDER_REPAIR',c['clip'],len(changes),max([0.]+[v['parent_frame_error_m'] for v in changes]),flush=True)
    new['primitive_collider_repair']=dict(report=str((a.output/'report.json').resolve()),parent_assets=str(a.assets.resolve()),parent_assets_sha256=digest(a.assets))
    (a.output/'bundle.json').write_text(json.dumps(new,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,physics_validated=False,method=__doc__,clips=rows),indent=2))


if __name__=='__main__':main()
