"""Export simulation colliders from the registered editable room receipts."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

def exact_box(points):
    """Recognize a compiled cuboid hull without approximating arbitrary meshes."""
    if len(points)!=8:return None
    from itertools import product
    low,high=points.min(0),points.max(0)
    center=(low+high)/2;half=(high-low)/2
    if min(half)<=0:return None
    corners=np.array(list(product((-1.,1.),repeat=3)))*half+center
    distance=np.linalg.norm(points[:,None,:]-corners[None,:,:],axis=-1)
    error=max(float(distance.min(0).max()),float(distance.min(1).max()))
    return (center,half,error) if error<=1e-6 else None


def export(references, output):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    references, output = references.resolve(), output.resolve()
    manifest = json.loads((references/"manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for clip in manifest["clips"]:
        source = clip["capture_inputs"]
        def one(name):
            file, = [Path(p) for p in source if Path(p).name == name]
            if hashlib.sha256(file.read_bytes()).hexdigest() != source[str(file)]:
                raise ValueError("Changed geometry input " + str(file))
            return file
        scene = one("scene.xml")
        replay = json.loads(one("replay_receipt.json").read_text())
        transform = replay["rigid_transform"]
        R, t = np.array(transform["rotation"]), np.array(transform["translation"])
        model = mj.MjModel.from_xml_path(str(scene))
        state = mj.MjData(model)
        mj.mj_forward(model, state)
        obj, pelvis = model.body("demo_object").id, model.body("pelvis").id
        def belongs(g, owner):
            b = int(model.geom_bodyid[g])
            while b:
                if b == owner:
                    return True
                b = int(model.body_parentid[b])
            return False
        folder = output/clip["clip"]
        folder.mkdir()
        geoms, stages = {}, {}
        for kind in ("room", "object"):
            stage = Usd.Stage.CreateNew(str(folder/(kind+".usda")))
            root = UsdGeom.Xform.Define(stage, "/Asset")
            stage.SetDefaultPrim(root.GetPrim())
            root.GetPrim().CreateAttribute("reconstruction:clip", Sdf.ValueTypeNames.String).Set(clip["clip"])
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.)
            if kind == "object":
                rigid = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
                rigid.CreateRigidBodyEnabledAttr(True)
                rigid.CreateKinematicEnabledAttr(False)
                mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
                mass.CreateMassAttr(float(model.body_mass[obj]))
                mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, model.body_ipos[obj])))
                mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, model.body_inertia[obj])))
                q = model.body_iquat[obj]
                mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
            chosen = []
            for g in range(model.ngeom):
                if not (model.geom_contype[g] or model.geom_conaffinity[g]) or belongs(g, pelvis):
                    continue
                if belongs(g, obj) != (kind == "object"):
                    continue
                if model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE:
                    normal = R @ state.geom_xmat[g].reshape(3,3)[:,2]
                    position = R @ state.geom_xpos[g] + t
                    if abs(position[2]) > 1e-5 or abs(normal[2]-1.) > 1e-5:
                        raise ValueError("The global training floor differs from the recorded floor")
                    continue
                path = f"/Asset/Geom_{g:04d}"
                size = model.geom_size[g]
                typ = model.geom_type[g]
                box=None
                if typ == mj.mjtGeom.mjGEOM_MESH:
                    asset = model.geom_dataid[g]
                    a, n = model.mesh_vertadr[asset], model.mesh_vertnum[asset]
                    points = model.mesh_vert[a:a+n]
                    box=exact_box(points)
                    if box is not None:
                        shape=UsdGeom.Cube.Define(stage,path)
                        shape.CreateSizeAttr(2.)
                    else:
                        shape = UsdGeom.Mesh.Define(stage, path)
                        a, n = model.mesh_faceadr[asset], model.mesh_facenum[asset]
                        faces = model.mesh_face[a:a+n]
                        shape.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points])
                        shape.CreateFaceVertexCountsAttr([3]*len(faces))
                        shape.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
                        shape.CreateSubdivisionSchemeAttr("none")
                        UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
                elif typ == mj.mjtGeom.mjGEOM_BOX:
                    shape = UsdGeom.Cube.Define(stage,path)
                    shape.CreateSizeAttr(2.)
                elif typ == mj.mjtGeom.mjGEOM_CYLINDER:
                    shape = UsdGeom.Cylinder.Define(stage,path)
                    shape.CreateRadiusAttr(float(size[0]))
                    shape.CreateHeightAttr(float(2*size[1]))
                    shape.CreateAxisAttr("Z")
                elif typ == mj.mjtGeom.mjGEOM_CAPSULE:
                    shape = UsdGeom.Capsule.Define(stage,path)
                    shape.CreateRadiusAttr(float(size[0]))
                    shape.CreateHeightAttr(float(2*size[1]))
                    shape.CreateAxisAttr("Z")
                elif typ == mj.mjtGeom.mjGEOM_SPHERE:
                    shape = UsdGeom.Sphere.Define(stage,path)
                    shape.CreateRadiusAttr(float(size[0]))
                else:
                    raise ValueError("Unsupported collider " + str(typ))
                if kind == "object":
                    A = state.xmat[obj].reshape(3,3)
                    position = A.T @ (state.geom_xpos[g] - state.xpos[obj])
                    rotation = A.T @ state.geom_xmat[g].reshape(3,3)
                else:
                    position = R @ state.geom_xpos[g] + t
                    rotation = R @ state.geom_xmat[g].reshape(3,3)
                if box is not None:position=position+rotation@box[0]
                q = Rotation.from_matrix(rotation).as_quat()
                xf = UsdGeom.Xformable(shape.GetPrim())
                xf.AddTranslateOp().Set(Gf.Vec3d(*map(float,position)))
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
                    Gf.Quatd(float(q[3]),Gf.Vec3d(*map(float,q[:3]))))
                if typ == mj.mjtGeom.mjGEOM_BOX:
                    xf.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
                elif box is not None:
                    xf.AddScaleOp().Set(Gf.Vec3f(*map(float,box[1])))
                UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
                # Author PhysX metadata in USD. Kit registers these extension
                # schemas when loading the asset; exporting does not start Kit.
                prim=shape.GetPrim()
                prim.AddAppliedSchema("PhysxCollisionAPI")
                prim.CreateAttribute("physxCollision:contactOffset",Sdf.ValueTypeNames.Float).Set(.001)
                prim.CreateAttribute("physxCollision:restOffset",Sdf.ValueTypeNames.Float).Set(0.)
                shape.CreateDisplayColorAttr([(1.,.65,.11) if kind=="object" else (.24,.43,.68)])
                material = UsdShade.Material.Define(stage, f"/Asset/Materials/M{g}")
                physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
                friction = float(model.geom_friction[g,0])
                physics.CreateStaticFrictionAttr(friction)
                physics.CreateDynamicFrictionAttr(friction)
                physics.CreateRestitutionAttr(0.)
                material.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
                material.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode",
                                                   Sdf.ValueTypeNames.Token).Set("max")
                UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material, materialPurpose="physics")
                chosen.append(dict(name=model.geom(g).name, type=int(typ), friction=friction,
                                   position=position.tolist(), rotation=rotation.tolist(),
                                   representation="analytic_box" if box is not None else "source_shape",
                                   maximum_box_vertex_error_m=box[2] if box is not None else None))
            stage.GetRootLayer().Save()
            if not chosen:
                raise ValueError("Missing scene or object colliders")
            stages[kind] = str(folder/(kind+".usda"))
            geoms[kind] = chosen
        # Match the object extents in its own frame for policy shape context.
        objpoints = []
        for g in range(model.ngeom):
            if not belongs(g,obj) or not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            A = state.xmat[obj].reshape(3,3)
            center = A.T @ (state.geom_xpos[g] - state.xpos[obj])
            radius = np.abs(A.T @ state.geom_xmat[g].reshape(3,3)) @ model.geom_aabb[g,3:]
            objpoints.extend([center-radius,center+radius])
        extent = np.ptp(objpoints,axis=0)
        results.append(dict(clip=clip["clip"], **stages, colliders=geoms,
                            mass_kg=float(model.body_mass[obj]), extent=extent.tolist(),
                            shape=[0.,1.] if len(clip["active_hands"])==2 else [1.,0.]))
    doc = dict(reference_dir=str(references), clips=results, source_manifest_sha256=
               hashlib.sha256((references/"manifest.json").read_bytes()).hexdigest(),
               coordinate_frame="registered room world, Z-up meters", physics_validation=False)
    (output/"bundle.json").write_text(json.dumps(doc,indent=2,allow_nan=False))
    print([(c["clip"],len(c["colliders"]["room"]),len(c["colliders"]["object"])) for c in results])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("references",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    export(a.references,a.output)
