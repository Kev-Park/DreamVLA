"""Build a render cache from the authoritative parametric-room GLB.

The collision-integration XML deliberately retained legacy visuals. Those are
not the room from which its current collision hulls were derived.
"""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

def build(scene_file,collision_receipt,folder,cameras=None,intrinsics=None):
    import json,mujoco as mj,trimesh
    root=ET.parse(scene_file).getroot()
    proof=json.loads(Path(collision_receipt).read_text())
    glb,=[Path(p) for p in proof['input_sha256'] if p.endswith('.glb')]
    sha=hashlib.sha256(glb.read_bytes()).hexdigest()
    assert sha==proof['input_sha256'][str(glb)]
    model=mj.MjModel.from_xml_path(str(scene_file))
    pelvis,obj=model.body('pelvis').id,model.body('demo_object').id
    def belongs(body,owner):
        while body:
            if body==owner:return True
            body=int(model.body_parentid[body])
        return False
    static={model.geom(g).name for g in range(model.ngeom)
            if not belongs(int(model.geom_bodyid[g]),pelvis) and not belongs(int(model.geom_bodyid[g]),obj)}
    for parent in root.iter():
        for child in list(parent):
            if child.tag=='geom' and child.get('name') in static:parent.remove(child)
    contact=root.find('contact')
    if contact is not None:
        for pair in list(contact):
            if pair.get('geom1') in static or pair.get('geom2') in static:contact.remove(pair)
    compiler=root.find('compiler')
    if compiler is None:compiler=ET.SubElement(root,'compiler')
    for tag,base_attr in (('mesh','meshdir'),('texture','texturedir')):
        base=Path(compiler.get(base_attr,''))
        if not base.is_absolute():base=Path(scene_file).parent/base
        for element in root.iter(tag):
            if element.get('file') and not Path(element.get('file')).is_absolute():
                element.set('file',str((base/element.get('file')).resolve()))
    for element in root.iter('include'):
        if element.get('file') and not Path(element.get('file')).is_absolute():
            element.set('file',str((Path(scene_file).parent/element.get('file')).resolve()))
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    asset=root.find('asset')
    if asset is None:asset=ET.SubElement(root,'asset')
    world=root.find('worldbody')
    if cameras is not None:
        from scipy.spatial.transform import Rotation
        K=np.asarray(intrinsics)
        assert abs(K[0,0]-K[1,1])<1e-5 and np.allclose(K[:2,2],[610,480])
        fovy=float(np.degrees(2*np.arctan(480/K[1,1])))
        for i,(position,axes) in enumerate(cameras):
            quat=Rotation.from_matrix(axes@np.diag([1,-1,-1])).as_quat()[[3,0,1,2]]
            ET.SubElement(world,'camera',name='tracker_camera_%d'%i,
                pos=' '.join(map(str,position)),quat=' '.join(map(str,quat)),
                fovy=str(fovy),ipd='0')
    room=trimesh.load(glb,force='scene',process=False)
    records=[]
    for node in room.graph.nodes_geometry:
        if node=='task_bottle' or node.startswith('crate_'):continue
        transform,key=room.graph[node];mesh=room.geometry[key]
        vertices=trimesh.transform_points(mesh.vertices,transform)
        faces=np.array(mesh.faces,copy=True)
        if np.linalg.det(transform[:3,:3])<0:faces=faces[:,[0,2,1]]
        name='tracker_visual_%04d'%len(records)
        attrs=dict(name=name,vertex=' '.join(format(float(v),'.12g') for v in vertices.ravel()),
                   face=' '.join(str(int(v)) for v in faces.ravel()))
        material=getattr(mesh.visual,'material',None)
        rgba=np.array(getattr(material,'baseColorFactor',None) if getattr(material,'baseColorFactor',None) is not None else getattr(material,'diffuse',[180,180,180,255]),dtype=float)
        if rgba.max()>1:rgba/=255
        if len(rgba)==3:rgba=np.r_[rgba,1.]
        image=getattr(material,'baseColorTexture',None)
        if image is None:image=getattr(material,'image',None)
        uv=getattr(mesh.visual,'uv',None)
        mat=dict(name=name+'_material',rgba=' '.join(map(str,rgba)),shininess='.15',specular='.2')
        if image is not None and uv is not None and len(uv)==len(vertices):
            path=(folder/(name+'.png')).resolve();image.convert('RGB').save(path)
            ET.SubElement(asset,'texture',name=name+'_texture',type='2d',file=str(path))
            mat.update(texture=name+'_texture',texuniform='false')
            attrs['texcoord']=' '.join(format(float(v),'.10g') for v in np.asarray(uv).ravel())
        ET.SubElement(asset,'mesh',**attrs)
        ET.SubElement(asset,'material',**mat)
        ET.SubElement(world,'geom',name=name,type='mesh',mesh=name,material=name+'_material',
                      contype='0',conaffinity='0',group='2',density='0')
        records.append(dict(node=node,geom=name,world_min=vertices.min(0).tolist(),world_max=vertices.max(0).tolist()))
    result=folder/'scene.xml';ET.ElementTree(root).write(result,encoding='unicode')
    rendered=mj.MjModel.from_xml_path(str(result));data=mj.MjData(rendered);mj.mj_kinematics(rendered,data)
    assert rendered.nq==model.nq and rendered.nv==model.nv
    errors=[]
    # Check the compiled visual positions against the authoritative GLB vertices.
    for row in records:
        g=rendered.geom(row['geom']).id;j=rendered.geom_dataid[g]
        v=rendered.mesh_vert[rendered.mesh_vertadr[j]:rendered.mesh_vertadr[j]+rendered.mesh_vertnum[j]]
        v=v@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        errors.extend(abs(v.min(0)-row['world_min']));errors.extend(abs(v.max(0)-row['world_max']))
    error=float(max(errors));assert error<1e-5,error
    return rendered,dict(authoritative_room=str(glb),sha256=sha,nodes=len(records),
                         removed_legacy_static_geoms=len(static),maximum_compiled_world_bound_error_m=error,
                         editable_parameters_preserved=True,scene_file=str(result))
