"""Compare unchanged parametric object projections to source-image tracked boxes.

Tracking boxes are uncertain observations, not masks or independently recovered
orientation. This audit does not alter geometry, motion, or solver objectives.
"""
import argparse
import itertools
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .spec import digest


def object_vertices(model):
    oid=model.body('demo_object').id
    corners=np.array(list(itertools.product([-1.,1.],repeat=3)))
    vertices=[]
    for g in np.flatnonzero(model.geom_bodyid==oid):
        if model.geom_group[g]>2 or model.geom_rgba[g,3]<=0:
            continue
        if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
            local=corners*model.geom_size[g]
        elif model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
            mid=model.geom_dataid[g];start=model.mesh_vertadr[mid]
            local=model.mesh_vert[start:start+model.mesh_vertnum[mid]]
        else:
            raise ValueError('Unsupported visible object geometry: '+model.geom(g).name)
        rotation=Rotation.from_quat(model.geom_quat[g][[1,2,3,0]]).as_matrix()
        vertices.append(local@rotation.T+model.geom_pos[g])
    points=np.concatenate(vertices)
    return points[ConvexHull(points).vertices]


def project(vertices, objects, view):
    R=np.asarray(view['rigid_transform']['rotation']);t=np.asarray(view['rigid_transform']['translation'])
    camera=view['camera'];C=np.asarray(camera['camera_to_world_rotation']);cp=np.asarray(camera['position'])
    K=np.asarray(camera['intrinsics']);bounds=[]
    rotations=Rotation.from_quat(objects['quaternion_wxyz'][:,[1,2,3,0]]).as_matrix()
    for position,rotation in zip(objects['position'],rotations):
        points=((vertices@rotation.T+position)@R.T+t-cp)@C
        if points[:,2].min()<=0:
            raise ValueError('Object crosses source camera plane')
        pixels=points@K.T;pixels=pixels[:,:2]/pixels[:,2:]
        bounds.append(np.r_[pixels.min(axis=0),pixels.max(axis=0)])
    return np.asarray(bounds)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','candidate','alignment','tracking','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    m=mujoco.MjModel.from_xml_path(str(args.source/'scene.xml'))
    vertices=object_vertices(m)
    alignment=json.loads(args.alignment.read_text());tracking=json.loads(args.tracking.read_text())
    boxes=np.asarray(tracking['boxes_xywh']);observed=np.c_[boxes[:,:2],boxes[:,:2]+boxes[:,2:]]
    frame_range=json.loads((args.candidate/'report.json').read_text())['source_frames']
    first,last=frame_range;results={};arrays={'observed_bounds':observed,'confidence':tracking['confidence']}
    paths=[args.source/'scene.xml',args.alignment,args.tracking,args.candidate/'report.json']
    for name,folder in (('parent',args.source),('candidate',args.candidate)):
        path=folder/'object_motion.npz';paths.append(path)
        b=project(vertices,dict(np.load(path)),alignment['registered_view'])
        if b.shape!=observed.shape:
            raise ValueError('Source tracking and candidate frame counts differ')
        intersection=np.maximum(np.minimum(b[:,2:],observed[:,2:])-np.maximum(b[:,:2],observed[:,:2]),0).prod(axis=1)
        union=(b[:,2:]-b[:,:2]).prod(axis=1)+(observed[:,2:]-observed[:,:2]).prod(axis=1)-intersection
        error=abs(b-observed);selected=error[first:last+1]
        results[name]=dict(mean_edge_error_px=float(selected.mean()),p95_edge_error_px=float(np.percentile(selected,95)),
                           maximum_edge_error_px=float(selected.max()),mean_box_iou=float((intersection/union)[first:last+1].mean()))
        arrays[name+'_bounds']=b;arrays[name+'_box_iou']=intersection/union
    report=dict(purpose='Source object-outline audit; no candidate generated',source_frames=frame_range,
                metrics=results,tracking_method=tracking['method'],tracking_limitations=tracking['limitations'],
                limitations=['Boxes are not segmentation masks.','Occlusion and source tracker errors remain.',
                             'Box agreement does not establish correct depth, orientation or physical feasibility.'],
                input_sha256={str(p.resolve()):digest(p) for p in paths})
    (out/'report.json').write_text(json.dumps(report,indent=2));np.savez(out/'projections.npz',**arrays)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
