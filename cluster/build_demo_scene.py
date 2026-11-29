"""Build editable primitive scenes from annotated pixels and recovered cameras.

Metric dimensions and contact-derived object trajectories are estimates, recorded
explicitly alongside the parameters. Robot animation remains joint-space data.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from retarget_demo_g1 import ROOT, robot_xml

# Manually identified pixels in the original 1220x960 frames at 10% duration.
# Table near-left corner, far-left corner, and object bottom-centre.
ANNOTATIONS = {
 1: [[505,603],[980,509],[784,578]],
 2: [[525,611],[1005,517],[807,587]],
 3: [[475,497],[948,414],[641,858]],
 4: [[463,490],[950,408],[642,847]],
 5: [[477,495],[961,416],[666,865]],
 6: [[465,491],[951,410],[658,861]],
}


def text(values):
    return ' '.join(f'{v:.8g}' for v in values)


def generate(folder, scene):
    tree=robot_xml(); root=tree.getroot(); world=root.find('worldbody')
    table=scene['table']; height=table['height']; width=table['width']; length=table['length']
    body=ET.SubElement(world,'body',name='demo_table',pos=text(table['center_xy']+[0]),
                       euler=text([0,0,table['yaw_radians']]))
    ET.SubElement(body,'geom',name='table_top',type='box',pos=text([0,0,height-.012]),
                  size=text([length/2,width/2,.012]),rgba='.12 .32 .65 1')
    for i,x in enumerate([-.35*length,.35*length]):
        for j,y in enumerate([-.38*width,.38*width]):
            ET.SubElement(body,'geom',name=f'table_leg_{i}_{j}',type='box',
                          pos=text([x,y,(height-.024)/2]),size=text([.025,.025,(height-.024)/2]),rgba='.06 .06 .06 1')
    obj=scene['object']; ob=ET.SubElement(world,'body',name='demo_object',mocap='true',pos=text(obj['initial_center']))
    if obj['type']=='bottle':
        ET.SubElement(ob,'geom',type='cylinder',size=text([obj['radius'],obj['height']/2]),rgba='.025 .13 .30 1')
        ET.SubElement(ob,'geom',type='cylinder',pos=text([0,0,obj['height']/2]),size=text([obj['radius']*.9,.01]),rgba='.12 .16 .2 1')
    else:
        w,d,h=obj['dimensions']; t=.008
        ET.SubElement(ob,'geom',type='box',pos=text([0,0,-h/2+t]),size=text([w/2,d/2,t]),rgba='.06 .06 .06 1')
        for axis in [0,1]:
            for side in [-1,1]:
                for level in [-.4,0,.4]:
                    pos=[0.,0.,level*h]; pos[axis]=side*obj['dimensions'][axis]/2
                    size=[w/2,d/2,.009]; size[axis]=t
                    ET.SubElement(ob,'geom',type='box',pos=text(pos),size=text(size),rgba='.06 .06 .06 1')
                for fraction in np.linspace(-.45,.45,7):
                    pos=[0.,0.,0.]; pos[axis]=side*obj['dimensions'][axis]/2
                    pos[1-axis]=fraction*obj['dimensions'][1-axis]
                    ET.SubElement(ob,'geom',type='box',pos=text(pos),size=text([t,t,h/2]),rgba='.06 .06 .06 1')
    tree.write(folder/'scene.xml',encoding='unicode')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--clip',type=int,required=True)
    parser.add_argument('--output-root',type=Path,default=ROOT/'eval_videos/demo_reconstruction')
    args=parser.parse_args(); folder=args.output_root/f'clip{args.clip:02d}'
    metadata=json.loads((folder/'retarget_receipt.json').read_text())
    motion=np.load(folder/'g1_motion.npz'); scale=metadata['human_to_robot_scale']
    K=np.asarray(metadata['camera_intrinsics']); R=np.asarray(metadata['camera_to_robotworld_rotation']); C=np.asarray(metadata['camera_position'])
    def intersect(pixel,z):
        ray=R@np.linalg.solve(K,[*pixel,1.]); distance=(z-C[2])/ray[2]
        if distance<=0: raise ValueError('Camera ray does not intersect the ground in front of camera')
        return C+distance*ray
    height=.76*scale
    a,b,pixel=ANNOTATIONS[args.clip]; corner=intersect(a,height); far=intersect(b,height)
    across=far-corner; across[2]=0; width=float(np.linalg.norm(across)); across/=width
    along=np.cross(across,[0,0,1.])
    # Select the long-edge direction extending rightward in the source image.
    edge=intersect([1210,730 if args.clip<3 else 625],height)-corner
    if np.dot(along,edge)<0: along=-along
    length=width*2.74/1.525
    center=corner+across*width/2+along*length/2
    yaw=float(np.arctan2(along[1],along[0]))
    bottle=args.clip<5
    h=(.28 if bottle else .30)*scale
    base=intersect(pixel,height if args.clip<3 else 0.)
    start=base+np.array([0,0,h/2])
    body_names=list(motion['body_names'])
    right=motion['body_positions'][:,body_names.index('right_wrist_yaw_link')]
    left=motion['body_positions'][:,body_names.index('left_wrist_yaw_link')]
    hands=right if bottle else (right+left)/2
    distance=np.linalg.norm(hands-start,axis=1)
    contact=int(np.argmin(distance[:max(1,int(len(hands)*.7))]))
    # Contact-derived reconstruction, not an independently measured object track.
    positions=np.repeat(start[None],len(hands),axis=0)
    offset=start-hands[contact]
    positions[contact:]=hands[contact:]+offset
    release=None
    if not bottle:
        release=int(.9*len(hands)); end=positions[release].copy(); end[2]=height+h/2
        transition=min(15,release-contact)
        if transition>0:
            for f in range(release-transition,release):
                u=(f-(release-transition))/transition
                positions[f]=positions[f]*(1-u)+end*u
        positions[release:]=end
    object_info=dict(type='bottle' if bottle else 'crate',initial_center=start.tolist(),height=h,
                     orientation='upright assumption; object rotation not observed',trajectory_method='contact-derived from retargeted wrists')
    if bottle: object_info['radius']=.04*scale
    else: object_info['dimensions']=[.36*scale,.34*scale,h]
    scene=dict(status='approximate reconstruction for review',axes='Z-up, metres',
        source_annotations=dict(frame_fraction=.1,table_corners_px=[a,b],object_bottom_px=pixel),
        table=dict(center_xy=center[:2].tolist(),height=height,width=width,length=length,yaw_radians=yaw),
        object=object_info,contacts=dict(estimated_grasp_frame=contact,estimated_release_frame=release),
        scale_policy='scene scaled with human-to-G1 ratio',
        assumptions=['table height assumed 0.76 m before scaling; not measured',
          'table aspect ratio assumed 2.74/1.525; far length outside frame',
          'bottle and crate dimensions estimated, not measured',
          'camera intrinsics and gravity recovered from human motion',
          'object trajectory follows inferred contact; requires visual review',
          'background curtains and unused laboratory equipment omitted',
          'no inferred mass, friction or validated grasp physics'])
    (folder/'scene_parameters.json').write_text(json.dumps(scene,indent=2))
    np.savez(folder/'object_motion.npz',time=motion['time'],position=positions,quaternion_wxyz=np.tile([1.,0,0,0],(len(positions),1)))
    generate(folder,scene)
    print('SCENE_COMPLETE',args.clip,'width',width,'contact',contact,flush=True)


if __name__=='__main__':
    main()
