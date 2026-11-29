"""Regenerate an articulated scene from editable JSON, using only Python stdlib.
Usage: python rebuild_scene.py /path/to/clip01
Motion remains in g1_motion.npz and object_motion.npz; this rebuilds geometry only.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

def text(values):
    return ' '.join(f'{v:.8g}' for v in values)


def generate(folder, scene, template=None):
    tree=ET.parse(template or folder/'g1_articulated.xml'); root=tree.getroot(); world=root.find('worldbody')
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
                for fraction in [i*.15-.45 for i in range(7)]:
                    pos=[0.,0.,0.]; pos[axis]=side*obj['dimensions'][axis]/2
                    pos[1-axis]=fraction*obj['dimensions'][1-axis]
                    ET.SubElement(ob,'geom',type='box',pos=text(pos),size=text([t,t,h/2]),rgba='.06 .06 .06 1')
    tree.write(folder/'scene.xml',encoding='unicode')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    generate(args.folder,json.loads((args.folder/'scene_parameters.json').read_text()))
    print(args.folder/'scene.xml')
