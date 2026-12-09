"""Register editable task assets to the actual reconstruction reference images.

Static reference-image placement only. These placements must not be substituted
for full object trajectories without a fresh motion/contact alignment pass.
"""
import argparse,hashlib,json
from pathlib import Path
import cv2
import numpy as np

p=argparse.ArgumentParser();p.add_argument('assemblies',type=Path);p.add_argument('rooms',type=Path);p.add_argument('bottle',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
profile=json.loads((a.bottle/'bottle_parameters.json').read_text())
for clip in range(1,7):
    name=f'clip{clip:02d}';src=Path.home()/f'kevin/eval_videos/demo_reconstruction_v12/{name}'
    scene=json.loads((src/'scene_parameters.json').read_text());meta=json.loads((src/'retarget_receipt.json').read_text());assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text());room=json.loads((a.rooms/name/'room_planes.json').read_text())
    old=scene['object'];scale=assembly['table']['width']/1.525;ratio=scale/meta['human_to_robot_scale'];height=old['height']*ratio
    pixel=scene['source_annotations']['object_bottom_px'];cam=assembly['camera'];C=np.array(cam['position']);R=np.array(cam['camera_to_world_rotation']);K=np.array(cam['intrinsics']);ray=R@np.linalg.solve(K,[*pixel,1.])
    on_table=old['initial_center'][2]-old['height']/2>.05
    support_z=assembly['table']['height'] if on_table else 0.
    base=C+ray*((support_z-C[2])/ray[2])
    if not on_table and room['rubber_mat']['corners']:
        polygon=np.ascontiguousarray(np.array(room['rubber_mat']['corners'],np.float32)[:,:2])
        if cv2.pointPolygonTest(polygon,tuple(base[:2]),False)>=0:
            support_z=room['rubber_mat']['thickness_m'];base=C+ray*((support_z-C[2])/ray[2])
    spec=dict(type=old['type'],base_position=base.tolist(),height=height,yaw=0.,
        source_bottom_pixel=pixel,source_frame_fraction=scene['source_annotations']['frame_fraction'],
        support='tabletop' if on_table else 'floor_or_mat',placement_method='Reference-image bottom landmark ray intersected with support plane',
        candidate_only=True,motion_track_unchanged=True)
    if old['type']=='bottle':
        spec.update(profile=profile['profile'],material=dict(basecolor_texture=str(a.bottle/'bottle_color.png'),texture_sha256=hashlib.sha256((a.bottle/'bottle_color.png').read_bytes()).hexdigest(),roughness=.55,metallic=.05),
            provenance='Editable lathe profile from SAM3D proposal; intrinsic surface texture; cap asymmetry still omitted')
    elif old['type']=='crate':
        spec.update(dimensions=(np.array(old['dimensions'])*ratio).tolist(),rib_width=.005*scale,rail_width=.014*scale,columns=8,rows=5,
            material=dict(basecolor_srgb=[.035,.04,.04],roughness=.7),
            provenance='Editable open-top lattice crate, category dimensions inherited from source estimate',
            limitations=['Interior panels and dark payload visible in video not yet reconstructed','Yaw and hidden ribs are inferred'])
    else:raise ValueError('Unknown task asset')
    assembly['reference_frame_task_object']=spec;target=a.destination/name;target.mkdir();(target/'parametric_assemblies.json').write_text(json.dumps(assembly,indent=2))
    print('TASK_ASSET',name,spec['type'],flush=True)
