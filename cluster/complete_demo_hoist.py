"""Complete editable hoist accessories from source annotations and shared geometry.

The boom's elevation is a prior; its source-view line is observed. The source
clip's resulting local geometry is reused across clips, rather than fitting
unrelated hidden mechanisms for each camera.
"""
import argparse
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('assemblies',type=Path)
p.add_argument('destination',type=Path)
a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
ann=json.loads(Path(__file__).with_name('demo_v12_annotations.json').read_text())['mobile_stand']
shared=None
for clip in range(1,7):
    name=f'clip{clip:02d}'
    data=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text())
    parts=data['mobile_stand']['parts'];scale=data['table']['width']/1.525
    base=next(x for x in parts if x['name']=='base_beam_0')
    mast=next(x for x in parts if x['name']=='mast')
    foot=np.array(mast['start']);top=np.array(mast['end'])
    x=np.array(base['end'])-base['start'];x/=np.linalg.norm(x)
    basis=np.stack([x,np.cross([0,0,1],x),[0,0,1]],axis=1)
    if shared is None:
        camera=data['camera'];C=np.array(camera['position']);R=np.array(camera['camera_to_world_rotation']);K=np.array(camera['intrinsics'])
        def at_height(pixel,z):
            ray=R@np.linalg.solve(K,[*pixel,1.])
            t=(z-C[2])/ray[2]
            if t<=0:raise ValueError('Annotation projects behind camera')
            return C+ray*t
        tip=at_height(ann['boom_tip'],top[2]+.4*scale)
        hook=at_height([260,157],top[2]-.02*scale)
        suspension=hook.copy();suspension[2]=tip[2]
        shared={k:((v-foot)@basis/scale).tolist() for k,v in dict(boom_tip=tip,hook=hook,suspension=suspension).items()}
    points={k:foot+basis@np.array(v)*scale for k,v in shared.items()}
    def beam(name,start,end,width,parent):
        parts.append(dict(name=name,shape='box_beam',start=np.asarray(start).tolist(),end=np.asarray(end).tolist(),cross_section=[width*scale]*2,material='painted_dark_steel',connected_to=parent))
    beam('boom',top,points['boom_tip'],.05,'mast')
    beam('jib',points['boom_tip'],points['suspension'],.025,'boom')
    beam('suspension_cable',points['suspension'],points['hook'],.006,'jib')
    beam('hook_shank',points['hook'],points['hook']-[0,0,.06*scale],.014,'suspension_cable')
    parts.append(dict(name='winch',shape='cylinder',center=(top-[0,0,.065*scale]).tolist(),axis=basis[:,1].tolist(),radius=.055*scale,depth=.07*scale,material='orange_painted_steel',connected_to='mast'))
    # Caster forks bridge wheel axles to the base; wheels remain floor-tangent.
    for part in list(parts):
        if part['shape']=='caster_assembly':
            contact=np.array(part['floor_contact']);r=part['radius']
            beam(part['name']+'_fork',contact+[0,0,r],contact+[0,0,.04*scale],.012,part['connected_to'])
    data['mobile_stand']['accessory_provenance']=dict(shared_local_points=shared,
        reference='clip01 source annotations: mast, cropped boom direction, hook pixel [260,157]',
        assumptions=['Boom extends .4 scaled metres above mast; hidden elevation is not measured',
            'Jib connects cropped boom to visible suspension; exact hidden mechanism uncertain',
            'Winch, hook and forks are category-prior primitives; not mechanical simulation'])
    data['scope']='Static editable table and connected hoist candidate; motions not integrated'
    target=a.destination/name;target.mkdir();(target/'parametric_assemblies.json').write_text(json.dumps(data,indent=2))
    print('HOIST_COMPLETED',name,flush=True)
