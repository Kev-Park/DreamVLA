"""Additional camera evidence for unchanged editable scenes; no asset fitting."""
import argparse,hashlib,json,os,runpy,subprocess,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('assemblies','rooms','destination'):p.add_argument(name,type=Path)
    p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
    scripts=Path(__file__).resolve().parent;builder=scripts/'render_demo_parametric_room.py'
    inputs=[builder,Path(__file__)]+[root/f'clip{i:02d}'/filename for i in range(1,7) for root,filename in ((a.assemblies,'parametric_assemblies.json'),(a.rooms,'room_planes.json'))]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    a.destination.mkdir(parents=True,exist_ok=False);owner=os.getpid();reserved=[]
    receipt=dict(complete=False,started=time.time(),pid=owner,physical_gpu=a.gpu,geometry_materials_motion_modified=False,clips=[])
    def save():(a.destination/'inspection_receipt.json').write_text(json.dumps(receipt,indent=2))
    save()
    try:
        result=subprocess.run([sys.executable,str(scripts/'gpu_slots.py'),'reserve','--owner',str(owner),'--count','1','--mb','8000','--gpu',str(a.gpu)],capture_output=True,text=True,check=True)
        reserved=[int(x) for x in result.stdout.split()];assert reserved==[a.gpu]
        os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        import bpy,cv2,numpy as np
        from mathutils import Matrix,Vector
        cv2.setNumThreads(1)
        for clip in range(1,7):
            name=f'clip{clip:02d}';out=a.destination/name;out.mkdir()
            assembly=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text());room=json.loads((a.rooms/name/'room_planes.json').read_text())
            previous=sys.argv
            try:
                sys.argv=[str(builder),str(a.assemblies),str(a.rooms),str(a.destination/'cache'), '--clips',str(clip),'--export-only']
                runpy.run_path(str(builder),run_name='__main__')
            finally:sys.argv=previous
            scene=bpy.context.scene;scene.render.engine='CYCLES';prefs=bpy.context.preferences.addons['cycles'].preferences
            prefs.compute_device_type='CUDA';prefs.get_devices();devices=[]
            for dev in prefs.devices:
                dev.use=dev.type=='CUDA'
                if dev.use:devices.append(dev.name)
            assert len(devices)==1
            scene.cycles.device='GPU';scene.cycles.samples=16;scene.cycles.use_denoising=True;scene.render.use_persistent_data=True
            scene.render.threads_mode='FIXED';scene.render.threads=4
            scene.render.resolution_x=610;scene.render.resolution_y=480;scene.render.resolution_percentage=100
            scene.render.image_settings.file_format='PNG';scene.world=bpy.data.worlds.new('room_ambient');scene.world.use_nodes=True
            scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.65,.65,.65,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.7
            scale=assembly['table']['width']/1.525
            light=bpy.data.lights.new('inferred_ceiling_light','AREA');light.energy=0 if room.get('enclosure') else 200*scale*scale;light.size=4*scale
            lamp=bpy.data.objects.new(light.name,light);scene.collection.objects.link(lamp);lamp.location=(0,0,room.get('enclosure',{}).get('height',3.6*scale)-.3*scale)
            camera=bpy.data.cameras.new('inspection_camera');cam=bpy.data.objects.new(camera.name,camera);scene.collection.objects.link(cam);scene.camera=cam
            camera.sensor_fit='HORIZONTAL';camera.sensor_width=36
            K=np.asarray(assembly['camera']['intrinsics']);origin=np.asarray(assembly['camera']['position']);rotation=np.asarray(assembly['camera']['camera_to_world_rotation'])
            parts={part['name']:part for part in room['enclosure']['parts']}
            xmin,xmax=sorted([parts[n]['center'][0] for n in ('side_left','side_right')]);ymin,ymax=sorted([parts[n]['center'][1] for n in ('front_wall','rear_wall')])
            lower=np.array([xmin+.25*scale,ymin+.25*scale,.25*scale]);upper=np.array([xmax-.25*scale,ymax-.25*scale,parts['ceiling']['center'][2]-.25*scale]);assert np.all(lower<upper)
            target=np.clip(np.array([-1.5*scale,0,1.*scale]),lower,upper)
            proposed={'left':origin-.7*scale*rotation[:,0],'right':origin+.7*scale*rotation[:,0],'raised':origin+np.array([0,0,.7*scale]),'reverse':np.r_[2*target[:2]-origin[:2],origin[2]]}
            views={}
            for label in ('source','left','right','raised','reverse'):
                if label=='source':
                    cam.location=origin;cam.rotation_euler=Matrix(rotation@np.diag([1,-1,-1])).to_euler();camera.lens=K[0,0]*36/1220
                    camera.shift_x=(610-K[0,2])/1220;camera.shift_y=(K[1,2]-480)/1220;scene.render.pixel_aspect_y=K[0,0]/K[1,1]
                else:
                    position=np.clip(proposed[label],lower,upper);assert np.linalg.norm(position-target)>.1*scale
                    cam.location=position;cam.rotation_euler=(Vector(target)-cam.location).to_track_quat('-Z','Y').to_euler()
                    camera.lens=24;camera.shift_x=0;camera.shift_y=0;scene.render.pixel_aspect_y=1
                scene.render.filepath=str(out/(label+'.png'));bpy.ops.render.render(write_still=True)
                image=cv2.imread(str(out/(label+'.png')));assert image is not None and image.shape[:2]==(480,610) and float(image.std())>1
                views[label]=dict(camera_matrix=np.asarray(cam.matrix_world).tolist(),lens_mm=float(camera.lens),synthetic_view=label!='source',image_sha256=hashlib.sha256((out/(label+'.png')).read_bytes()).hexdigest())
            (out/'views.json').write_text(json.dumps(views,indent=2));receipt['clips'].append(dict(clip=clip,views=views));save();print('INSPECTION_CLIP_COMPLETE',clip,flush=True)
        for path,h in hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
        receipt.update(complete=True,input_sha256=hashes,accepted=False,limitations=['Camera placement is synthetic, not recovered evidence.', 'Cameras stay inside enclosure bounds; intervening geometry is never hidden.', 'Static views do not establish motion, support forces or semantic acceptance.', 'Hidden assets remain hypotheses; user review required.'])
    except Exception as error:receipt['error']=repr(error);raise
    finally:
        receipt['finished']=time.time();save()
        for gpu in reserved:subprocess.run([sys.executable,str(scripts/'gpu_slots.py'),'release','--owner',str(owner),'--gpu',str(gpu)],check=True)


if __name__=='__main__':main()
