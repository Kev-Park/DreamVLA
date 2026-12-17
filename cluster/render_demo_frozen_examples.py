"""Render existing robot/object trajectories, with no fitting or simulation stepping."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import xml.etree.ElementTree as ET

p=argparse.ArgumentParser()
p.add_argument('source',type=Path)
p.add_argument('destination',type=Path)
p.add_argument('--gpu',type=int,required=True)
p.add_argument('--clips',type=int,nargs='+',choices=range(1,7),default=list(range(1,7)))
a=p.parse_args();src=a.source.resolve();dst=a.destination.resolve()
dst.mkdir(parents=True,exist_ok=False)
scripts=Path(__file__).resolve().parent;owner=os.getpid();selected=[]
state=dict(complete=False,source=str(src),clips=[],pid=owner,started=time.time(),motion_modified=False)
def receipt(): (dst/'manifest.json').write_text(json.dumps(state,indent=2))
try:
    result=subprocess.run([sys.executable,str(scripts/'gpu_slots.py'),'reserve','--owner',str(owner),'--count','1','--mb','3000','--gpu',str(a.gpu)],capture_output=True,text=True,check=True)
    selected=[int(x) for x in result.stdout.split()]
    if selected!=[a.gpu]:raise RuntimeError('Reviewed GPU unavailable')
    os.environ.update(MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(a.gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    import cv2, mujoco, numpy as np
    from scipy.spatial.transform import Rotation
    for clip in dict.fromkeys(a.clips):
        name=f'clip{clip:02d}';folder=src/name;out=dst/name;out.mkdir()
        state.update(active_clip=name);receipt()
        inputs={n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in ['scene.xml','g1_motion.npz','object_motion.npz','retarget_receipt.json']}
        adaptation_path=folder/'motion_adaptation_receipt.json'
        adaptation=json.loads(adaptation_path.read_text()) if adaptation_path.exists() else None
        if adaptation is not None:
            if adaptation['output_motion_sha256']!=inputs['g1_motion.npz']:
                raise ValueError('Adaptation receipt/motion mismatch')
            inputs['motion_adaptation_receipt.json']=hashlib.sha256(adaptation_path.read_bytes()).hexdigest()
        state['source_motion_modified']=adaptation is not None
        state['source_motion_change']=adaptation
        receipt()
        meta=json.loads((folder/'retarget_receipt.json').read_text());motion=np.load(folder/'g1_motion.npz');obj=np.load(folder/'object_motion.npz')
        fps=float(motion['fps']);count=len(motion['qpos'])
        assert count==len(obj['position'])==len(obj['quaternion_wxyz'])
        tree=ET.parse(folder/'scene.xml');root=tree.getroot();world=root.find('worldbody')
        C=np.array(meta['camera_position']);R=np.array(meta['camera_to_robotworld_rotation']);fy=meta['camera_intrinsics'][1][1]
        quat=Rotation.from_matrix(R@np.diag([1,-1,-1])).as_quat()[[3,0,1,2]]
        ET.SubElement(world,'camera',name='review_source',pos=' '.join(map(str,C)),quat=' '.join(map(str,quat)),fovy=str(np.degrees(2*np.arctan(960/(2*fy)))))
        alt=C+.65*R[:,0]+np.array([0,0,.25]);forward=C+2.5*R[:,2]-alt;forward/=np.linalg.norm(forward)
        right=np.cross(forward,np.array([0,0,1.]));right/=np.linalg.norm(right);up=np.cross(right,forward)
        aq=Rotation.from_matrix(np.column_stack([right,up,-forward])).as_quat()[[3,0,1,2]]
        ET.SubElement(world,'camera',name='review_alternate',pos=' '.join(map(str,alt)),quat=' '.join(map(str,aq)),fovy='50')
        model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));data=mujoco.MjData(model)
        model.vis.global_.offwidth=610;model.vis.global_.offheight=480
        renderer=mujoco.Renderer(model,width=610,height=480)
        source_video=Path.home()/f'kevin/incoming/demo_vid/{name}.mov'
        source_video_hash=hashlib.sha256(source_video.read_bytes()).hexdigest()
        cache_root=Path.home()/'kevin/eval_videos/source_review_frames';cache_root.mkdir(exist_ok=True)
        cache=cache_root/f'{source_video_hash}_{fps:g}_{count}_610x480.npy'
        cache_receipt=cache.with_suffix('.json');cached=None;building=None;partial=None
        if cache.exists() and cache_receipt.exists():
            proof=json.loads(cache_receipt.read_text())
            if proof['source_video_sha256']!=source_video_hash or proof['fps']!=fps or proof['frames']!=count:
                raise ValueError('Source frame cache provenance mismatch')
            if hashlib.sha256(cache.read_bytes()).hexdigest()!=proof['array_sha256']:
                raise ValueError('Source frame cache checksum mismatch')
            cached=np.load(cache,mmap_mode='r')
            if cached.shape!=(count,480,610,3) or cached.dtype!=np.uint8:
                raise ValueError('Source frame cache shape/type mismatch')
        else:
            partial=cache.with_suffix(f'.{owner}.partial.npy')
            building=np.lib.format.open_memmap(partial,mode='w+',dtype=np.uint8,shape=(count,480,610,3))
        cap=cv2.VideoCapture(str(source_video))
        if not cap.isOpened():raise RuntimeError('Source video unavailable')
        kinematic_only=model.nflex==0 and model.ntendon==0
        writer=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1830x480','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','18','-preset','fast','-pix_fmt','yuv420p','-threads','1','-movflags','+faststart',str(out/'comparison.mp4')],stdin=subprocess.PIPE)
        try:
            for f,q in enumerate(motion['qpos']):
                if cached is not None:original=cached[f].copy()
                else:
                    cap.set(cv2.CAP_PROP_POS_MSEC,1000*f/fps);ok,original=cap.read()
                    if not ok:raise RuntimeError(f'Source ended at frame {f}')
                    original=cv2.cvtColor(cv2.resize(original,(610,480)),cv2.COLOR_BGR2RGB)
                    building[f]=original
                data.qpos[:]=q;data.mocap_pos[0]=obj['position'][f];data.mocap_quat[0]=obj['quaternion_wxyz'][f]
                if kinematic_only:
                    # Replay fixed coordinates; solving contact forces cannot
                    # change them and is unnecessary for these rigid visuals.
                    mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data);mujoco.mj_camlight(model,data)
                else:mujoco.mj_forward(model,data)
                panels=[original]
                for camera in ['review_source','review_alternate']:
                    renderer.update_scene(data,camera=camera);panels.append(renderer.render().copy())
                for panel,label in zip(panels,['Original video','Existing robot + scene: source camera','Existing robot + scene: alternate camera']):
                    cv2.rectangle(panel,(0,0),(610,32),(0,0,0),-1);cv2.putText(panel,label,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
                image=np.concatenate(panels,axis=1)
                status='articulated motion candidate; unvalidated contacts' if adaptation is not None else 'kinematic replay, unvalidated contacts'
                cv2.putText(image,f'{name} frame {f} / {count-1} | {f/fps:.2f}s | {status}',(8,468),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)
                writer.stdin.write(image.tobytes())
                if f in [0,count//2,count-1]:cv2.imwrite(str(out/f'frame_{f:04d}.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
                if f%60==0:print(name,f,'/',count,flush=True)
            writer.stdin.close()
            if writer.wait()!=0:raise RuntimeError('Encoder failed')
            if hashlib.sha256(source_video.read_bytes()).hexdigest()!=source_video_hash:
                raise RuntimeError('Original source video changed during replay')
            if building is not None:
                building.flush();array_hash=hashlib.sha256(partial.read_bytes()).hexdigest()
                del building;building=None;partial.replace(cache)
                proof=dict(source_video_sha256=source_video_hash,array_sha256=array_hash,
                           fps=fps,frames=count,shape=[count,480,610,3],opencv_version=cv2.__version__,
                           method='Original timestamp seek, OpenCV resize and BGR-to-RGB; uncompressed frame cache')
                proof_tmp=cache_receipt.with_suffix(f'.{owner}.tmp')
                proof_tmp.write_text(json.dumps(proof,indent=2));proof_tmp.replace(cache_receipt)
        finally:
            cap.release();renderer.close()
            if building is not None:del building
            if partial is not None and partial.exists():partial.unlink()
            if writer.poll() is None:
                writer.stdin.close();writer.wait()
        for n,digest in inputs.items():
            if hashlib.sha256((folder/n).read_bytes()).hexdigest()!=digest:raise RuntimeError('Input changed while rendering')
        row=dict(clip=name,frames=count,fps=fps,dimensions=[1830,480],input_sha256=inputs,source=str(folder),motion_modified=False,scope='Original paired MuJoCo scene and robot/object tracks; latest separate static room not substituted; no human mesh fitting; no physics rollout',alternate_camera_position=alt.tolist())
        row.update(source_motion_modified=adaptation is not None, source_motion_change=adaptation,
                   render_modified_motion=False,source_decode_sequential=False,
                   render_kinematics_only=kinematic_only,source_frame_cache_hit=cached is not None,
                   source_frame_cache=str(cache),source_video_sha256=source_video_hash)
        (out/'render_receipt.json').write_text(json.dumps(row,indent=2));state['clips'].append(row);receipt();print('COMPLETE',name,flush=True)
    state['complete']=True
except Exception as e:
    state['error']=repr(e);raise
finally:
    state['finished']=time.time();receipt()
    for gpu in selected:subprocess.run([sys.executable,str(scripts/'gpu_slots.py'),'release','--owner',str(owner),'--gpu',str(gpu)],check=True)
