"""Headless side-by-side source and articulated scene replay; lossless previews."""
import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('MUJOCO_GL','egl')
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from retarget_demo_g1 import ROOT


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--clip',type=int,required=True)
    parser.add_argument('--output-root',type=Path,default=ROOT/'eval_videos/demo_reconstruction')
    parser.add_argument('--frame-range',type=int,nargs=2)
    args=parser.parse_args(); folder=args.output_root/f'clip{args.clip:02d}'
    meta=json.loads((folder/'retarget_receipt.json').read_text())
    motion=np.load(folder/'g1_motion.npz'); objects=np.load(folder/'object_motion.npz')
    first,last=(0,len(motion['qpos'])-1) if args.frame_range is None else args.frame_range
    if not 0<=first<=last<len(motion['qpos']):raise ValueError('Invalid render range')
    suffix='' if args.frame_range is None else f'_{first:04d}_{last:04d}'
    human=np.load(folder/'human_parameters.npz')
    import xml.etree.ElementTree as ET
    tree=ET.parse(folder/'scene.xml'); root=tree.getroot(); world=root.find('worldbody')
    position=meta['camera_position']; r=np.asarray(meta['camera_to_robotworld_rotation'])@np.diag([1.,-1,-1])
    quat=Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
    fy=np.asarray(meta['camera_intrinsics'])[1,1]
    ET.SubElement(world,'camera',name='source_camera',pos=' '.join(map(str,position)),
                  quat=' '.join(map(str,quat)),fovy=str(np.degrees(2*np.arctan(960/(2*fy)))))
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    model.vis.global_.offwidth=610; model.vis.global_.offheight=480
    data=mujoco.MjData(model); renderer=mujoco.Renderer(model,height=480,width=610)
    cap=cv2.VideoCapture(str(ROOT/f'incoming/demo_vid/clip{args.clip:02d}.mov'))
    command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s','1220x480','-r','30','-i','-','-an','-c:v','libx264','-crf','0','-preset','fast','-threads','1',str(folder/f'comparison{suffix}.mp4')]
    writer=subprocess.Popen(command,stdin=subprocess.PIPE)
    samples=set([0,len(motion['qpos'])//2,len(motion['qpos'])-1]); counts=0
    # Timestamped, chronological review pages supplement (not replace) the full replay.
    review=folder/f'temporal_review{suffix}'; review.mkdir(exist_ok=True)
    tiles=[]; page=0; sampled=[]
    def save_page():
        nonlocal page
        if not tiles:return
        while len(tiles)%2:tiles.append(np.zeros_like(tiles[0]))
        sheet=np.concatenate([np.concatenate(tiles[i:i+2],axis=1) for i in range(0,len(tiles),2)],axis=0)
        cv2.imwrite(str(review/f'page_{page:03d}.jpg'),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,94])
        tiles.clear();page+=1
    parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]
    try:
        for frame,q in enumerate(motion['qpos']):
            ok,img=cap.read()
            if not ok: raise RuntimeError(f'Original video ended at {frame}')
            if frame<first:continue
            if frame>last:break
            data.qpos[:]=q; data.mocap_pos[0]=objects['position'][frame]; data.mocap_quat[0]=objects['quaternion_wxyz'][frame]
            mujoco.mj_forward(model,data)
            renderer.update_scene(data,camera='source_camera'); rendered=renderer.render().copy()
            img=cv2.resize(img,(610,480)); img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
            points=human['incam_joints_smpl24'][frame]; K=human['K_fullimg'][frame]
            pixel=points@K.T; pixel=pixel[:,:2]/pixel[:,2:]*.5
            for joint,parent in enumerate(parents):
                if parent>=0 and np.isfinite(pixel[[joint,parent]]).all():
                    cv2.line(img,tuple(pixel[parent].astype(int)),tuple(pixel[joint].astype(int)),(70,255,100),1)
            cv2.putText(img,'Source + recovered human skeleton',(8,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            cv2.putText(rendered,'G1 joint replay + estimated scene',(8,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            merged=np.concatenate([img,rendered],axis=1)
            writer.stdin.write(merged.tobytes()); counts+=1
            if frame%6==0 or frame==last:
                tile=cv2.resize(merged,(854,336))
                cv2.putText(tile,f'clip {args.clip} frame {frame}  {frame/30:.2f}s',(8,330),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)
                tiles.append(tile);sampled.append(frame)
                if len(tiles)==8:save_page()
            if frame in samples: cv2.imwrite(str(folder/f'preview_{frame:04d}.png'),cv2.cvtColor(merged,cv2.COLOR_RGB2BGR))
        save_page()
        writer.stdin.close(); assert writer.wait()==0
    finally:
        cap.release(); renderer.close()
        if writer.poll() is None:
            writer.stdin.close(); writer.wait()
    (folder/f'render_receipt{suffix}.json').write_text(json.dumps(dict(complete=True,frames=counts,frame_range=[first,last],full_sequence=args.frame_range is None,
        dimensions=[1220,480],fps=30,encoding='H264 lossless CRF0',
        review_required=True,scope='kinematic replay; no task success claim'),indent=2))
    (review/'manifest.json').write_text(json.dumps(dict(frames=sampled,sampling_hz=5,pages=page,full_video=f'../comparison{suffix}.mp4'),indent=2))
    print('RENDER_COMPLETE',args.clip,counts,flush=True)


if __name__=='__main__':
    main()
