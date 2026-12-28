"""Replay measured Isaac tracker states in their immutable parametric rooms."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--evaluation",type=Path,required=True)
parser.add_argument("--references",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
os.environ.setdefault("MUJOCO_GL","egl")

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
cv2.setNumThreads(1)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def pose_at(time,poses,clock):
    position=np.stack([np.interp(clock,time,poses[:,i]) for i in range(3)],-1)
    rotation=Slerp(time,Rotation.from_quat(poses[:,[4,5,6,3]]))(clock).as_quat()[:,[3,0,1,2]]
    return np.c_[position,rotation]

def main():
    report=json.loads((args.evaluation/"report.json").read_text())
    assert report["complete"] and len(report["cases"])==12
    references=json.loads((args.references/"manifest.json").read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    receipt=dict(complete=False,started=time.time(),videos=[],evaluation_sha256=digest(args.evaluation/"report.json"),
        renderer_source_sha256=digest(__file__),
        method="Measured Isaac states replayed with joint interpolation and quaternion SLERP for 30-Hz visualization only",
        scene="Original parametric room geometry/materials; no trajectory correction or additional dynamics",
        success_assessed=False)
    def save():
        (args.output/"render.json").write_text(json.dumps(receipt,indent=2,allow_nan=False))
    save()
    for case in report["cases"]:
        label,clip=case["label"],case["clip"]
        source=next(c for c in references["clips"] if c["clip"]==clip)
        def one(name):
            p,=[Path(k) for k in source["capture_inputs"] if Path(k).name==name]
            assert digest(p)==source["capture_inputs"][str(p)],str(p)
            return p
        scene=one("scene.xml")
        registration=json.loads(one("replay_receipt.json").read_text())["rigid_transform"]
        R,t=np.array(registration["rotation"]),np.array(registration["translation"])
        camera=json.loads(one("audit.json").read_text())["camera"]
        C,V,K=np.array(camera["position"]),np.array(camera["camera_to_world_rotation"]),np.array(camera["intrinsics"])
        original=one(clip+".mov")
        file=args.evaluation/case["data"]
        assert digest(file)==case["data_sha256"]
        with np.load(file) as z:
            times,q,objects,joint_names=z["time"],z["qpos"],z["object_pose_wxyz"],z["joint_names"].tolist()
        end=min(float(times[-1]),source["last_timestamp_s"])
        clock=np.arange(int(np.floor(end*30+1e-5))+1)/30
        root=pose_at(times,q[:,:7],clock)
        obj=pose_at(times,objects,clock)
        joints=np.stack([np.interp(clock,times,q[:,i]) for i in range(7,q.shape[1])],-1)
        root[:,:3]=(root[:,:3]-t)@R
        obj[:,:3]=(obj[:,:3]-t)@R
        for pose in (root,obj):
            pose[:,3:]=Rotation.from_matrix(R.T@Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()).as_quat()[:,[3,0,1,2]]
        with np.load(args.references/source["reference"]) as z:
            aim=z["root_pose_wxyz"][:,:3].mean(0)
        alternate=C+.85*V[:,0]+[0,0,.3]
        direction=aim-alternate;direction/=np.linalg.norm(direction)
        right=np.cross(direction,[0,0,1.]);right/=np.linalg.norm(right)
        cameras=[(C,V),(alternate,np.column_stack([right,np.cross(direction,right),direction]))]
        raw=subprocess.check_output(["ffmpeg","-v","error","-threads","1","-i",str(original),
            "-filter_threads","1","-vf","fps=30,scale=610:480","-frames:v",str(len(clock)),
            "-threads","1","-f","rawvideo","-pix_fmt","bgr24","-"],timeout=120)
        originals=np.frombuffer(raw,np.uint8).reshape(-1,480,610,3)
        assert len(originals)==len(clock)
        m=mj.MjModel.from_xml_path(str(scene));d=mj.MjData(m)
        m.vis.global_.offwidth=610;m.vis.global_.offheight=480
        indices=[int(m.jnt_qposadr[m.joint(n).id]) for n in joint_names]
        oid=int(m.body_mocapid[m.body("demo_object").id]);assert oid>=0
        renderer=mj.Renderer(m,height=480,width=610)
        name=f"tracker6_{label}_m{case['motion']}"
        video=args.output/(name+".mp4")
        process=subprocess.Popen(["ffmpeg","-v","error","-f","rawvideo","-pixel_format","bgr24",
            "-video_size","1830x480","-framerate","30","-i","-","-threads","1",
            "-c:v","libx264","-preset","veryfast","-crf","20","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(video)],stdin=subprocess.PIPE)
        sheets=[];depth=[]
        try:
            for i,stamp in enumerate(clock):
                d.qpos[:7]=root[i];d.qpos[indices]=joints[i]
                d.mocap_pos[oid]=obj[i,:3];d.mocap_quat[oid]=obj[i,3:]
                mj.mj_forward(m,d)
                depth.append(max([0.]+[-float(c.dist) for c in d.contact]))
                panels=[originals[i].copy()]
                for position,rotation in cameras:
                    renderer.update_scene(d)
                    for cam in renderer.scene.camera:
                        cam.pos[:]=R.T@(position-t)
                        cam.forward[:]=R.T@rotation[:,2]
                        cam.up[:]=-R.T@rotation[:,1]
                        cam.frustum_near=.025;cam.frustum_far=30.
                        cam.frustum_bottom=-(960-K[1,2])/K[1,1]*.025
                        cam.frustum_top=K[1,2]/K[1,1]*.025
                        cam.frustum_center=(610-K[0,2])/K[0,0]*.025
                        cam.frustum_width=1220/K[0,0]*.025
                    image=renderer.render().copy()
                    if float(image.std())<1:
                        raise ValueError("Blank reconstruction panel")
                    panels.append(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
                for panel,text in zip(panels,("Source video","Isaac-state replay","Alternate camera")):
                    cv2.rectangle(panel,(0,0),(610,27),(0,0,0),-1)
                    cv2.putText(panel,f"{clip} {label} | {stamp:.2f}s | {text}",(5,19),0,.45,(255,255,255),1)
                frame=np.hstack(panels)
                process.stdin.write(frame.tobytes())
                if i in (0,len(clock)//2,len(clock)-1):sheets.append(frame.copy())
        finally:
            renderer.close();process.stdin.close()
            result=process.wait(timeout=60)
        if result:
            raise RuntimeError("Video encoder failed")
        proxies=args.output/"proxies"
        proxies.mkdir(exist_ok=True)
        proxy=proxies/(name+".high.mp4")
        subprocess.run(["ffmpeg","-v","error","-threads","1","-i",str(video),
            "-filter_threads","1","-vf","scale=1280:-2","-threads","1","-c:v","libx264",
            "-preset","veryfast","-crf","23","-pix_fmt","yuv420p","-movflags","+faststart",str(proxy)],
            check=True,timeout=120)
        cv2.imwrite(str(args.output/(name+".jpg")),np.vstack(sheets))
        probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
            "-show_entries","stream=nb_frames,width,height,r_frame_rate","-of","json",str(video)]))["streams"][0]
        assert (probe["width"],probe["height"],int(probe["nb_frames"]),probe["r_frame_rate"])==(1830,480,len(clock),"30/1")
        velocity=np.diff(q[:,7:],axis=0)/np.diff(times)[:,None]
        receipt["videos"].append(dict(clip=clip,label=label,file=video.name,frames=len(clock),sha256=digest(video),
            proxy=str(proxy.relative_to(args.output)),proxy_sha256=digest(proxy),
            source_scene_sha256=digest(scene),raw_state_sha256=case["data_sha256"],
            peak_joint_speed_rad_s=float(np.abs(velocity).max()),
            peak_native_replay_contact_depth_mm=float(max(depth)*1000),
            contact_limitations="MuJoCo native replay contacts include intended foot/grasp contacts and do not certify complete collision coverage",
            termination=case["termination"]))
        save()
        print("VIDEO_COMPLETE",name,len(clock),flush=True)
    receipt.update(complete=True,finished=time.time())
    save()

if __name__=="__main__":
    main()
