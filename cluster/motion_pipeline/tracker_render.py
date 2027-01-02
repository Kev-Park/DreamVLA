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

def overlay_reference(image,model,data,R,t,position,axes,K,*,measured_object_only=False):
    """X-ray joint-chain overlay, projected from the registered reference FK."""
    root=model.body("pelvis").id
    def belongs(body,owner):
        while body:
            if body==owner:return True
            body=int(model.body_parentid[body])
        return False
    points=data.xpos@R.T+t
    camera=(points-position)@axes
    def project(point):
        if point[2]<=.025:return None
        uv=K@point;return tuple(np.clip(np.rint(uv[:2]/uv[2]*.5),-100000,100000).astype(int))
    layer=image.copy()
    def line(a,b,color):
        u,v=project(a),project(b)
        if u is not None and v is not None:
            ok,u,v=cv2.clipLine((0,0,610,480),u,v)
            if ok:cv2.line(layer,u,v,color,2,cv2.LINE_AA)
    for body in range(1,model.nbody):
        parent=int(model.body_parentid[body])
        if not measured_object_only and belongs(body,root) and belongs(parent,root):line(camera[parent],camera[body],(40,245,60))
    # A reference-oriented object bounding box, distinct from the measured object.
    owner=model.body("demo_object").id
    geoms=[g for g in range(model.ngeom) if belongs(int(model.geom_bodyid[g]),owner) and (model.geom_contype[g] or model.geom_conaffinity[g])]
    from itertools import product
    signs=np.array(list(product((-1.,1.),repeat=3)))
    vertices=[];A=data.xmat[owner].reshape(3,3)
    for g in geoms:
        local=signs*model.geom_aabb[g,3:]+model.geom_aabb[g,:3]
        world=local@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        vertices.extend((world-data.xpos[owner])@A)
    vertices=np.array(vertices);low,high=vertices.min(0),vertices.max(0)
    box=(signs+1)/2*(high-low)+low
    box=(box@A.T+data.xpos[owner])@R.T+t
    box=(box-position)@axes
    for i in range(8):
        for j in range(i+1,8):
            if np.count_nonzero(signs[i]!=signs[j])==1:line(box[i],box[j],(40,150,255) if measured_object_only else (255,220,30))
    return cv2.addWeighted(image,.35,layer,.65,0)

def main():
    report=json.loads((args.evaluation/"report.json").read_text())
    assert report["complete"] and report["cases"]
    stills=report.get("stills",False)
    references=json.loads((args.references/"manifest.json").read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    receipt=dict(complete=False,started=time.time(),videos=[],evaluation_sha256=digest(args.evaluation/"report.json"),
        renderer_source_sha256=digest(__file__),
        method="Measured Isaac states replayed with joint interpolation and quaternion SLERP for 30-Hz visualization only",
        scene="Authoritative parametric-room display cache; legacy XML static visuals removed. No trajectory correction or additional dynamics.",
        overlay="Green x-ray joint chains: paired G1 reference. Cyan box: independent reference object bounds. Orange box and solid geometry: this case's recorded or candidate state. Dark crate surfaces can be hard to see against the floor; the orange bounds make a dropped object explicit. Inspect its protocol.",
        success_assessed=False)
    def save():
        (args.output/"render.json").write_text(json.dumps(receipt,indent=2,allow_nan=False))
    save()
    for case in report["cases"]:
        label,clip=case["label"],case["clip"]
        reference_dir=Path(case.get('reference_dir',args.references))
        if case.get('reference_manifest_sha256'):assert digest(reference_dir/'manifest.json')==case['reference_manifest_sha256']
        paired_references=json.loads((reference_dir/'manifest.json').read_text()) if reference_dir!=args.references else references
        source=next(c for c in paired_references["clips"] if c["clip"]==clip)
        common_source=next(c for c in references['clips'] if c['clip']==clip)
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
        freeze=case.get('freeze_source_time_s')
        rate=float(case.get('source_time_scale',1.));assert .25<=rate<=1.
        from review_clock import clocks
        clock,reference_clock,state_clock=clocks(times,rate,source['last_timestamp_s'],freeze)
        source_clock=reference_clock.copy()
        if stills:
            assert freeze is None and rate==1.
            stop=float(report["common_end_s"][clip])
            assert 0.<stop<=times[-1]
            keep=clock<=stop+1.e-6
            clock,reference_clock,source_clock,state_clock=[a[keep] for a in
                (clock,reference_clock,source_clock,state_clock)]
        root=pose_at(times,q[:,:7],state_clock)
        obj=pose_at(times,objects,state_clock)
        joints=np.stack([np.interp(state_clock,times,q[:,i]) for i in range(7,q.shape[1])],-1)
        reference_file=reference_dir/source["reference"]
        assert digest(reference_file)==source["reference_sha256"]
        with np.load(reference_file) as z:
            if 'source_video_time_s' in z:
                source_clock=np.interp(reference_clock,z['time'],z['source_video_time_s'])
            aim=z["root_pose_wxyz"][:,:3].mean(0)
            refroot=pose_at(z["time"],z["root_pose_wxyz"],reference_clock)
            refobj=pose_at(z["time"],z["object_pose_wxyz"],reference_clock)
            refnames=z["body_joint_names"].tolist()+z["finger_joint_names"].tolist()
            # Desired physical posture is distinct from a PD motor target that
            # supplies grasp preload. Display the physical audit channel when
            # explicitly present; solid geometry always uses recorded states.
            physical=z['finger_physical_joint_positions'] if 'finger_physical_joint_positions' in z else z['finger_joint_positions']
            refvalues=np.c_[z["body_joint_positions"],physical]
            refjoints=np.stack([np.interp(reference_clock,z["time"],refvalues[:,refnames.index(n)]) for n in joint_names],-1)
            contact_start=case.get("contact_review_s",source['contact_interval'][0]/30)
            height=z['object_pose_wxyz'][:,2]-z['object_pose_wxyz'][0,2]
            lifted=np.flatnonzero(height>=.75*height.max())
            lift_time=float(z['time'][lifted[0]]) if len(lifted) else contact_start+.5
            contact_times=[max(0.,contact_start-.25),contact_start+.1,lift_time]
            contact_indices=[int(np.argmin(abs(clock-value))) for value in contact_times]
            release=source.get('contact_release_evidence')
            release_times=([*release['finger_opening_interval_frames'],release['neutral_return_frame']] if release else [])
            release_indices=[int(np.argmin(abs(clock-value/30))) for value in release_times]
        comparison_indices=([0,len(clock)//2,len(clock)-1] if freeze is not None else
            [0,int(np.argmin(abs(source_clock-float(source_clock[-1])/2))),len(clock)-1])
        if stills:
            assert len(clock)>=3
            def indices_at(stamps):
                return [int(np.argmin(abs(clock-value))) for value in stamps]
            # Approach, closure and carry use reference timing, never observed success.
            # If the measured pair was cut short, report clipped times explicitly.
            route=indices_at([max(0.,contact_start-dt) for dt in (1.82,1.27,.68)])
            carry=indices_at(np.linspace(min(lift_time+.2,clock[-1]),clock[-1],3))
            requested={"":comparison_indices,".approach":route,".contacts":contact_indices,".carry":carry}
            inspection=report.get("inspection_motion_s",{}).get(clip)
            if inspection is not None:
                requested[".inspection"]=indices_at(inspection)
                assert len(set(requested[".inspection"]))==3
            if release_indices:requested[".release"]=release_indices
            keep_frames=set(k for group in requested.values() for k in group)
            captured={}
        # A supported ending may repeat the final video frame while the robot
        # finishes withdrawal. Show the actual last motion pose, not the first
        # occurrence of that repeated source timestamp.
        # Both cases share one alternate camera even when root placement changed.
        with np.load(args.references/common_source['reference']) as common:
            aim=common['root_pose_wxyz'][:,:3].mean(0)
        alternate=C+.85*V[:,0]+[0,0,.3]
        direction=aim-alternate;direction/=np.linalg.norm(direction)
        right=np.cross(direction,[0,0,1.]);right/=np.linalg.norm(right)
        cameras=[(C,V),(alternate,np.column_stack([right,np.cross(direction,right),direction]))]
        filter_graph='fps=30,scale=610:480'
        original_count=int(np.round(float(source_clock.max())*30))+1
        raw=subprocess.check_output(["ffmpeg","-v","error","-threads","1","-i",str(original),
            "-filter_threads","1","-vf",filter_graph,"-frames:v",str(original_count),
            "-threads","1","-f","rawvideo","-pix_fmt","bgr24","-"],timeout=120)
        originals=np.frombuffer(raw,np.uint8).reshape(-1,480,610,3)
        original_indices=np.rint(source_clock*30).astype(int)
        assert original_indices.min()>=0 and original_indices.max()<len(originals),'Source clock exceeds the decoded video'
        originals=originals[original_indices]
        assert len(originals)==len(clock)
        from tracker_visual_scene import build
        cache=args.output/"visual_cache"/clip
        if cache.exists():
            m=mj.MjModel.from_xml_path(str(cache/'scene.xml'))
            visual=json.loads((cache/'visual.json').read_text())
        else:
            m,visual=build(scene,scene.parent/'collision_scene_receipt.json',cache,cameras,K)
            (cache/'visual.json').write_text(json.dumps(visual,indent=2))
        R,t=np.eye(3),np.zeros(3)
        reference_model=mj.MjModel.from_xml_path(str(cache/'scene.xml'))
        from reference_diagnostics import calibrate_model
        if source.get('kinematic_calibration'):calibrate_model(reference_model,source['kinematic_calibration'])
        calibration=case.get('kinematic_calibration',source.get('kinematic_calibration'))
        if calibration:calibrate_model(m,calibration)
        d=mj.MjData(m);reference=mj.MjData(reference_model)
        m.vis.global_.offwidth=610;m.vis.global_.offheight=480
        indices=[int(m.jnt_qposadr[m.joint(n).id]) for n in joint_names]
        oid=int(m.body_mocapid[m.body("demo_object").id]);assert oid>=0
        renderer=mj.Renderer(m,height=480,width=610)
        name=f"tracker6_{label}_{args.output.parent.name}_m{case['motion']}"
        video=args.output/(name+".mp4")
        process=None if stills else subprocess.Popen(["ffmpeg","-v","error","-f","rawvideo","-pixel_format","bgr24",
            "-video_size","1830x480","-framerate","30","-i","-","-threads","1",
            "-c:v","libx264","-preset","veryfast","-crf","20","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(video)],stdin=subprocess.PIPE)
        sheets=[];contact_sheets={};release_sheets={};depth=[];hand_closeups=[]
        try:
            for i,stamp in enumerate(clock):
                if stills and i not in keep_frames:continue
                d.qpos[:7]=root[i];d.qpos[indices]=joints[i]
                d.mocap_pos[oid]=obj[i,:3];d.mocap_quat[oid]=obj[i,3:]
                mj.mj_forward(m,d)
                if freeze is not None and i==0:
                    for side in source['active_hands']:
                        wrist=d.xpos[m.body(side+'_wrist_yaw_link').id].copy()
                        direction=wrist-d.xpos[m.body('demo_object').id]
                        for elevation in [-25.,25.]:
                            camera=mj.MjvCamera();camera.type=mj.mjtCamera.mjCAMERA_FREE
                            camera.lookat[:]=wrist;camera.distance=.35
                            camera.azimuth=float(np.rad2deg(np.arctan2(direction[1],direction[0])))
                            camera.elevation=elevation
                            renderer.update_scene(d,camera=camera)
                            close=cv2.cvtColor(renderer.render().copy(),cv2.COLOR_RGB2BGR)
                            cv2.putText(close,f'{clip} {label} {side} | initial native grasp; isolated diagnostic',(5,20),0,.36,(255,255,255),1)
                            path=args.output/(name+f'.{side}_hand_{int(elevation)}.jpg')
                            cv2.imwrite(str(path),close)
                            hand_closeups.append(dict(file=path.name,sha256=digest(path),side=side,time_s=float(stamp),lookat=wrist.tolist(),distance_m=.35,azimuth_deg=camera.azimuth,elevation_deg=elevation,scope='Free-camera native-state diagnostic, not a calibrated source-view comparison'))
                reference.qpos[:7]=refroot[i];reference.qpos[indices]=refjoints[i]
                reference.mocap_pos[oid]=refobj[i,:3];reference.mocap_quat[oid]=refobj[i,3:]
                mj.mj_kinematics(reference_model,reference)
                depth.append(max([0.]+[-float(c.dist) for c in d.contact]))
                panels=[originals[i].copy()]
                for camera_index,(position,rotation) in enumerate(cameras):
                    renderer.update_scene(d,camera='tracker_camera_%d'%camera_index)
                    if i==0:
                        # Validate image projection using an isolated diagnostic
                        # marker. This checks camera setup, not policy behavior.
                        point=position+rotation@np.array([.15,.1,2.])
                        renderer.scene.ngeom=1
                        marker=renderer.scene.geoms[0]
                        mj.mjv_initGeom(marker,mj.mjtGeom.mjGEOM_SPHERE,np.array([.02,0.,0.]),point,
                            np.eye(3).ravel(),np.array([1.,0.,1.,1.],dtype=np.float32))
                        marker.emission=1.
                        test=renderer.render().copy()
                        pixels=np.argwhere((test[:,:,0]>120)&(test[:,:,2]>120)&(test[:,:,1]<100))
                        expected=(K@np.array([.15,.1,2.]))[:2]/2*.5
                        assert len(pixels)>0,'Projection marker missing'
                        error=float(np.linalg.norm(pixels[:,::-1].mean(0)-expected))
                        assert error<2.,('Projection mismatch',camera_index,error)
                        receipt.setdefault('camera_checks',[]).append(dict(clip=clip,label=label,camera=camera_index,error_px=error))
                        renderer.update_scene(d,camera='tracker_camera_%d'%camera_index)
                    image=renderer.render().copy()
                    if float(image.std())<1:
                        raise ValueError("Blank reconstruction panel")
                    actual=overlay_reference(cv2.cvtColor(image,cv2.COLOR_RGB2BGR),m,d,R,t,position,rotation,K,measured_object_only=True)
                    panels.append(overlay_reference(actual,reference_model,reference,R,t,position,rotation,K))
                captions=("Source video","Replay + green G1 reference","Alternate + reference") if freeze is None else (f"Held source @ {freeze:.2f}s","Static grip fixture; prescribed body","Alternate fixture; prescribed body")
                if case.get('review_note'):captions=(captions[0],case['review_note'],case['review_note'])
                if freeze is None and stamp>source['last_timestamp_s']+1e-6:captions=(captions[0]+' (last frame held)',*captions[1:])
                for panel,text in zip(panels,captions):
                    cv2.rectangle(panel,(0,0),(610,27),(0,0,0),-1)
                    timing=f'{stamp:.2f}s' if rate==1. else f'{stamp:.2f}s src/{stamp/rate:.2f}s sim'
                    if abs(source_clock[i]-reference_clock[i])>1e-4:
                        timing=f'{source_clock[i]:.2f}s src/{stamp/rate:.2f}s motion'
                    cv2.putText(panel,f"{clip} {label} | {timing} | {text}",(5,19),0,.45,(255,255,255),1)
                frame=np.hstack(panels)
                if stills:
                    captured[i]=frame
                    continue
                process.stdin.write(frame.tobytes())
                if i in comparison_indices:sheets.append(frame.copy())
                if i in contact_indices:contact_sheets[i]=frame.copy()
                if i in release_indices:release_sheets[i]=frame.copy()
        finally:
            renderer.close()
            if process is not None:
                process.stdin.close()
                result=process.wait(timeout=60)
        if stills:
            audit=dict(clip=clip,label=label,termination=case["termination"],
                source_scene_sha256=digest(scene),raw_state_sha256=case["data_sha256"],
                reference_sha256=digest(reference_file),full_recorded_end_time_s=float(times[-1]),
                common_end_s=stop,display_end_time_s=float(clock[-1]),contact_targets_s=contact_times,
                frames=len(captured),sheets={})
            for suffix,group in requested.items():
                path=args.output/(name+suffix+".jpg")
                assert cv2.imwrite(str(path),np.vstack([captured[k] for k in group]))
                audit["sheets"][suffix.lstrip(".") or "overview"]=dict(file=path.name,
                    sha256=digest(path),motion_s=clock[group].tolist(),source_s=source_clock[group].tolist(),
                    distinct_frames=len(set(group)))
            receipt.setdefault("stills",[]).append(audit)
            save()
            print("STILLS_COMPLETE",name,len(captured),flush=True)
            continue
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
        cv2.imwrite(str(args.output/(name+'.contacts.jpg')),np.vstack([contact_sheets[i] for i in contact_indices]))
        if release_indices:cv2.imwrite(str(args.output/(name+'.release.jpg')),np.vstack([release_sheets[i] for i in release_indices]))
        probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
            "-show_entries","stream=nb_frames,width,height,r_frame_rate","-of","json",str(video)]))["streams"][0]
        assert (probe["width"],probe["height"],int(probe["nb_frames"]),probe["r_frame_rate"])==(1830,480,len(clock),"30/1")
        velocity=np.diff(q[:,7:],axis=0)/np.diff(times)[:,None]
        receipt["videos"].append(dict(clip=clip,label=label,file=video.name,frames=len(clock),sha256=digest(video),
            proxy=str(proxy.relative_to(args.output)),proxy_sha256=digest(proxy),
            source_scene_sha256=digest(scene),raw_state_sha256=case["data_sha256"],
            reference_sha256=digest(reference_file),
            visual_scene=visual,
            robot_kinematic_calibration=calibration,
            frozen_source_time_s=freeze,
            hand_closeups=hand_closeups,
            three_time_source_timestamps_s=[float(source_clock[i]) for i in comparison_indices],
            three_time_motion_timestamps_s=[float(clock[i]) for i in comparison_indices],
            diagnostic_reference_playback_rate=rate,display_clock='source video; measured states sampled at source time / playback rate',
            full_recorded_end_time_s=float(times[-1]),display_end_time_s=float(clock[-1]),source_reference_end_time_s=float(source['last_timestamp_s']),complete_terminal_hold_shown=bool(state_clock[-1]>=times[-1]-1/30/rate-1e-6),
            contact_comparison_times_s=[float(clock[i]) for i in contact_indices],
            release_comparison_times_s=[float(clock[i]) for i in release_indices],
            peak_joint_speed_rad_s=float(np.abs(velocity).max()),
            peak_native_replay_contact_depth_mm=None,
            contact_limitations="Display-only room rebuilt from authoritative visual geometry. Physical contact diagnostics are reported separately; no replay collision certificate.",
            termination=case["termination"]))
        save()
        print("VIDEO_COMPLETE",name,len(clock),flush=True)
    receipt.update(complete=True,finished=time.time())
    save()

if __name__=="__main__":
    main()
