"""Timestamp-aligned source evidence. Pixel metrics are not ground-truth 3D error."""
import json
from pathlib import Path

import cv2
import numpy as np

SMPL = [16,17,18,19,20,21,1,2,4,5,7,8]
COCO = list(range(5,17))
ROBOT = ['left_shoulder_pitch_link','right_shoulder_pitch_link','left_elbow_link',
         'right_elbow_link','left_wrist_yaw_link','right_wrist_yaw_link',
         'left_hip_pitch_link','right_hip_pitch_link','left_knee_link','right_knee_link',
         'left_ankle_roll_link','right_ankle_roll_link']


def project(points, K):
    x=points @ K.T
    return x[...,:2]/np.maximum(x[...,2:],1e-8)


def foreground(detector, frame, shape, boxes):
    mask=np.zeros(shape[:2],np.uint8)
    points=detector[frame,:,:2]; good=detector[frame,:,2]>.25
    if good.sum()>=3:
        hull=cv2.convexHull(points[good].astype(np.int32))
        cv2.fillConvexPoly(mask,hull,255)
        mask=cv2.dilate(mask,np.ones((71,71),np.uint8))
    if boxes is not None:
        x,y,w,h=boxes[frame]
        cv2.rectangle(mask,(int(x-25),int(y-25)),(int(x+w+25),int(y+h+25)),255,-1)
    return mask>0


def evidence(root, clip, dest):
    import torch
    source=root/f'eval_videos/demo_reconstruction_v10/clip{clip:02d}'
    detector=torch.load(root/f'eval_videos/demo_reconstruction/clip{clip:02d}/preprocess/vitpose.pt',map_location='cpu').numpy()
    track=root/f'eval_videos/demo_interaction_review/clip{clip:02d}/tracking.json'
    boxes=np.asarray(json.loads(track.read_text())['boxes_xywh']) if track.exists() else None
    movie=root/f'incoming/demo_vid/clip{clip:02d}.mov'
    cap=cv2.VideoCapture(str(movie));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    assert n==len(detector)
    indices=np.unique(np.linspace(0,n-1,48).astype(int)); training=indices[::2]; testing=indices[1::2]
    frames={}; masks={}
    for frame in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame));ok,im=cap.read();assert ok
        frames[int(frame)]=im
        masks[int(frame)]=foreground(detector,frame,im.shape,boxes)
    cap.release()
    stack=np.stack([np.where(masks[int(f)][...,None],np.nan,frames[int(f)].astype(np.float32)) for f in training])
    count=np.sum(np.isfinite(stack[...,0]),axis=0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        plate=np.nanmedian(stack,axis=0)
        mad=np.nanmedian(np.abs(stack-plate),axis=0).mean(-1)
    valid=(count>=4)&(mad<8)&np.isfinite(plate).all(-1)
    plate=np.nan_to_num(plate).clip(0,255).astype(np.uint8)
    cv2.imwrite(str(dest/'observed_background.png'),plate)
    cv2.imwrite(str(dest/'background_valid.png'),valid.astype(np.uint8)*255)
    # Preserve uncertain pixels as a mask; no inpainting contributes to metrics.
    np.savez(dest/'source_evidence.npz',train_frames=training,test_frames=testing,valid_count=count,
             temporal_mad_rgb=mad,foreground_boxes=boxes if boxes is not None else np.empty((0,4)))
    human=np.load(source/'human_parameters.npz');motion=np.load(source/'g1_motion.npz')
    meta=json.loads((source/'retarget_receipt.json').read_text());K=np.array(meta['camera_intrinsics'])
    hp=np.stack([project(human['incam_joints_smpl24'][f,SMPL],human['K_fullimg'][f]) for f in range(n)])
    names=list(motion['body_names']); world=motion['body_positions'][:,[names.index(name) for name in ROBOT]]
    cam=(world-np.array(meta['camera_position'])) @ np.array(meta['camera_to_robotworld_rotation'])
    rp=project(cam,K);target=detector[:,COCO,:2];confidence=detector[:,COCO,2]
    observed=(confidence>=.5)&np.isfinite(target).all(-1)&(cam[...,2]>0)
    he=np.linalg.norm(hp-target,axis=-1);re=np.linalg.norm(rp-target,axis=-1)
    def stats(errors):
        x=errors[observed]
        return dict(mean_px=float(x.mean()),median_px=float(np.median(x)),p95_px=float(np.percentile(x,95)),
                    observations=int(observed.sum()),per_joint_mean_px={name:float(errors[:,j][observed[:,j]].mean()) if observed[:,j].any() else None for j,name in enumerate(ROBOT)})
    np.savez(dest/'dense_motion_alignment.npz',human_pixels=hp,robot_pixels=rp,detector_pixels=target,
             confidence=confidence,valid=observed,human_error_px=he,robot_error_px=re,time=np.arange(n)/fps)
    # Deterministic overlays expose every sampled instant; no time warping.
    for f in indices[::8]:
        im=frames[int(f)].copy()
        for j in range(len(COCO)):
            if not observed[f,j]:continue
            for p,color in [(target[f,j],(255,255,0)),(hp[f,j],(0,255,0)),(rp[f,j],(0,0,255))]:
                cv2.circle(im,tuple(np.rint(p).astype(int)),4,color,-1)
            cv2.line(im,tuple(np.rint(target[f,j]).astype(int)),tuple(np.rint(rp[f,j]).astype(int)),(0,0,255),1)
        cv2.putText(im,'cyan: detector  green: human  red: G1',(15,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        cv2.imwrite(str(dest/f'motion_alignment_{f:04d}.png'),im)
    report=dict(frames=n,fps=fps,dimensions=list(plate.shape[1::-1]),train_frames=training.tolist(),test_frames=testing.tolist(),
                background_valid_fraction=float(valid.mean()),human=stats(he),robot=stats(re),
                caveats=['2D detector agreement is not ground-truth 3D accuracy','Robot pixel error includes embodiment and scale differences',
                         'Masks are conservative keypoint hulls and object boxes, not semantic segmentations',
                         'No motion changes or time warping in this scene candidate','Held-out timestamps do not validate novel views'])
    (dest/'source_evidence.json').write_text(json.dumps(report,indent=2))
    return plate,valid,frames,masks,testing,report
