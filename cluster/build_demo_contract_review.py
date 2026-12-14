"""Assemble completed comparative evidence without judging robot behavior."""
import argparse,hashlib,json,math,subprocess
from fractions import Fraction
from pathlib import Path
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('review',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
    cv2.setNumThreads(1);groups={};hashes={};reference=None
    def sha(path):
        path=Path(path).resolve()
        if str(path) not in hashes:hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return hashes[str(path)]
    for name in ('parent','approach','wrist'):
        root=a.review/name/'clip01'
        files=dict(render=root/'render/render_receipt.json',replay=root/'replay/replay_receipt.json',
            collision=root/'audit_inputs/dense_collision_audit.json',continuity=root/'continuity/motion_continuity.json',
            room=root/'room/room_hull_audit.json',alignment=root/'alignment/robot_image_alignment.json')
        d={k:json.loads(v.read_text()) for k,v in files.items()}
        for key in ('render','replay','continuity','room'):assert d[key]['complete'],(name,key)
        assert d['collision']['full_sequence'] and d['continuity']['full_sequence']
        for report in d.values():
            for path,h in report.get('input_sha256',{}).items():assert sha(path)==h,path
        render=d['render'];n=render['source_frames'];fps=float(render['fps'])
        assert render['output_type']=='video' and render['frames']==n and render['rendered_frame_indices']==list(range(n))
        assert d['continuity']['frames']==d['alignment']['frames']==n and d['continuity']['fps']==fps
        camera={k:render[k] for k in ('source_frames','fps','dimensions','source_camera_matrix','alternate_camera_matrix')}
        shared={Path(path).name:h for path,h in render['input_sha256'].items()
                if Path(path).suffix.lower() in ('.mov','.mp4') or Path(path).name in ('parametric_assemblies.json','room_planes.json')}
        assert len(shared)==3,'Expected original video, scene assembly and room provenance'
        camera['shared_source_scene_sha256']=shared
        if reference is None:reference=camera
        else:assert camera==reference,'Comparative camera/timebase mismatch'
        video=root/'render/comparison.mp4'
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(video)]))['streams'][0]
        assert [info['width'],info['height']]==render['dimensions'] and int(info['nb_read_frames'])==n
        assert abs(float(Fraction(info['avg_frame_rate']))-fps)<1e-8
        raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','csv=p=0',str(video)],text=True)
        timestamps=[float(line.split(',')[0]) for line in raw.splitlines() if line.strip() and line.split(',')[0]]
        assert len(timestamps)==n and np.allclose(timestamps,np.arange(n)/fps,atol=1e-5)
        alignment=dict(np.load(root/'alignment/dense_alignment.npz'));mapping=list(d['alignment']['mapping'].values());wi=mapping.index('right_wrist_yaw_link')
        groups[name]=dict(root=root,reports=d,files=files,video=video,alignment=alignment,wrist_index=wi)
    a.destination.mkdir(parents=True,exist_ok=False);events={0,reference['source_frames']//2,reference['source_frames']-1}
    for name,g in groups.items():
        d=g['reports'];events.update(d['continuity']['joints'][0]['velocity_interval'])
        for report in (d['collision'],d['room']):
            for pair in list(report['worst_pairs'].values())[:2]:
                f=pair['frame']+pair.get('fraction',0.);events.update((math.floor(f),math.ceil(f)))
        evidence=a.destination/'evidence'/name;evidence.mkdir(parents=True)
        for key,path in g['files'].items():
            (evidence/(key+'.json')).symlink_to(path.resolve());sha(path)
        (a.destination/(name+'.mp4')).symlink_to(g['video'].resolve());sha(g['video'])
    events=sorted(f for f in events if 0<=f<reference['source_frames']);captured={}
    for name,g in groups.items():
        cap=cv2.VideoCapture(str(g['video']));assert cap.isOpened();folder=a.destination/'frames'/name;folder.mkdir(parents=True)
        for f in events:
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok and im.shape[:2]==(480,1830)
            assert all(np.std(im[40:,i*610:(i+1)*610])>1 for i in range(3)),'Empty comparison panel'
            cv2.imwrite(str(folder/f'frame_{f:04d}.jpg'),im);captured[name,f]=im
        cap.release()
    closeups=a.destination/'closeups';closeups.mkdir()
    def crop(image,points,panel):
        points=np.asarray(points);assert np.isfinite(points).all()
        center=points.mean(0);size=np.minimum([610,480],np.maximum(180,np.ptp(points,axis=0)+160)).astype(int)
        left=np.clip(np.rint(center-size/2).astype(int),0,np.array([610,480])-size);x,y=left;w,h=size
        return cv2.resize(image[y:y+h,panel*610+x:panel*610+x+w],(360,300),interpolation=cv2.INTER_LINEAR)
    for name in ('approach','wrist'):
        parent=groups['parent'];candidate=groups[name];j=parent['wrist_index'];k=candidate['wrist_index']
        for f in events:
            robot=[parent['alignment']['pixels'][f,j]/2,candidate['alignment']['pixels'][f,k]/2]
            human=[parent['alignment']['detector'][f,j,:2]/2]
            rows=[]
            for label,g in (('parent',parent),(name,candidate)):
                im=captured[label,f];row=np.concatenate([crop(im,human,0),crop(im,robot,1)],axis=1)
                cv2.putText(row,f'{label}, frame {f}: source wrist / reconstructed wrist',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2);rows.append(row)
            cv2.imwrite(str(closeups/f'{name}_{f:04d}.jpg'),np.concatenate(rows,axis=0))
    summary={}
    for name,g in groups.items():
        d=g['reports'];summary[name]=dict(source_max_penetration_m=d['collision']['max_penetration_m'],source_samples_over_1mm=d['collision']['samples_over_1mm'],
            room_max_penetration_m=d['room']['maximum_proxy_depth_m'],room_samples_over_1mm=d['room']['samples_over_1mm'],
            max_joint_step_deg=d['collision']['max_joint_step_deg'],joint_limit_violation_rad=d['collision']['max_joint_limit_violation_rad'],
            root_max_translation_step_m=d['continuity']['root_max_translation_step_m'],
            alignment_mean_px=d['alignment']['overall']['mean_px'],alignment_p95_px=d['alignment']['overall']['p95_px'])
    deltas={name:{k:v-summary['parent'][k] for k,v in summary[name].items()} for name in ('approach','wrist')}
    receipt=dict(complete=True,review_status='pending',accepted=False,scope='Clip1 comparative evidence; not completion of six-clip reconstruction',
        camera_timebase=reference,metrics=summary,deltas_from_parent=deltas,extracted_frames=events,input_sha256=hashes,
        limitations=['User behavior/semantic review required; no candidate promoted.',
          'Source-camera closeups are digital crops centred on detected/projected wrists; full videos preserve alternate views.',
          'Fractional collision events are bracketed by recorded video frames; crops do not show exact subframe penetration.',
          'Foot stance and source object interaction timing remain unannotated; no dynamic or grasp-stability certification.',
          'Existing collision representations and exclusions remain those documented in the linked audits.'])
    (a.destination/'comparison.json').write_text(json.dumps(receipt,indent=2))
    lines=['# Clip1 candidate review','','Review status: pending. No candidate is accepted or promoted.','','[Parent video](parent.mp4) · [Contact refinement](approach.mp4) · [Wrist smoothing](wrist.mp4)','','Each video is synchronized original/source-camera/alternate-camera playback of the full clip.','','| Variant | Source overlap (mm) | Room overlap (mm) | Largest joint step (deg) | Mean projected error (px) |','|---|---:|---:|---:|---:|']
    for name,r in summary.items():lines.append(f"| {name} | {r['source_max_penetration_m']*1000:.3f} | {r['room_max_penetration_m']*1000:.3f} | {r['max_joint_step_deg']:.3f} | {r['alignment_mean_px']:.3f} |")
    lines+=['','[Complete metrics and parent/candidate deltas](comparison.json)','','Contact-event crops are in closeups/; exact fractional contacts are recorded in evidence/. These crops bracket fractional events rather than depicting the exact subframe. Robot landmarks are not human ground truth. Foot stance, task semantics and dynamic grasp stability are not established.','','Please review the full comparative videos for observed-task fidelity, approach route and interaction timing. Numerical/render checks do not supply behavioral acceptance.']
    (a.destination/'REVIEW.md').write_text('\n'.join(lines));print(json.dumps(dict(complete=True,metrics=summary)),flush=True)


if __name__=='__main__':main()
