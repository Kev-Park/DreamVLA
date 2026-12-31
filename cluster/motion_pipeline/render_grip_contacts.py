"""Three-time native hand/object close-ups for geometric failure diagnosis.

Hide the rest of an isolated fixture only in this diagnostic image. This does
not change physics, certify a grasp, or replace synchronized full-task review.
"""
import argparse,json,os,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['references','record','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--times',type=float,nargs=3,default=[-.3,.1,.5]);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    slots=Path(__file__).resolve().parents[1]/'gpu_slots.py';owner=str(os.getpid());selected=subprocess.check_output([sys.executable,str(slots),'reserve','--owner',owner,'--count','1','--mb','2000','--gpu',str(a.gpu)],text=True).strip();assert selected==str(a.gpu)
    try:
        os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),MUJOCO_EGL_DEVICE_ID='0',MUJOCO_GL='egl')
        import cv2,numpy as np,mujoco as mj
        from .reference_diagnostics import RegisteredModel,digest
        cv2.setNumThreads(1);c=next(c for c in json.loads((a.references/'manifest.json').read_text())['clips'] if c['clip']==a.clip);model=RegisteredModel(a.references,c)
        with np.load(a.record) as z:clock=z['time'].copy();Q=z['qpos'].copy();O=z['object_pose_wxyz'].copy();names=z['joint_names'].tolist();motor=z['finger_target'].copy()
        for g in range(model.m.ngeom):
            b=model.m.body(model.m.geom_bodyid[g]).name
            if model.kinds[g]=='object':model.m.geom_rgba[g]=[.35,.48,.65,1.]
            elif model.kinds[g]=='robot' and ('_hand_' in b or b.endswith('_wrist_yaw_link')):model.m.geom_rgba[g]=[.9,.8,.55,1.]
            else:model.m.geom_rgba[g,3]=0.
        model.m.vis.global_.offwidth=480;model.m.vis.global_.offheight=400;renderer=mj.Renderer(model.m,height=400,width=480);rows=[];records=[]
        for target in a.times:
            i=int(np.argmin(abs(clock-target)));model.pose(Q[i],O[i],names);mj.mj_forward(model.m,model.d);panels=[]
            for side in c['active_hands']:
                b=model.m.body(side+'_wrist_yaw_link').id;center=.5*(model.d.xpos[b]+model.d.xpos[model.obj]);center[2]=model.d.xpos[b,2]-.04
                for azimuth in [45.,135.]:
                    camera=mj.MjvCamera();camera.lookat[:]=center;camera.distance=.48;camera.azimuth=azimuth;camera.elevation=-10.;renderer.update_scene(model.d,camera=camera);im=renderer.render().copy();cv2.putText(im,f'{a.clip} {side} t={clock[i]:.3f}s / {azimuth}',(8,21),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);panels.append(im)
            rows.append(np.concatenate(panels,axis=1));records.append(dict(time_s=float(clock[i]),finger_positions_rad=Q[i,36:].tolist(),finger_motor_targets_rad=motor.tolist(),finger_object_geometry={s:{d:model.gaps(model.hands[s][d]) for d in ['thumb','index','middle']} for s in c['active_hands']}))
        renderer.close();cv2.imwrite(str(a.output/'contacts.jpg'),cv2.cvtColor(np.concatenate(rows,axis=0),cv2.COLOR_RGB2BGR));(a.output/'report.json').write_text(json.dumps(dict(method=__doc__,clip=a.clip,raw_sha256=digest(a.record),reference_manifest_sha256=digest(a.references/'manifest.json'),states=records,accepted=False,training_gate_passed=False),indent=2));print('GRIP_CONTACT_DIAGNOSTIC',a.clip,flush=True)
    finally:subprocess.run([sys.executable,str(slots),'release','--owner',owner,'--gpu',str(a.gpu)],check=True)


if __name__=='__main__':main()
