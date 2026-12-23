"""Build the local G1 contact repair comparison after pulling a study next to josh_calibration."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np

folder=Path(sys.argv[1]).resolve()
grounded=(folder/'grounded_parent').is_dir()
parent=folder/'grounded_parent' if grounded else folder.parent/'josh_calibration'
depth_view=(folder/'depth_view').is_dir()
clips=[]
def read(f):
    return json.loads(f.read_text(encoding='utf8'))
for i in range(1,7):
    name=f'clip{i:02}'
    clip={'name':name,'tracks':[]}
    for k,src in enumerate((parent/name,folder/name)):
        if not k and not src.exists():
            raise FileNotFoundError(src)
        if k and not grounded and not (src/'distance.json').exists():
            continue
        report=read(src/'report.json')
        assert report['complete']
        r=report['stages']['refined']
        g=read(src/'distance.json')
        with np.load(src/'refined.npz') as srcq:
            t=srcq['time']
            q=srcq['qpos']
            frames=len(t)
            overlap=np.zeros(frames)
            for key in r['contacts']:
                if 'robot' in key:
                    overlap=np.maximum(overlap,srcq[key])
        assert g['moving_frames']>=g['moving_without_hand_within_1cm']
        assert frames==len(g['distance_m'])
        media=src.parent/'depth_view'/name if depth_view else src
        v=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',
                                                str(media/'refined.mp4')]))['streams'][0]
        assert int(v['nb_frames'])==frames and v['r_frame_rate']=='30/1'
        assert (v['width'],v['height'])==(1830,480)
        assert (media/'refined.jpg').stat().st_size>0
        obj=dict(np.load(src/'object_world.npz'))
        if depth_view:
            replay=read(media/'report.json')
            assert replay['complete'] and replay['method']==report['method']
            for filename in ('object_world.npz','refined.npz'):
                with np.load(src/filename) as prior, np.load(media/filename) as output:
                    assert set(output.files)==set(prior.files)
                    assert all(np.array_equal(output[a],prior[a]) for a in prior.files)
            samples=np.asarray(replay['stages']['refined']['tabletop']['samples'])
            assert samples.shape==(frames,3)
            if not k:
                clip['table']=(samples*1000).round(3).tolist()
                assoc=folder.parent/'josh_calibration'/name
                with np.load(assoc/'object_world.npz') as check:
                    assert all(np.array_equal(check[a],obj[a]) for a in obj)
                evidence=read(assoc/'association.json')
                clip['depth_pixels']=[f['depth_inliers'] for f in evidence['frames']]
                assert len(clip['depth_pixels'])==frames
                clip['onset']=evidence['summary']['onset']
            else:
                np.testing.assert_allclose(clip['table'],1000*samples,atol=.00051)
        moving=np.linalg.norm(np.gradient(obj['position'],axis=0)*30,axis=1)>.05
        gap=np.asarray(g['distance_m'])[:,0]
        assert moving.sum()==g['moving_frames']
        assert (moving & (gap>.01)).sum()==g['moving_without_hand_within_1cm']
        close_clear=int(np.count_nonzero(moving & (gap<=.01) & (gap>=-.001) & (overlap<=.001)))
        if not k:
            if grounded:
                assert report['method']=='Grounded parent' and report['joint_angles_unchanged']
                clip['grounded']=True
            original=q
            orig_obj=obj
            orig_t=t
            clip['frames']=frames
            clip['peak']=int(np.argmax(overlap)) if overlap.max() else frames//2
        else:
            assert np.array_equal(orig_t,t)
            assert all(np.array_equal(obj[a],orig_obj[a]) for a in orig_obj)
            if grounded:
                aux=read(parent/name/'comparison.json')
                for key,directory in [('parent',parent/name),('candidate',src)]:
                    assert hashlib.sha256((directory/'refined.npz').read_bytes()).hexdigest()==aux[key+'_sha256']
            else:
                assert np.array_equal(original[0,3:],q[0,3:])
                aux=read(src/'repair.json')
            np.testing.assert_allclose(q[0,:3]-original[0,:3],aux.get('initial_translation_m',[0,0,0]),atol=1e-10)
            clip['check']=[aux[j]['samples_over_1mm'] for j in ('original','residual')]
            clip['root']=aux['comparison']['max_root_delta_m']*1000
            clip['ankle']=aux['comparison']['foot_error_m_rad'][0]*1000
            clip['changed']=aux['comparison']['changed_frames']
            clip['xy']=np.round(1000*(q[0,:2]-original[0,:2]),2).tolist()
            clip['rms']=float(np.rad2deg(np.mean((q[:,7:]-original[:,7:])**2)**.5))
            clip['peak_deg']=float(np.rad2deg(abs(q[:,7:]-original[:,7:]).max()))
            clip['dense']=aux.get('final_240hz',{}).get('samples_over_1um')
            clip['hands']={n:[round(1000*v,2) for v in r['candidate_gap_m']] for n,r in aux.get('contact_recovery',{}).items()}
            clip['source_hands']={n:[round(1000*v,2) for v in r['reference_gap_m']] for n,r in aux.get('contact_recovery',{}).items()}
            clip['jerk']=[aux['comparison'][v]['joint_jerk_rms_rad_s3'] for v in ('parent','candidate')]
        record=dict(count=int(sum(overlap>.001)),peak=float(overlap.max()*1000),speed=r['peak_joint_speed_rad_s'],
                    acc=r['peak_joint_acceleration_rad_s2'],limit=r['limit_violation_rad'],support=r['support_range_mm'],
                    gap=g['moving_without_hand_within_1cm'],moving=g['moving_frames'],close_clear=close_clear,
                    frames=(np.column_stack([overlap,np.asarray(g['distance_m'])[:,0]])*1000).round(3).tolist())
        clip['tracks'].append(record)
    clips.append(clip)
assert len(clips)==6
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 · Local contact repair</title>
<style>
body{background:#101820;color:#ebf1f4;font:16px/1.5 system-ui;max-width:1480px;margin:auto;padding:20px}
small,a{color:#7ee5d6}button{border:1px solid #537080;background:#1d3240;border-radius:6px;padding:7px 12px;color:white;cursor:pointer;font:inherit}
button:hover,button.sel{background:#80e8d7;color:#0b1a20}nav{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin:12px 0}
h1{margin:6px 0}video,img{width:100%;display:block}video{aspect-ratio:1830/480}p{max-width:110ch;color:#b4cad6}input{flex:1;min-width:150px;accent-color:#7ee5d6}
table{border-collapse:collapse;white-space:nowrap}td,th{padding:6px 14px;text-align:right;border-bottom:1px solid #415461}div{overflow:auto}
canvas{width:100%;height:24px;cursor:pointer}summary{cursor:pointer}#status{font-variant-numeric:tabular-nums}
</style>
<small>JOSH · HOLOSOMA · G1 WITH DREAMCONTROL HANDS</small>
<h1>Local contact repair</h1>
<p id="info"></p><nav id="menu"></nav>
<nav id="mode"></nav>
<video id="v" muted controls playsinline></video><canvas width="1300" height="24" id="heat"></canvas>
<nav><button id="prev">−1</button><input id="s" type="range" min="0" aria-label="Frame"><button id="next">+1</button><button id="peak">Parent peak</button><button id="bad">Next overlap</button></nav>
<div id="status"></div><div id="support"></div><nav id="inspect"></nav><p id="audit"></p>
<p id="detail"></p>
<nav id="files"></nav>
<details><summary>Three synchronized timestamps for every available version</summary><div id="stills"></div></details>
<h2>All six clips</h2>
<p id="totals"></p>
<div><table><thead><tr><th>Clip</th><th>Motion</th><th>Overlap frames</th><th>Peak mm</th><th>Far / moving</th><th>Near and clear / moving</th><th>Peak rad/s</th><th>Peak rad/s²</th></tr></thead><tbody id="stats"></tbody></table></div>
<p>Overlaps count frames with more than 1 mm of robot penetration at 30 Hz. Red marks those frames on the timeline. The image shows the original video, the registered collision geometry in the source camera, and an alternate view. Distances use the nearest hand or wrist yaw geometry. Far means more than 1 cm away while object speed exceeds 5 cm/s. These checks cannot establish grasp or dynamic stability.</p>
<p>Near and clear counts moving frames with a hand or wrist within 1 cm and no robot penetration over 1 mm anywhere. Frames with a nearby hand and a collision are excluded from both proximity columns.</p>
<details open><summary>How to interpret these motions</summary>
<p id="origin"></p>
<p>All clips keep the same clock, camera and calibrated object path. The object moves independently of the G1. A visible gap means the hand has lost contact, even when the object continues to move.</p>
<p>Contact normals guide a local IK solve over 64 frames with 20 frames of overlap. Window joins and smaller arm corrections are checked between frames. The solver can shift the entire stance when the hip obstructs the object. The XYZ position in each motion is in metres in the room frame, followed by a wxyz quaternion and the joint angles in radians. Each motion file includes times and joint names.</p>
<p>The dense check uses registered collision shapes, interpolating translations and angles linearly with normalized quaternion interpolation. It checks the robot against itself, the room and the object. Static room versus object distances use 30 Hz. No continuous-time guarantee, full mesh clearance or balance test is implied.</p>
<a href="../kimodo_validation/placement/index.html">View the independent object paths</a>
</details>
<script>
const clips=DATA, g=id=>document.getElementById(id),video=g('v'),s=g('s'),bar=g('heat'),labels=['Parent','Window IK'];
const grounded=!!clips[0].grounded;
if(grounded)labels[0]='Parent · Grounding only';
g('origin').textContent=grounded?'Parent uses JOSH with Pi3X initialization and Holosoma retargeting. Only root height was adjusted for floor and mat support. All joint angles, root orientation and horizontal position match the registered retargeting. Window IK retains the earlier placement and arm edits plus the windowed corrections. Differences include all of those edits.':'The parent includes JOSH, Pi3X initialization, Holosoma retargeting and earlier floor and arm edits.';
const total=clips.filter(c=>c.tracks.length>1).length;
g('info').textContent=total?total+' of 6 repairs available. Switch versions at the same time. Use Parent peak to inspect the original collision.':'Baseline only. The collision repair has not run on these clips yet.';
if(total===6&&clips.every(c=>Number.isInteger(c.dense))){
 const sum=f=>clips.reduce((a,c)=>a+f(c),0);
 const compare=field=>[0,1].map(k=>sum(c=>c.tracks[k][field])).join(' → ');
 g('totals').textContent='Robot penetration over 1 mm occurred in '+compare('count')+' of '+sum(c=>c.frames)+' video frames. Across '+sum(c=>8*c.frames-7).toLocaleString()+' repaired poses sampled at 240 Hz, '+sum(c=>c.dense)+' exceeded 1 μm. During the '+sum(c=>c.tracks[1].moving)+' frames of object movement, the nearest hand or wrist was farther than 1 cm in '+compare('gap')+' frames. Near and clear frames changed from '+compare('close_clear')+'.';
}
let ci=2,ver=0,t=0;
const path=(k,sub='')=>(k?'':grounded?'grounded_parent/':'../josh_calibration/')+sub+clips[ci].name+'/';
const media=k=>path(k,clips[ci].table?'depth_view/':'');
function draw(f){
 const c=clips[ci],a=c.tracks[ver].frames;t=Math.min(c.frames-1,Math.max(0,f));s.value=t;
 const ctx=bar.getContext('2d'),w=bar.width/c.frames;
 a.forEach((r,i)=>{ctx.fillStyle=r[0]>1?'#ec785d':'#2a5064';ctx.fillRect(i*w,0,Math.ceil(w),24)});ctx.fillStyle='white';ctx.fillRect(t*w,0,3,24);
 g('status').textContent=c.name+' · '+labels[ver]+' · Frame '+t+' / '+(c.frames-1)+' · '+(t/30).toFixed(2)+' s · Penetration '+a[t][0].toFixed(2)+' mm · Hand gap '+a[t][1].toFixed(1)+' mm';
 const hands=ver?c.hands:c.source_hands;
 if(hands?.right)g('status').textContent+=' · Right hand '+hands.right[t].toFixed(1)+' mm';
 if(c.table){
   const [gap,z,margin]=c.table[t];
   const edge=margin>=0?margin.toFixed(1)+' mm inside edge':(-margin).toFixed(1)+' mm beyond edge';
   g('support').textContent='Object to tabletop '+gap.toFixed(2)+' mm · Base height relative to tabletop '+z.toFixed(2)+' mm · Footprint '+edge+' · '+(c.depth_pixels[t]?c.depth_pixels[t]+' JOSH depth pixels':'No direct JOSH depth on this frame');
 }
}
function jump(f){video.pause();draw(f);video.currentTime=(t+.1)/30}
function btn(name,fn,on){const b=document.createElement('button');b.textContent=name;b.onclick=fn;b.classList.toggle('sel',on);return b}
function load(i,k,f){
 ci=i;ver=k;const c=clips[i];s.max=c.frames-1;video.pause();video.ontimeupdate=null;
 video.onloadedmetadata=()=>{jump(f);video.ontimeupdate=()=>draw(Math.floor(video.currentTime*30))};
 video.src=media(k)+'refined.mp4';video.load();draw(f);
 if(c.table)g('inspect').replaceChildren(btn('Start',()=>jump(0)),btn('Object motion onset',()=>jump(c.onset)),btn('Last frame',()=>jump(c.frames-1)));
 g('mode').replaceChildren(...c.tracks.map((_,j)=>btn(labels[j],()=>load(i,j,t),k==j)));
 g('menu').replaceChildren(...clips.map((cc,j)=>btn((j+1)+' · '+(j<2?'Table bottle':j<4?'Floor bottle':'Crate'),()=>load(j,grounded?k:cc.tracks.length-1,cc.table?0:cc.peak),i==j)));
 g('files').innerHTML=['refined.mp4','refined.npz','object_world.npz','report.json','distance.json',...(ver?['repair.json']:[])].map((x,j)=>'<a href="'+(j===0?media(k):path(k))+x+'">'+['Video','G1 motion','Object poses','Collision pairs','Gaps',grounded?'Original solver log':'Repair log'][j]+'</a>').join(' ');
 if(c.table)g('files').innerHTML+='<a href="'+media(k)+'report.json">Table distances</a><a href="../josh_calibration/'+c.name+'/association.mp4">Mask and depth evidence</a>';
 if(grounded)g('files').innerHTML+='<a href="'+path(0)+'comparison.json">Grounded comparison</a>';
 g('bad').disabled=!c.tracks[k].count;
 g('audit').textContent=c.check?'At 120 Hz, '+c.check[0]+' → '+c.check[1]+' samples over 1 mm. '+c.changed+' poses changed. Peak root displacement '+c.root.toFixed(1)+' mm. Peak ankle change '+c.ankle.toFixed(2)+' mm.':'Parent only. Object calibration is fixed.';
 g('stills').innerHTML=c.tracks.map((_,j)=>'<p>'+labels[j]+'</p><img loading="lazy" alt="'+labels[j]+'" src="'+media(j)+'refined.jpg">').join('');
 g('detail').textContent=c.xy?'Initial XY shift ['+c.xy.join(', ')+'] mm · Joint change '+c.rms.toFixed(2)+'° RMS, '+c.peak_deg.toFixed(1)+'° peak · Joint jerk RMS '+c.jerk.map(x=>x.toFixed(1)).join(' → ')+' rad/s³.':'';
}
s.oninput=()=>jump(+s.value);g('prev').onclick=()=>jump(t-1);g('next').onclick=()=>jump(t+1);
g('peak').onclick=()=>jump(clips[ci].peak);
g('bad').onclick=()=>{let a=clips[ci].tracks[ver].frames;for(let j=1;j<=a.length;j++){let f=(t+j)%a.length;if(a[f][0]>1){jump(f);break}}};
bar.onclick=e=>jump(Math.floor(e.offsetX*clips[ci].frames/bar.clientWidth));
g('stats').innerHTML=clips.map(c=>c.tracks.map((a,j)=>'<tr>'+[c.name,labels[j],a.count+' / '+c.frames,a.peak.toFixed(2),a.gap+' / '+a.moving,a.close_clear+' / '+a.moving,a.speed.toFixed(1),a.acc.toFixed(1)].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')).join('');
if(clips[0].table)ci=0;
load(ci,grounded?0:clips[ci].tracks.length-1,clips[ci].table?0:clips[ci].peak);
if(video.requestVideoFrameCallback){function paint(now,v){if(!video.paused)draw(Math.round(v.mediaTime*30));video.requestVideoFrameCallback(paint)}video.requestVideoFrameCallback(paint)}
</script></html>"""
folder.mkdir(exist_ok=True)
(folder/'index.html').write_text(html.replace('=DATA,','='+json.dumps(clips,allow_nan=False)+','),encoding='utf8')
print('Matched clips',len(clips),'repairs',sum(len(c['tracks'])-1 for c in clips))
