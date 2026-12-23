"""Build the local G1 contact repair comparison after pulling a study next to josh_calibration."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np

folder=Path(sys.argv[1]).resolve()
parent=folder.parent/'josh_calibration'
clips=[]
def read(f):
    return json.loads(f.read_text(encoding='utf8'))
for i in range(1,7):
    name=f'clip{i:02}'
    clip={'name':name,'tracks':[]}
    for k,src in enumerate((parent/name,folder/name)):
        if not k and not src.exists():
            raise FileNotFoundError(src)
        if k and not (src/'distance.json').exists():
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
        v=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',
                                                str(src/'refined.mp4')]))['streams'][0]
        assert int(v['nb_frames'])==frames and v['r_frame_rate']=='30/1'
        assert (v['width'],v['height'])==(1830,480)
        assert (src/'refined.jpg').stat().st_size>0
        obj=dict(np.load(src/'object_world.npz'))
        if not k:
            original=q
            orig_obj=obj
            orig_t=t
            clip['frames']=frames
            clip['peak']=int(np.argmax(overlap)) if overlap.max() else frames//2
        else:
            assert np.array_equal(orig_t,t) and np.array_equal(original[0,3:],q[0,3:])
            assert all(np.array_equal(obj[a],orig_obj[a]) for a in orig_obj)
            aux=read(src/'repair.json')
            np.testing.assert_allclose(q[0,:3]-original[0,:3],aux.get('initial_translation_m',[0,0,0]),atol=1e-10)
            clip['check']=[aux[j]['samples_over_1mm'] for j in ('original','residual')]
            clip['root']=aux['comparison']['max_root_delta_m']*1000
            clip['ankle']=aux['comparison']['foot_error_m_rad'][0]*1000
            clip['changed']=aux['comparison']['changed_frames']
        record=dict(count=int(sum(overlap>.001)),peak=float(overlap.max()*1000),speed=r['peak_joint_speed_rad_s'],
                    acc=r['peak_joint_acceleration_rad_s2'],limit=r['limit_violation_rad'],support=r['support_range_mm'],
                    gap=g['moving_without_hand_within_1cm'],moving=g['moving_frames'],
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
<div id="status"></div><p id="audit"></p>
<nav id="files"></nav>
<details><summary>Three synchronized timestamps for every available version</summary><div id="stills"></div></details>
<h2>All six clips</h2>
<div><table><thead><tr><th>Clip</th><th>Motion</th><th>Overlap frames</th><th>Peak mm</th><th>Far / moving</th><th>Peak rad/s</th><th>Peak rad/s²</th></tr></thead><tbody id="stats"></tbody></table></div>
<p>Overlaps count frames with more than 1 mm of robot penetration at 30 Hz. Red marks those frames on the timeline. The image shows the original video, the registered collision geometry in the source camera, and an alternate view. Distances use the nearest hand or wrist yaw geometry. Far means more than 1 cm away while object speed exceeds 5 cm/s. These checks cannot establish grasp or dynamic stability.</p>
<script>
const clips=DATA, g=id=>document.getElementById(id),video=g('v'),s=g('s'),bar=g('heat'),labels=['Parent','Window IK'];
const total=clips.filter(c=>c.tracks.length>1).length;
g('info').textContent=total?total+' of 6 repairs available. Switch versions at a fixed time.':'Baseline only. The collision repair has not run on these clips yet.';
let ci=2,ver=0,t=0;
const path=k=>(k?'':'../josh_calibration/')+clips[ci].name+'/';
function draw(f){
 const c=clips[ci],a=c.tracks[ver].frames;t=Math.min(c.frames-1,Math.max(0,f));s.value=t;
 const ctx=bar.getContext('2d'),w=bar.width/c.frames;
 a.forEach((r,i)=>{ctx.fillStyle=r[0]>1?'#ec785d':'#2a5064';ctx.fillRect(i*w,0,Math.ceil(w),24)});ctx.fillStyle='white';ctx.fillRect(t*w,0,3,24);
 g('status').textContent=c.name+' · '+labels[ver]+' · Frame '+t+' / '+(c.frames-1)+' · '+(t/30).toFixed(2)+' s · Penetration '+a[t][0].toFixed(2)+' mm · Hand gap '+a[t][1].toFixed(1)+' mm';
}
function jump(f){video.pause();draw(f);video.currentTime=(t+.1)/30}
function btn(name,fn,on){const b=document.createElement('button');b.textContent=name;b.onclick=fn;b.classList.toggle('sel',on);return b}
function load(i,k,f){
 ci=i;ver=k;const c=clips[i];s.max=c.frames-1;video.pause();video.ontimeupdate=null;
 video.onloadedmetadata=()=>{jump(f);video.ontimeupdate=()=>draw(Math.floor(video.currentTime*30))};
 video.src=path(k)+'refined.mp4';video.load();draw(f);
 g('mode').replaceChildren(...c.tracks.map((_,j)=>btn(labels[j],()=>load(i,j,t),k==j)));
 g('menu').replaceChildren(...clips.map((cc,j)=>btn((j+1)+' · '+(j<2?'Table bottle':j<4?'Floor bottle':'Crate'),()=>load(j,cc.tracks.length-1,cc.peak),i==j)));
 g('files').innerHTML=['refined.mp4','refined.npz','report.json','distance.json',...(ver?['repair.json']:[])].map(x=>'<a href="'+path(k)+x+'">'+x+'</a>').join(' ');
 g('audit').textContent=c.check?'At 120 Hz, '+c.check[0]+' → '+c.check[1]+' samples over 1 mm. '+c.changed+' poses changed. Peak root displacement '+c.root.toFixed(1)+' mm. Peak ankle change '+c.ankle.toFixed(2)+' mm.':'Parent only. Object calibration is fixed.';
 g('stills').innerHTML=c.tracks.map((_,j)=>'<p>'+labels[j]+'</p><img loading="lazy" alt="'+labels[j]+'" src="'+path(j)+'refined.jpg">').join('');
}
s.oninput=()=>jump(+s.value);g('prev').onclick=()=>jump(t-1);g('next').onclick=()=>jump(t+1);
g('peak').onclick=()=>jump(clips[ci].peak);
g('bad').onclick=()=>{let a=clips[ci].tracks[ver].frames;for(let j=1;j<=a.length;j++){let f=(t+j)%a.length;if(a[f][0]>1){jump(f);break}}};
bar.onclick=e=>jump(Math.floor(e.offsetX*clips[ci].frames/bar.clientWidth));
g('stats').innerHTML=clips.map(c=>c.tracks.map((a,j)=>'<tr>'+[c.name,labels[j],a.count+' / '+c.frames,a.peak.toFixed(2),a.gap+' / '+a.moving,a.speed.toFixed(1),a.acc.toFixed(1)].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')).join('');
load(ci,clips[ci].tracks.length-1,clips[ci].peak);
</script></html>"""
folder.mkdir(exist_ok=True)
(folder/'index.html').write_text(html.replace('=DATA,','='+json.dumps(clips,allow_nan=False)+','),encoding='utf8')
print('Matched clips',len(clips),'repairs',sum(len(c['tracks'])-1 for c in clips))
