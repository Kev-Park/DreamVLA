"""Assemble an offline, frame-synchronized comparison of local grip results."""
from pathlib import Path
import argparse
import json
import os
import subprocess

import numpy as np


def inspect(folder, destination):
    report=json.loads((folder/'report.json').read_text())
    if not report['complete'] or report['accepted']:
        raise ValueError(f'Expected a completed candidate in {folder}')
    audit=json.loads((folder/'grasp.json').read_text())
    view=json.loads((folder/'source_view.json').read_text())
    with np.load(folder/'object_world.npz') as obj:
        clock=obj['time']
    row=dict(name=report['clip'],base=Path(os.path.relpath(folder,destination)).as_posix(),
             interval=report['contact_interval'],frames=len(clock),source=folder.parent.name)
    if (folder/'normals.json').is_file():
        normals=json.loads((folder/'normals.json').read_text())
        row['degrees']=[round(normals[k]['median_deg'],2) if normals[k]['median_deg'] is not None
                        else None for k in ('parent','refined')]
        row['normal_frames']=[len(normals[k]['frames']) for k in ('parent','refined')]
        if 'approach' in report:
            approach=report['approach']
            row['arc']={k:[round(approach[v][k],3) for v in ('parent','candidate')]
                        for k in ('length_m','peak_speed')}
            row['arc']['frames']=[approach['parent']['start'],approach['parent']['end']]
    for key in ('parent','refined'):
        with np.load(folder/(key+'.npz')) as f:
            np.testing.assert_array_equal(clock,f['time'])
            assert len(f['qpos'])==len(clock) and np.isfinite(f['qpos']).all()
            if key=='parent':
                initial=f['qpos'][:,:3]
            else:
                row['peak_placement_mm']=1000*float(np.linalg.norm(f['qpos'][:,:3]-initial,axis=1).max())
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=width,height,nb_frames,r_frame_rate','-of','json',
            str(folder/(key+'.mp4'))]))['streams'][0]
        if (meta['width'],meta['height'],meta['r_frame_rate'],int(meta['nb_frames']))!=(1830,480,'30/1',len(clock)):
            raise ValueError(f'Mismatched video {folder} {key}')
        arm=audit[key]
        timing=audit['comparison']['parent' if key=='parent' else 'candidate']
        item=row[key]=dict(arm['summary'])
        wrist=view['parent_vs_josh' if key=='parent' else 'candidate_vs_josh']
        item['wrist_px']=[round(wrist[side+'_wrist']['median_px'],1) for side in sorted(report['hands'])]
        item['support_mm']=[round(1000*z,3) for z in arm['support_range_m']]
        item.update(peak_mm=1000*arm['collision_240hz']['peak_m'],hits=arm['collision_240hz']['samples_over_1um'],
                    jerk=round(timing['joint_jerk_rms_rad_s3'],1),peak_velocity=round(timing['joint_derivatives'][0],1),
                    joint_limit=report['stages'][key]['limit_violation_rad'],samples={})
        for r in arm['frames']:
            item['samples'][r['frame']]=dict(pair=r['pair'],near=r['near'],static=r['static'],
                drift=round(1000*r['drift'],1),
                mm={s:[round(1000*h[k],2) for k in ('thumb','index','middle')] for s,h in r['digits'].items()})
    trial=report.get('retry',{})
    row['xy']=[round(z*1000,1) for z in trial.get('constant_xy_m',[0,0])]
    row['ankle_mm']=1000*trial.get('ankle_residual_m',audit['comparison']['foot_error_m_rad'][0])
    row['sides']=' / '.join(sorted(report['hands']))
    if row['parent']['samples'].keys()!=row['refined']['samples'].keys() or view['frames']!=len(clock):
        raise ValueError('Inconsistent reference frames')
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    a=p.parse_args()
    rows=[inspect(d,a.destination) for d in a.folders]
    if len({r['name'] for r in rows})!=len(rows):
        raise ValueError('Expected one candidate per clip')
    a.destination.mkdir(exist_ok=True,parents=True)
    (a.destination/'index.html').write_text(PAGE.replace('__DATA__',json.dumps(rows,allow_nan=False,separators=(',',':'))),
                                            encoding='utf8')
    for key in ('parent','refined'):
        print(key,{k:sum(v[key][k] for v in rows) for k in ('moving','near','pair','static','hits')})
        for v in rows:
            x=v[key].copy()
            del x['samples']
            print(v['name'],x)


PAGE="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DreamControl grasp review</title>
<style>
*{box-sizing:border-box}body{max-width:1460px;margin:auto;background:#0c161f;color:#e5ecf1;font:16px/1.45 system-ui;padding:1.7vw}
a{color:#9de7f9}h1,h2,p{margin:6px 0 10px}nav{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin:10px 0}
button,select{padding:7px 12px;border:1px solid #587181;color:inherit;background:#18303e;font:inherit;border-radius:5px;cursor:pointer}
button.chosen,button:hover{background:#8ee0ca;color:#0b2025}button:disabled{opacity:.5}video{width:100%;display:block;max-height:34vh;background:#04090c}
label,small{color:#a9bfcd}small{display:block}article{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right}
td,th{padding:7px;border-bottom:1px solid #2a4554;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}
.warn{color:#ffc177}#bar{display:flex;height:14px;background:#0a1117}#bar span{flex:1}
input{display:block;width:100%;margin:3px 0 8px}strong{color:#9ce4ce}.note{color:#bdd2dc;font-size:14px}section{margin-bottom:7px}
</style>
<h1>DreamControl &middot; articulated grasps</h1>
<p>Paired kinematic candidates &middot; 30 fps &middot; independent object track &middot; no physics or policy playback</p>
<nav id="clips"></nav>
<section id="before"><label id="parentLabel">Earlier hierarchical IK</label><video id="p" muted playsinline preload="auto"></video></section>
<section><label id="candidateLabel">Object-relative grasp refinement</label><video id="q" muted playsinline preload="auto"></video></section>
<div id="bar"></div><input id="slider" type="range" min="0" value="0" aria-label="Video frame">
<nav>
<button id="play">Play</button><button id="back">Previous frame</button><button id="next">Next frame</button>
<button id="grip">Target grip onset</button><button id="bad">Next digit gap</button><button id="weak">Next static miss</button><button id="end">Target hold end</button>
<select id="speed" aria-label="Playback speed"><option value=".25">0.25x</option><option value=".5" selected>0.5x</option><option value="1">1x</option></select>
<label><input id="both" type="checkbox" style="display:inline;width:auto" checked> Show parent</label><strong id="time"></strong></nav>
<div id="detail"></div><p id="normal"></p><p id="route"></p>
<p class="note">The strip covers frames where object speed exceeds 5 cm/s. Green indicates a positive static support screen and the digit pair within 2 mm. Blue means the pair is near. Orange indicates a missing digit pair. Pink indicates a hand farther than 10 mm.</p>
<article><table><thead><tr><th>Motion</th><th>Near / moving</th><th>Digit pair / moving</th><th>Static / moving</th><th>Drift p95 (mm)</th><th>Jerk RMS (rad/s&sup3;)</th><th>Peak overlap (mm)</th></tr></thead><tbody id="numbers"></tbody></table></article>
<p id="files"></p><p class="note" id="stance"></p><p class="note" id="wrist"></p>
<h2>All candidates</h2>
<p class="note" id="total"></p>
<article><table><thead><tr><th>Clip</th><th>Moving</th><th>Near</th><th>Digit pair</th><th>Static</th><th>Drift p95 (mm)</th><th>Jerk RMS, parent → refined</th><th>Overlaps</th></tr></thead><tbody id="all"></tbody></table></article>
<details><summary>Measurement definitions and limitations</summary>
<p>Near requires all task hands within 10 mm of the object and includes the wrist. The digit check requires each active thumb and at least one index or middle finger within 2 mm. It does not establish force closure. Drift measures the largest displacement of a distal finger collider center in object coordinates since the first moving frame. Drift can include closure, rolling and release.</p>
<p>The optimistic static screen treats digit gaps under 1 mm as possible contacts with a friction pyramid capped at 0.5 and a 50 N normal force budget per hand. It asks whether those contacts could balance the modeled weight and moment. It does not measure load, certify a grip or check dynamic balance. Collision checks sample enabled robot pairs at 240 Hz using the registered collision geometry. Unseen scene surfaces and object orientation remain inferred.</p>
</details>
<script>
const rows=__DATA__, el=k=>document.getElementById(k),p=el('p'),q=el('q'),s=el('slider');
let r,frame=0,playing=false,version=0;
const sum=(key,stage='refined')=>rows.reduce((n,x)=>n+x[stage][key],0);
el('total').textContent='Across '+sum('moving')+' moving frames, the digit check went from '+sum('pair','parent')+' to '+sum('pair')+' and the static screen went from '+sum('static','parent')+' to '+sum('static')+'. Counts are per frame. A pass does not establish task success.';
el('all').innerHTML=rows.map((x,i)=>{
 const m=x.refined;
 return '<tr><td><button onclick="choose('+i+');window.scrollTo(0,0)">'+x.name+'</button></td>'+
 [m.moving,m.near,m.pair,m.static,m.p95_drift_mm,x.parent.jerk+' → '+m.jerk,m.hits].map(v=>'<td>'+v+'</td>').join('')+'</tr>';
}).join('');
function choose(i){
 stop();const v=++version;r=rows[i];s.max=r.frames-1;el('clips').replaceChildren(...rows.map((x,j)=>{
 const b=document.createElement('button');b.textContent=x.name+' / '+(Number(x.name.slice(-2))<5?'Bottle':'Crate');b.className=i===j?'chosen':'';b.onclick=()=>choose(j);return b}));
 const ready=[p,q].map((vid,j)=>new Promise(ok=>{vid.onloadedmetadata=ok;vid.src=r.base+'/'+['parent','refined'][j]+'.mp4';vid.load()}));
 Promise.all(ready).then(()=>{if(v===version)seek(r.arc?r.arc.frames[0]:+Object.keys(r.refined.samples)[0])});
 el('bar').innerHTML=Array.from({length:r.frames},(_,f)=>{const d=r.refined.samples[f];return '<span style="background:'+
 (!d?'#21333e':!d.near?'#ef8297':!d.pair?'#f1b86b':d.static?'#56ddae':'#72b8e9')+'"></span>'}).join('');
 el('numbers').innerHTML=['parent','refined'].map(k=>{const m=r[k];return '<tr><td>'+k+'</td>'+[m.near,m.pair,m.static].map(v=>'<td>'+v+' / '+m.moving+'</td>').join('')+'<td>'+m.p95_drift_mm+'</td><td>'+m.jerk+'</td><td class="'+(m.hits?'warn':'')+'">'+m.peak_mm.toFixed(4)+'</td></tr>'}).join('');
 el('parentLabel').textContent=r.degrees?'Previous articulated grasp':'Earlier hierarchical IK';
 el('candidateLabel').textContent=r.degrees?'Contact-normal refinement':'Object-relative grasp refinement';
 el('normal').textContent=r.degrees?'Median opposition error, parent → candidate, '+r.degrees.join('° → ')+'°. Measured on '+r.normal_frames.join(' / ')+' moving frames with all three digit surfaces within 9 mm. Smaller angles mean the thumb normal is more directly opposed to the average finger normal. For two hands the larger angle counts.':'';
 el('route').textContent=r.arc?'Approach, frames '+r.arc.frames.join('–')+'. Wrist path relative to the bottle '+r.arc.length_m.join(' → ')+' m. Peak speed '+r.arc.peak_speed.join(' → ')+' m/s.':'';
 el('files').innerHTML=['parent.mp4','refined.mp4','refined.npz','object_world.npz','grasp.json','report.json','source_view.json',...(r.degrees?['normals.json']:[])].map(x=>'<a href="'+r.base+'/'+x+'">'+x+'</a>').join(' &nbsp; ');
 el('stance').textContent=r.source+' | Fixed XY shift ['+r.xy.join(', ')+'] mm. Peak pelvis displacement '+r.peak_placement_mm.toFixed(1)+' mm. Peak ankle error after placement and reseating '+r.ankle_mm.toFixed(3)+' mm. Nearest sole gap '+r.refined.support_mm.join(' to ')+' mm. '+(r.refined.hits?'Review residual penetrations. ':'')+'Unverified candidate.';
 el('wrist').textContent='Median projected '+r.sides+' wrist difference from JOSH at source resolution, in pixels. Parent '+r.parent.wrist_px.join(' / ')+', refined '+r.refined.wrist_px.join(' / ')+'. Diagnostic only. Grip timing uses object motion as a proxy.';
 el('bad').disabled=r.refined.pair===r.refined.moving;
 el('weak').disabled=r.refined.static===r.refined.moving;
}
function draw(f){
 frame=Math.max(0,Math.min(r.frames-1,f));s.value=frame;el('time').textContent=r.name+' / '+frame+' / '+(frame/30).toFixed(2)+' s';
 const a=r.refined.samples[frame];el('detail').textContent=a?Object.entries(a.mm).map(([side,v])=>side+' thumb, index, middle  '+v.join(' / ')+' mm').join('   |   ')+'   |   static screen '+(a.static?'passed':'failed')+'   |   finger drift '+r.parent.samples[frame].drift+' → '+a.drift+' mm':'Outside the speed-based measurement interval';
}
function stop(){playing=false;q.pause();p.pause();el('play').textContent='Play'}
function seek(f){stop();draw(f);p.currentTime=q.currentTime=(frame+.15)/30}
function tick(){if(!playing)return;draw(Math.floor(q.currentTime*30));if(Math.abs(p.currentTime-q.currentTime)>.045)p.currentTime=q.currentTime;requestAnimationFrame(tick)}
el('play').onclick=()=>{if(playing)return stop();if(frame===r.frames-1)seek(0);p.playbackRate=q.playbackRate=+el('speed').value;p.play();q.play();playing=true;el('play').textContent='Pause';tick()};
el('speed').onchange=()=>p.playbackRate=q.playbackRate=+el('speed').value;
el('back').onclick=()=>seek(frame-1);el('next').onclick=()=>seek(frame+1);el('grip').onclick=()=>seek(r.interval[0]);el('end').onclick=()=>seek(r.interval[1]);
function jump(key){for(let i=1;i<=r.frames;i++){const f=(frame+i)%r.frames,d=r.refined.samples[f];if(d&&!d[key])return seek(f)}}
el('bad').onclick=()=>jump('pair');el('weak').onclick=()=>jump('static');
el('both').onchange=()=>el('before').hidden=!el('both').checked;q.onended=stop;s.oninput=()=>seek(+s.value);
choose(Math.max(0,rows.findIndex(x=>x.arc)));
</script></html>"""


if __name__=='__main__':
    main()
