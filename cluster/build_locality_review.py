"""Build the offline review from paired, downloaded 30 Hz motion studies."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def study(root, selection):
    rows = []
    table = []
    for number in range(1, 7):
        name = f"clip{number:02}"
        baseline = root / "window_ik_v8"
        ref = baseline / "grounded_parent" / name
        data = dict(np.load(ref / "refined.npz"))
        obj = dict(np.load(ref / "object_world.npz"))
        q = data["qpos"]
        n = len(q)
        moving = np.linalg.norm(np.gradient(obj["position"],axis=0)*30,axis=1) > .05
        reference = read(ref / "comparison.json")
        sources = [("Grounded parent",ref), ("Window IK",baseline / name)]
        sources.extend((f"Locality v{i}",root / f"locality_ik_v{i}" / name)
                       for i in range(1, max(selection)+1) if (root/f"locality_ik_v{i}"/name/"distance.json").exists())
        group = dict(name=name, frames=n, moving=moving.tolist(), count=int(moving.sum()),
                     onset=read(root/"josh_calibration"/name/"association.json")["summary"]["onset"], variants=[])
        for j,(label,src) in enumerate(sources):
            if label==f"Locality v{selection[number-1]}":
                group["chosen"]=j
            media = src.parent / "depth_view" / name if j<2 else src
            motion = dict(np.load(src / "refined.npz"))
            track = dict(np.load(src / "object_world.npz"))
            assert all(np.array_equal(track[k],obj[k]) for k in obj)
            assert all(np.array_equal(motion[k],data[k]) for k in ["time","joint_names"])
            report = read(media/"report.json")
            assert report["complete"] and (media/"refined.jpg").stat().st_size
            video = json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",
                                                     str(media/"refined.mp4")]))["streams"][0]
            assert (int(video["nb_frames"]),video["r_frame_rate"],video["width"],video["height"])==(n,"30/1",1830,480)
            metrics = report["stages"]["refined"]
            repair = read(src/"repair.json") if j>=2 else reference
            x = motion["qpos"]
            diff = np.degrees(x[:,7:]-q[:,7:])
            jerk = np.diff(x[:,7:],n=3,axis=0)*27000
            peak = int(np.argmax(np.max(abs(jerk),axis=1)))+2
            overlap = np.maximum.reduce([np.zeros(n)]+[v for k,v in motion.items() if "robot" in k])
            hands = repair["contact_recovery"]
            gaps = np.array([hands[s]["candidate_gap_m" if j else "reference_gap_m"] for s in ("left","right")]).T
            close = ((gaps>=-.001)&(gaps<=.01))[:,1 if number<=4 else 0:].all(1)
            good = moving & close & (overlap<=.001)
            d = np.linalg.norm(x[:,:2]-q[:,:2],axis=1)
            contact = np.array(metrics["tabletop"]["samples"])[:,0]
            near = int(good.sum())
            rec=dict(label=label, source=src.relative_to(root).as_posix(), media=media.relative_to(root).as_posix(),
                     jerk=rms(jerk), peak=peak, drift=rms(diff), max_deg=float(abs(diff).max()),
                     shift=float(d.max()*1000), hits=int(sum(overlap>.001)), worst=int(np.argmax(overlap)),
                     dense=repair["final_240hz"]["samples_over_1um"] if j else None,
                     near=near,limit=metrics["limit_violation_rad"],sole=metrics["support_range_mm"],
                     series=(1000*np.c_[overlap,gaps,contact]).round(3).tolist())
            group["variants"].append(rec)
        assert "chosen" in group
        rows.append(group)
    for j in [0,1,None]:
        variants=[g["variants"][j if j is not None else g["chosen"]] for g in rows]
        def combined(key,pad):
            return float(np.sqrt(np.average([v[key]**2 for v in variants],weights=[g["frames"]-pad for g in rows])))
        table.append(dict(jerk=combined("jerk",3),drift=combined("drift",0),
                          collisions=sum(v["hits"] for v in variants),near=sum(v["near"] for v in variants),
                          max_shift=max(v["shift"] for v in variants),max_angle=max(v["max_deg"] for v in variants),
                          dense=sum(v["dense"] for v in variants) if j!=0 else None))
    return dict(rows=rows,summary=table)


PAGE="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 motion comparison</title>
<style>
body{max-width:1500px;margin:auto;padding:22px;background:#10191f;color:#e2edf1;font:16px/1.45 system-ui}
h1{margin:0 0 4px}nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0}
button,select{padding:8px 12px;border-radius:6px;background:#1d303c;border:1px solid #557281;font:inherit;color:inherit}
button{cursor:pointer}button.on,button:hover{background:#84ebcf;color:#0b2427}
a,small{color:#8debd5}video,img{width:100%;display:block}video{aspect-ratio:1830/480;background:black}
input{flex:1;min-width:110px;accent-color:#70efc7}p{max-width:115ch;color:#b6cdd7}
div{overflow:auto;font-variant-numeric:tabular-nums}table{border-collapse:collapse;white-space:nowrap}
td,th{padding:6px 12px;text-align:right;border-bottom:1px solid #344957}tr.on{color:#84ebcf}summary{cursor:pointer}
</style>
<small>JOSH + Pi3X &nbsp; / &nbsp; HOLOSOMA &nbsp; / &nbsp; DREAMCONTROL G1</small>
<h1>Joint motion and contact review</h1>
Switch methods at the same frame. Each video shows the reference, source-camera replay and an alternate view.
<nav id="clips"></nav><nav id="methods"></nav>
<video muted playsinline controls id="v"></video>
<nav><button id="back">−1</button><input type="range" id="s" min="0" aria-label="Frame"><button id="next">+1</button>
<button id="start">Start</button><button id="onset">Object moves</button><button id="peak">Peak jerk</button>
<button id="bad">Peak penetration</button><button id="far">Next missed reach</button></nav>
<div id="stat"></div><nav id="files"></nav>
<details><summary>Three matched timestamps across versions</summary><div id="stills"></div></details>
<h2 id="title"></h2><div id="local"></div>
<h2>All six clips</h2><div id="summary"></div>
<p>Jerk and pose change are RMS values across 43 hinge joints. Pose change is measured against the grounded parent.
The root column gives the largest horizontal translation. Overlap counts video frames with robot penetration above 1 mm.
The 240 Hz column counts interpolated samples above 1 µm in the registered collision geometry.</p>
<p>Near counts moving frames with the right hand or wrist within 10 mm of the bottle, or both hands or wrists within 10 mm of the crate,
and no robot penetration above 1 mm. Object speed must exceed 5 cm/s. The object path is fixed. Proximity cannot establish a grasp,
load support or dynamic stability. Negative gaps indicate penetration.</p>
<p>The grounded parent has only vertical adjustment. Window IK includes earlier correction stages. Locality IK starts from the grounded parent,
uses overlapping windows, prioritizes the involved chain and separately checks clearance between frames. Earlier trials are available for diagnosis.</p>
<script>
const study=PAYLOAD, $=id=>document.getElementById(id), v=$('v'), slider=$('s');
let c=0, j=0, t=0;
const group=()=>study.rows[c], rec=()=>group().variants[j];
function button(name,fn,on){const b=document.createElement('button');b.textContent=name;b.onclick=fn;if(on)b.className='on';return b}
function draw(f){
 t=Math.min(group().frames-1,Math.max(0,f));slider.value=t;const [d,l,r,h]=rec().series[t];
 $('stat').textContent='Frame '+t+' · '+(t/30).toFixed(2)+' s · Robot overlap '+d.toFixed(2)+' mm · Left hand '+l.toFixed(1)+' mm · Right hand '+r.toFixed(1)+' mm · Table gap '+h.toFixed(1)+' mm'+(group().moving[t]?' · Object moving':'');
}
function seek(f){v.pause();draw(f);v.currentTime=(t+.05)/30}
function table(headers,rows,highlight){return '<table><tr>'+headers.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map((r,i)=>'<tr class="'+(i===highlight?'on':'')+'">'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>'}
const header=['Motion','Jerk rad/s³','Pose change °','Root mm','Overlap','240 Hz','Near / moving'];
function load(i,k,f){
 c=i;j=k;const g=group(),a=rec();slider.max=g.frames-1;v.pause();v.ontimeupdate=null;
 v.onloadedmetadata=()=>{seek(f);v.ontimeupdate=()=>draw(Math.floor(30*v.currentTime))};
 v.src='../'+a.media+'/refined.mp4';v.load();draw(f);
 $('clips').replaceChildren(...study.rows.map((z,i)=>button((i+1)+' · '+(['Table','Floor','Crate'][Math.floor(i/2)]),()=>load(i,j<2?j:z.chosen,0),i===c)));
 const main=[0,1,g.chosen], sel=document.createElement('select');
 sel.innerHTML='<option value="">Earlier trials</option>'+g.variants.map((r,k)=>main.includes(k)?'':'<option value="'+k+'">'+r.label+'</option>').join('');
 if(!main.includes(k))sel.value=k;sel.onchange=()=>{if(sel.value)load(c,+sel.value,t)};
 $('methods').replaceChildren(...main.map(k=>button(g.variants[k].label,()=>load(c,k,t),j===k)),sel);
 $('title').textContent=g.name+' · '+a.label;
 $('bad').disabled=!a.hits;
 $('files').innerHTML=[['Video',a.media+'/refined.mp4'],['Motion',a.source+'/refined.npz'],['Object',a.source+'/object_world.npz'],['Clearance',a.media+'/report.json'],['Distances',a.source+'/distance.json'],['Motion audit',j<2?'window_ik_v8/grounded_parent/'+g.name+'/comparison.json':a.source+'/repair.json']].map(row=>'<a href="../'+row[1]+'">'+row[0]+'</a>').join(' ');
 $('stills').innerHTML=g.variants.map(r=>'<p>'+r.label+'</p><img loading="lazy" src="../'+r.media+'/refined.jpg" alt="'+r.label+'">').join('');
 $('local').innerHTML=table(header,g.variants.map(r=>[r.label,r.jerk.toFixed(1),r.drift.toFixed(2),r.shift.toFixed(1),r.hits,r.dense??'—',r.near+' / '+g.count]),j)
}
$('back').onclick=()=>seek(t-1);$('next').onclick=()=>seek(t+1);slider.oninput=()=>seek(+slider.value);
$('start').onclick=()=>seek(0);$('onset').onclick=()=>seek(group().onset);$('peak').onclick=()=>seek(rec().peak);$('bad').onclick=()=>seek(rec().worst);
$('far').onclick=()=>{for(let i=1;i<=group().frames;i++){let f=(t+i)%group().frames;let [d,l,r]=rec().series[f];if(group().moving[f]&&(r>10||(c>=4&&l>10))){seek(f);return}}};
const total=study.rows.reduce((s,g)=>s+g.count,0);
$('summary').innerHTML=table(header,study.summary.map((r,i)=>[['Grounded parent','Window IK','Selected locality trials'][i],r.jerk.toFixed(1),r.drift.toFixed(2),r.max_shift.toFixed(1),r.collisions,r.dense??'—',r.near+' / '+total]),2);
load(0,group().chosen,0);
if(v.requestVideoFrameCallback){function frame(now,info){if(!v.paused)draw(Math.round(info.mediaTime*30));v.requestVideoFrameCallback(frame)}v.requestVideoFrameCallback(frame)}
</script></html>"""

if __name__=="__main__":
    directory=Path(sys.argv[1])
    selection=list(map(int,sys.argv[2:]))
    assert len(selection)==6
    result=study(directory.parent,selection)
    directory.mkdir(exist_ok=True)
    payload=json.dumps(result,allow_nan=False)
    (directory/"index.html").write_text(PAGE.replace("PAYLOAD",payload),encoding="utf8")
    (directory/"measurements.json").write_text(payload,encoding="utf8")
    print(result["summary"])
