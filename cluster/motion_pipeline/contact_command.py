"""Place smooth arm-only feed-forward corrections before the G1 encoder at evaluation.

The actor, physical reward targets, episode clock, initial pose, decoder and
finger commands remain unchanged. A control row traverses the original encoder.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command_encoder(env, bank, groups, refs, report):
    path = Path(bank["path"])
    assert sha(path)==bank["sha256"]
    doc = json.loads(path.read_text())
    assert doc["manifest_sha256"]==sha(refs/"manifest.json")
    assert env.pt_mode and env.encoder_mode=="g1" and env._future_offsets.numel()==10
    source = env.unwrapped
    lib = source.motion_lib
    n = source.num_envs
    count = len(groups[0])
    rows = np.zeros((n,int(lib._motion_num_frames.max().item()),29),np.float32)
    labels = ["control"]*n
    covered = set()
    for spec in doc["clips"]:
        mid, = [i for i,c in enumerate(lib.manifest["clips"]) if c["clip"]==spec["clip"]]
        assert mid not in covered
        covered.add(mid)
        p = path.parent/spec["file"]
        assert sha(p)==spec["sha256"]
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["names"],lib.joint_names)
            delta=z["delta"]
            length=int(lib._motion_num_frames[mid].item())
            assert delta.shape==(count,length,29)
            assert np.isfinite(delta).all() and np.abs(delta).max()<=.4
            keep=[i for i,name in enumerate(lib.joint_names) if not any(t in name for t in ("shoulder","elbow","wrist"))]
            assert not delta[:,:,keep].any() and not delta[:,:31].any()
            assert len(spec["variants"])==count and "control" in spec["variants"]
            for k,idx in enumerate(groups[mid]):
                labels[idx]=spec["variants"][k]
                if labels[idx]=="control":
                    assert not delta[k].any()
                rows[idx,:length]=delta[k]
                rows[idx,length:]=delta[k,-1]
    report["command_bank_sha256"]=bank["sha256"]
    report["command_scope"]="Arm commands only. Frozen encoder and decoder, unchanged physical reference and observations apart from the re-encoded base token."
    delta = torch.tensor(rows,device=source.device)
    irow = torch.arange(n,device=source.device)[:,None]
    active = (delta.abs().amax(dim=(1,2))>0).view(n,1)
    perm = env._ref_to_sonic_perm
    original = env.encoder

    def encode(buf):
        assert buf.shape==(n,640)
        now=source.episode_length_buf*source.step_dt+source.start_motion_times
        f=((now[:,None]+env._future_offsets.reshape(1,10))*30).clamp(0,delta.shape[1]-1)
        lo=f.long()
        dif=torch.lerp(delta[irow,lo],delta[irow,(lo+1).clamp_max(delta.shape[1]-1)],(f-lo).unsqueeze(2))
        window=buf.view(n,10,64)
        original_cmd=window[:,:,:58].reshape(n,580)
        pos=original_cmd[:,:290].reshape(n,10,29).clone()
        pos[...,perm]+=dif
        vel=torch.empty_like(pos)
        vel[:,1:-1]=(pos[:,2:]-pos[:,:-2])/.2
        vel[:,0]=(pos[:,1]-pos[:,0])/.1
        vel[:,-1]=(pos[:,-1]-pos[:,-2])/.1
        cmd=torch.cat([pos.reshape(n,-1),vel.reshape(n,-1)],dim=1)
        packed=torch.cat([cmd.view(n,10,58),window[:,:,58:]],dim=2).reshape(n,640)
        return original(torch.where(active,packed,buf))
    env.encoder=encode
    return labels
