"""Optional candidate surface; keeps SMPL-X's original cached skeleton."""
from pathlib import Path
import numpy as np
import torch

def load_surface(model,folder):
    path=Path(folder)/'human_surface_model.npz'
    if not path.exists():return model
    data=np.load(path)
    for name in ['v_template','shapedirs','posedirs','lbs_weights']:
        value=data[name]
        if not np.isfinite(value).all():raise ValueError(f'Nonfinite surface field {name}')
        setattr(model,name,torch.as_tensor(value,dtype=model.v_template.dtype,device=model.v_template.device))
    model.faces=data['faces']
    if not torch.allclose(model.lbs_weights.sum(1),torch.ones(len(model.v_template),device=model.v_template.device),atol=1e-5):
        raise ValueError('Invalid transferred skinning weights')
    return model
