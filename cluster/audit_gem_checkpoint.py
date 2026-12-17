"""Check that compatibility warnings are redundant aliases, not unloaded weights."""
import builtins
import json
import os
from pathlib import Path
import torch
import hydra
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from gem.utils.ckpt_compat import remap_legacy_state_dict

root = Path.home() / 'kevin'
src = root / 'motion_extractors/GEM'
os.chdir(src)
OmegaConf.register_new_resolver('eval', builtins.eval, replace=True)
with initialize_config_dir(config_dir=str(src / 'configs'), version_base='1.3'):
    cfg = compose(config_name='demo', overrides=['exp=gem_smpl','ckpt_path=null','video_name=demo'])
model = hydra.utils.instantiate(cfg.model, _recursive_=False)
checkpoint = torch.load(root / 'models/motion_gem/gem_smpl.ckpt', map_location='cpu', weights_only=False)
state, remap = remap_legacy_state_dict(checkpoint['state_dict'])
missing, unexpected = model.load_state_dict(state, strict=False)
missing = [k for k in missing if not any(k.startswith(p) for p in model.ignored_weights_prefix)]
assert not missing, missing
alias_prefix = 'pipeline.denoiser3d.denoiser.'
loaded = model.state_dict()
aliases = []
for key in unexpected:
    assert key.startswith(alias_prefix), key
    original = key[len(alias_prefix):]
    assert original in loaded, (key, original)
    assert torch.equal(state[key], loaded[original]), key
    aliases.append({'ignored_alias': key, 'loaded_original': original})
matched = 0
for name, param in model.named_parameters():
    if any(name.startswith(p) for p in model.ignored_weights_prefix): continue
    assert name in state, name
    assert torch.equal(param.detach(), state[name]), name
    matched += param.numel()
report = {'passed': True, 'missing_keys': missing, 'exactly_matched_parameter_values': matched,
          'redundant_aliases': aliases, 'official_remap': remap,
          'method_accuracy_evaluated': False}
(root / 'eval_videos/motion_extraction_20261217/gem_smoke/checkpoint_validation.json').write_text(json.dumps(report, indent=2))
print('GEM_CHECKPOINT_VALIDATED', matched, 'parameters;', len(aliases), 'redundant aliases')
