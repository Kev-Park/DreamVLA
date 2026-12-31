import hashlib,json
import pytest
from cluster.motion_pipeline.assemble_reference_context import validate_six_scene_references


def test_partial_or_reordered_reference_slots_fail_before_gpu_allocation(tmp_path):
    clips=[]
    for i in range(1,7):
        path=tmp_path/f'clip{i:02}.npz';path.write_bytes(bytes([i]))
        clips.append(dict(clip=path.stem,reference=path.name,reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    bundle=dict(reference_dir=str(tmp_path),clips=[dict(clip=c['clip']) for c in clips])
    (tmp_path/'manifest.json').write_text(json.dumps(dict(clips=clips)))
    assert len(validate_six_scene_references(bundle)['clips'])==6
    (tmp_path/'manifest.json').write_text(json.dumps(dict(clips=clips[4:5])))
    with pytest.raises(ValueError,match='six ordered'):validate_six_scene_references(bundle)
    (tmp_path/'manifest.json').write_text(json.dumps(dict(clips=clips[::-1])))
    with pytest.raises(ValueError,match='six ordered'):validate_six_scene_references(bundle)
