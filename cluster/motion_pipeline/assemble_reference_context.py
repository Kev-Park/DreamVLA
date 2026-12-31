"""Fill missing scene references without altering a partial refinement.

Partial optimizers may contain one clip. The native reconstruction task needs
all six registered scene slots. Link unchanged context clips from an explicit
full bundle, verify their room/object identity, and retain every selected
candidate byte. This assembly never inherits pickup qualification.
"""
import argparse,copy,hashlib,json
from pathlib import Path


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_six_scene_references(bundle):
    expected=[f'clip{i:02}' for i in range(1,7)]
    manifest=json.loads((Path(bundle['reference_dir'])/'manifest.json').read_text())
    if [c['clip'] for c in bundle['clips']]!=expected or [c['clip'] for c in manifest['clips']]!=expected:
        raise ValueError('Native reconstruction requires six ordered asset/reference slots: clip01 through clip06. Assemble partial refinements before allocating a GPU.')
    for c in manifest['clips']:
        if digest(Path(bundle['reference_dir'])/c['reference'])!=c['reference_sha256']:
            raise ValueError('Changed reference '+c['clip'])
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','context','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();b=json.loads(a.candidate.read_text());context=json.loads(a.context.read_text())
    full=validate_six_scene_references(context);refs=Path(b['reference_dir'])
    partial=json.loads((refs/'manifest.json').read_text());selected={c['clip']:c for c in partial['clips']}
    assert len(selected)==len(partial['clips']) and set(selected)<=set(c['clip'] for c in full['clips'])
    assert len(b['clips'])==6
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir()
    new=copy.deepcopy(full);new['clips']=[];sources=[]
    for original in full['clips']:
        name=original['clip'];own=name in selected
        c=copy.deepcopy(selected[name] if own else original)
        root=refs if own else Path(context['reference_dir']);source=root/c['reference']
        assert digest(source)==c['reference_sha256']
        if not own:
            asset=next(v for v in b['clips'] if v['clip']==name);old=next(v for v in context['clips'] if v['clip']==name)
            for k in ['room','object']:assert digest(asset[k])==digest(old[k]),(name,k,'Context asset differs')
        target=outrefs/(name+'.npz');target.symlink_to(source.resolve());c['reference']=target.name
        new['clips'].append(c);sources.append(dict(clip=name,selected_refinement=own,source=str(source.resolve()),sha256=c['reference_sha256']))
    calibration=new['clips'][0].get('kinematic_calibration')
    assert all(c.get('kinematic_calibration')==calibration for c in new['clips'])
    new.update(status='Unqualified linked six-scene context assembly',training_started=False)
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve())
    b.pop('full_pickup_validation',None);b['source_manifest_sha256']=digest(outrefs/'manifest.json')
    validate_six_scene_references(b)
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,
        method=__doc__,candidate_bundle_sha256=digest(a.candidate),context_bundle_sha256=digest(a.context),sources=sources,selected_reference_bytes_unchanged=True),indent=2))
    print('REFERENCE_CONTEXT_ASSEMBLED',[v['clip'] for v in sources if v['selected_refinement']],flush=True)


if __name__=='__main__':main()
