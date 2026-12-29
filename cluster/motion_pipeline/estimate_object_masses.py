"""Version the user-authorized visual mass estimates; preserve geometry and data."""
import argparse,copy,json,subprocess
from pathlib import Path
from pxr import Usd,UsdPhysics,Gf
from .reference_diagnostics import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['assets','references','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';refs.mkdir()
    manifest=json.loads((a.references/'manifest.json').read_text());old=json.loads(a.assets.read_text());bundle=copy.deepcopy(old)
    provenance=dict(user_instruction='Estimate them',date='2026-12-29',method='Appearance/dimension-informed prop estimates, not measured masses. Matching props share mass across clips.',
        bottle=dict(nominal_kg=.7,range_kg=[.35,1.1],assumption='Approximately 0.35 kg bottle plus 0.35 L water; fill is not observable.'),
        loaded_crate=dict(nominal_kg=2.,range_kg=[1.,3.5],assumption='Approximately 1.2 kg crate plus 0.8 kg miscellaneous contents; contents mass is uncertain.'),
        sources=[dict(url='https://www.myspottle.com/en-us/products/insulated-stainless-steel-water-bottle-750ml-24oz',evidence='750 ml insulated bottle, approximately 320 g empty.'),dict(url='https://www.stanley1913.com/products/the-vitalize-tempo-bottle-24-oz',evidence='24 oz insulated bottle, 0.95 lb empty.'),dict(url='https://dacocorp.com/product/16-quart-plastic-milk-crate/',evidence='13 x 13 x 11 inch crate, 3.2 lb tare.')],
        original_assets_sha256=digest(a.assets),original_reference_manifest_sha256=digest(a.references/'manifest.json'),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),changes=[])
    for clip in bundle['clips']:
        name=clip['clip'];mass=.7 if int(name[-2:])<=4 else 2.;folder=a.output/name;folder.mkdir()
        source=Path(clip['object']);target=folder/'object.usda';target.write_bytes(source.read_bytes());stage=Usd.Stage.Open(str(target));root=stage.GetDefaultPrim();api=UsdPhysics.MassAPI(root)
        previous=float(api.GetMassAttr().Get());inertia=api.GetDiagonalInertiaAttr().Get();ratio=mass/previous
        api.GetMassAttr().Set(mass);api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*[float(x)*ratio for x in inertia]));stage.GetRootLayer().Save()
        clip.update(object=str(target),mass_kg=mass,mass_estimate='User-authorized visual estimate; see mass_estimates.json')
        c=next(c for c in manifest['clips'] if c['clip']==name);c['previous_mass_kg']=c['mass_kg'];c['mass_kg']=mass;c['mass_estimate_provenance']='mass_estimates.json';(refs/c['reference']).symlink_to((a.references/c['reference']).resolve())
        provenance['changes'].append(dict(clip=name,old_mass_kg=previous,new_mass_kg=mass,inertia_scale=ratio,center_of_mass_unchanged=True,source_object_sha256=digest(source),new_object_sha256=digest(target)))
    manifest.update(physics_mass_revision='visual_estimates_20261229',training_started=False)
    (refs/'manifest.json').write_text(json.dumps(manifest,indent=2));bundle.update(reference_dir=str(refs),source_manifest_sha256=digest(refs/'manifest.json'),physics_mass_revision='visual_estimates_20261229',mass_estimates=str(a.output/'mass_estimates.json'))
    (a.output/'mass_estimates.json').write_text(json.dumps(provenance,indent=2));(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));print('ESTIMATED_MASSES',[(c['clip'],c['new_mass_kg']) for c in provenance['changes']])


if __name__=='__main__':main()
