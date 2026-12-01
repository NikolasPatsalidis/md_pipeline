"""
Cylindrical pore in a bulk crystal (Tutorial 1, section 1.4.2):
  1. read the bulk crystal, replicate it periodically (REPLICATE, applied in order);
  2. remove every atom closer than RADIUS to the z axis through the x/y centre of the atoms;
  3. write gro + top + itp.
Atoms are removed one by one, so the result is generally not stoichiometric; for a
charge-neutral pore with the right stoichiometry use make_nanoshapes_with_nanoshape_tool.
Settings come from config.sh (exported by run.sh).
"""
import os
import sys

import numpy as np
import md_pipeline as mdp


def cfg(name, default=None, cast=str):
    v = os.environ.get(name, '').strip()
    return cast(v) if v else default


def need(*paths):
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        sys.exit('missing input: ' + ', '.join(missing) + ' (run: bash get_test_data.sh, or edit config.sh)')


GRO, TOP, ITPS = cfg('GRO'), cfg('TOP'), cfg('ITPS', '').split()
REPS = [tuple(int(x) for x in r.split()) for r in cfg('REPLICATE', '').split(',') if r.strip()]
RADIUS, NAME = cfg('RADIUS', 5.0, float), cfg('NAME', 'pore')
need(GRO, TOP, *ITPS)
mdp.ass.make_dir('output')

obj = mdp.Analysis(GRO, ITPS if len(ITPS) > 1 else ITPS[0], fftop=TOP)
obj.read_file(GRO)
print(f'bulk: {obj.natoms} atoms, box {obj.get_box(0)}')
for rep in REPS:
    obj.multiply_periodic(rep)
    print(f'replicated {rep}: {obj.natoms} atoms, box {obj.get_box(0)}')

c = obj.get_coords(0)
r = c[:, 0:2] - c[:, 0:2].mean(axis=0)
keep = np.sqrt(np.sum(r * r, axis=1)) > RADIUS
obj.filter_system(keep)
print(f'pore of radius {RADIUS} nm along z: {keep.size - keep.sum()} atoms removed, {obj.natoms} kept')
print(f'net charge {obj.atom_charge.sum():+.4f} e; atoms per type: '
      + ', '.join(f'{t} {n}' for t, n in zip(*np.unique(obj.at_types, return_counts=True))))

obj.write_gro_file(f'output/{NAME}.gro')
obj.write_topfile(f'output/{NAME}.top')
print(f'written output/{NAME}.gro, output/{NAME}.top and the itp')
