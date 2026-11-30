"""
Place a liquid box above a slab and merge them into one GROMACS system (Tutorial 1, 1.1):
  1. read both systems (one frame each);
  2. optionally replicate both periodically in x/y (REPLICATE);
  3. centre the liquid in x/y over the slab, put its bottom GAP nm above the slab top;
  4. new box z = liquid top + SPACE_ABOVE;
  5. merge_system (TYPE_SUFFIX appended to the liquid's atom types), write gro + top + itps.
Settings come from config.sh (exported by run.sh). Writes output/<NAME>.gro/.top/itps.
"""
import os
import sys

import md_pipeline as mdp


def cfg(name, default=None, cast=str):
    v = os.environ.get(name, '').strip()
    return cast(v) if v else default


def need(*paths):
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        sys.exit('missing input: ' + ', '.join(missing) + ' (run: bash get_test_data.sh, or edit config.sh)')


def read(gro, itps, top):
    obj = mdp.Analysis(gro, itps if len(itps) > 1 else itps[0], fftop=top)
    obj.read_file(gro)
    return obj


SLAB = cfg('SLAB_GRO'), cfg('SLAB_ITPS', '').split(), cfg('SLAB_TOP')
LIQ = cfg('LIQ_GRO'), cfg('LIQ_ITPS', '').split(), cfg('LIQ_TOP')
REP = tuple(int(x) for x in cfg('REPLICATE', '0 0 0').split())
GAP, SPACE = cfg('GAP', 0.7, float), cfg('SPACE_ABOVE', 1.0, float)
NAME = cfg('NAME', 'merged')
need(SLAB[0], LIQ[0], SLAB[2], LIQ[2], *SLAB[1], *LIQ[1])

slab, liq = read(*SLAB), read(*LIQ)
print(f'slab: {slab.natoms} atoms, box {slab.get_box(0)}; liquid: {liq.natoms} atoms, box {liq.get_box(0)}')
if any(REP):
    slab.multiply_periodic(REP)
    liq.multiply_periodic(REP)
    print(f'replicated {REP}: slab {slab.natoms} atoms, box {slab.get_box(0)}; '
          f'liquid {liq.natoms} atoms, box {liq.get_box(0)}')

box = slab.get_box(0).copy()
cs, cl = slab.get_coords(0).copy(), liq.get_coords(0).copy()
cl[:, 0:2] += box[0:2] / 2 - cl.mean(axis=0)[0:2]          # liquid centred over the slab in x/y
cl[:, 2] += cs[:, 2].max() - cl[:, 2].min() + GAP          # GAP nm above the slab top
box[2] = cl[:, 2].max() + SPACE
slab.timeframes[0]['boxsize'] = box
liq.timeframes[0]['coords'] = cl
if (liq.get_box(0)[0:2] > box[0:2] + 1e-6).any():
    print(f'WARNING: the liquid box {liq.get_box(0)[0:2]} is larger than the slab in x/y {box[0:2]}')

slab.merge_system(liq, add=cfg('TYPE_SUFFIX', ''))
print(f'merged: {slab.natoms} atoms, box {slab.get_box(0)}')
print(slab.inspect_system.groupby('mol_names').size().to_string())

mdp.ass.make_dir('output')
slab.write_gro_file(f'output/{NAME}.gro')
slab.write_topfile(f'output/{NAME}.top')
print(f'written output/{NAME}.gro, output/{NAME}.top and the itps')
