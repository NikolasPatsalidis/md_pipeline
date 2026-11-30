"""
Liquid droplet on a slab (Tutorial 1, sections 1.3 and 1.4.1):
  1. read slab and liquid, replicate both periodically (REPLICATE, e.g. 2x2 in xy);
  2. place the liquid above the slab (centred in x/y, GAP nm above, SPACE_ABOVE on top), merge,
     write output/<NAME>_replicated.*;
  3. carve a droplet: remove every liquid molecule that has any atom farther than RADIUS from
     the liquid centre (whole molecules are removed, the slab is kept), write
     output/<NAME>_droplet.*.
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


def read(gro, itps, top):
    obj = mdp.Analysis(gro, itps if len(itps) > 1 else itps[0], fftop=top)
    obj.read_file(gro)
    return obj


SLAB = cfg('SLAB_GRO'), cfg('SLAB_ITPS', '').split(), cfg('SLAB_TOP')
LIQ = cfg('LIQ_GRO'), cfg('LIQ_ITPS', '').split(), cfg('LIQ_TOP')
SLAB_MOL = cfg('SLAB_MOLECULE')
REP = tuple(int(x) for x in cfg('REPLICATE', '1 1 0').split())
GAP, SPACE, RADIUS = cfg('GAP', 0.7, float), cfg('SPACE_ABOVE', 1.0, float), cfg('RADIUS', 5.0, float)
NAME = cfg('NAME', 'system')
need(SLAB[0], LIQ[0], SLAB[2], LIQ[2], *SLAB[1], *LIQ[1])
mdp.ass.make_dir('output')

# 1.3 replicate and merge
slab, liq = read(*SLAB), read(*LIQ)
print(f'slab: {slab.natoms} atoms, liquid: {liq.natoms} atoms')
slab.multiply_periodic(REP)
liq.multiply_periodic(REP)
print(f'replicated {REP}: slab {slab.natoms} atoms, box {slab.get_box(0)}; liquid {liq.natoms} atoms')
box = slab.get_box(0).copy()
cs, cl = slab.get_coords(0).copy(), liq.get_coords(0).copy()
cl[:, 0:2] += box[0:2] / 2 - cl.mean(axis=0)[0:2]
cl[:, 2] += cs[:, 2].max() - cl[:, 2].min() + GAP
box[2] = cl[:, 2].max() + SPACE
slab.timeframes[0]['boxsize'] = box
liq.timeframes[0]['coords'] = cl
slab.merge_system(liq, add=cfg('TYPE_SUFFIX', ''))
print(f'merged: {slab.natoms} atoms, box {slab.get_box(0)}')
slab.write_gro_file(f'output/{NAME}_replicated.gro')
slab.write_topfile(f'output/{NAME}_replicated.top')

# 1.4.1 droplet: whole liquid molecules within RADIUS of the liquid centre
c = slab.get_coords(0)
liquid = slab.mol_names != SLAB_MOL
centre = c[liquid].mean(axis=0)
d = np.sqrt(np.sum((c - centre) ** 2, axis=1))
cut_molecules = slab.mol_ids[d > RADIUS]                   # molecules with an atom outside the sphere
keep = ~np.isin(slab.mol_ids, cut_molecules) | ~liquid     # the slab is always kept
slab.filter_system(keep)
print(f'droplet of radius {RADIUS} nm around {np.round(centre, 3)}: {slab.natoms} atoms kept')
print(slab.inspect_system.groupby('mol_names').size().to_string())
slab.write_gro_file(f'output/{NAME}_droplet.gro')
slab.write_topfile(f'output/{NAME}_droplet.top')
print(f'written output/{NAME}_replicated.gro/.top, output/{NAME}_droplet.gro/.top and the itps')
