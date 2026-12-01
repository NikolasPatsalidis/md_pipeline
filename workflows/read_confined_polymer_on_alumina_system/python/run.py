"""
Read a confined system (polymer on a particle or surface) with md_pipeline.Analysis_Confined
and show the extra attributes it has over Analysis: polymer_filt and particle_filt
(Tutorial 0, section 0.4). Without a .top, the force-field dictionaries stay empty, which is
fine for analysis.
Settings come from config.sh (exported by run.sh).
Writes output/inspect_system.csv, output/polymer_coords_frame0.csv,
output/particle_coords_frame0.csv.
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


GRO, TRR, ITPS = cfg('GRO'), cfg('TRR'), cfg('ITPS', '').split()
CONFTYPE, PARTICLE, POLYMER = cfg('CONFTYPE', 'zdir'), cfg('PARTICLE'), cfg('POLYMER')
MAX_FRAMES, N = cfg('MAX_FRAMES', int(1e16), int), cfg('NPRINT', 10, int)
need(GRO, TRR, *ITPS)
os.makedirs('output', exist_ok=True)

obj = mdp.Analysis_Confined(GRO, ITPS if len(ITPS) > 1 else ITPS[0],
                            conftype=CONFTYPE, particle=PARTICLE, polymer=POLYMER)
obj.read_file(TRR, num_end=MAX_FRAMES)
print(f'{TRR}: {obj.nframes} frames')
print(f'natoms = {obj.natoms}, nbonds = {obj.nbonds}, nangles = {obj.nangles}, ndihedrals = {obj.ndihedrals}')
print(f'at_types: shape {obj.at_types.shape}; types {sorted(set(obj.at_types))[:3 * N]}')

# polymer and particle filters: boolean arrays over all atoms
pf, af = obj.polymer_filt, obj.particle_filt
print(f'\npolymer_filt:  {pf.sum()} atoms of molecule {POLYMER} (first index {np.argmax(pf)})')
print(f'particle_filt: {af.sum()} atoms of molecule {PARTICLE} (first index {np.argmax(af)})')
print(f'every atom is polymer or particle: {np.all(pf | af)}; overlap: {np.any(pf & af)}')

c0 = obj.get_coords(0)
polymer_coords, particle_coords = c0[pf], c0[af]
print(f'\nframe 0: polymer z range {polymer_coords[:, 2].min():.2f}-{polymer_coords[:, 2].max():.2f} nm, '
      f'particle z range {particle_coords[:, 2].min():.2f}-{particle_coords[:, 2].max():.2f} nm')
np.savetxt('output/polymer_coords_frame0.csv', polymer_coords, delimiter=',', header='x,y,z', comments='')
np.savetxt('output/particle_coords_frame0.csv', particle_coords, delimiter=',', header='x,y,z', comments='')

df = obj.inspect_system
print('\nobj.inspect_system:')
print(df.head(N))
df.to_csv('output/inspect_system.csv', index=False)

print('\nforce-field dictionaries (empty without a .top):',
      {k: len(getattr(obj.ff, k)) for k in ('atomtypes', 'nonbond_params', 'bondtypes', 'angletypes', 'dihedraltypes')})
print('\nwritten output/inspect_system.csv, output/polymer_coords_frame0.csv, output/particle_coords_frame0.csv')
