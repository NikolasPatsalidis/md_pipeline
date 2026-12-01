"""
Read a GROMACS system with md_pipeline and print what the Analysis object holds
(Tutorial 0, sections 0.1-0.3):
  topology  natoms/nbonds/..., bonds/angles/dihedrals dicts, *_per_type arrays,
            per-atom arrays (at_types, mol_ids, mol_names, atom_mass, atom_charge)
  ff        atomtypes, bondtypes, angletypes, dihedraltypes (from the .top)
  frames    timeframes[i]['time'/'boxsize'/'coords'], get_box, get_coords;
            a gro file gives a single frame
Settings come from config.sh (exported by run.sh).
Writes output/inspect_system.csv (one row per atom) and output/frames.csv.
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


def head(title, d, n):
    """print the first n items of a dict or array"""
    print(f'\n{title}  ({len(d)} entries), first {n}:')
    items = list(d.items())[:n] if isinstance(d, dict) else d[:n]
    for it in items:
        print('   ', it)


GRO, TOP, TRR = cfg('GRO'), cfg('TOP'), cfg('TRR')
ITPS = cfg('ITPS', '').split()
MAX_FRAMES, N = cfg('MAX_FRAMES', int(1e16), int), cfg('NPRINT', 10, int)
need(GRO, TRR, *ITPS, *([TOP] if TOP else []))
os.makedirs('output', exist_ok=True)

# 0.2 the Analysis object: topology from gro + itp(s), force field from the top
itps = ITPS if len(ITPS) > 1 else ITPS[0]
obj = mdp.Analysis(GRO, itps, fftop=TOP) if TOP else mdp.Analysis(GRO, itps)

# 0.3.1 topology attributes
print('== topology')
print(f'natoms = {obj.natoms}, nbonds = {obj.nbonds}, nangles = {obj.nangles}, ndihedrals = {obj.ndihedrals}')
head('bonds: obj.connectivity {(id1, id2): (type1, type2)}', obj.connectivity, N)
head('angles: obj.angles {(id1, id2, id3): types}', obj.angles, N)
head('dihedrals: obj.dihedrals {(id1, .., id4): types}', obj.dihedrals, N)
for name in ('connectivity_per_type', 'angles_per_type', 'dihedrals_per_type'):
    d = getattr(obj, name)
    print(f'\nobj.{name}: type -> array of atom ids, {len(d)} types: '
          + ', '.join(f'{k} {v.shape}' for k, v in list(d.items())[:N]))
for name in ('at_types', 'mol_ids', 'mol_names', 'atom_mass', 'atom_charge'):
    a = getattr(obj, name)
    print(f'\nobj.{name}: shape {a.shape}, dtype {a.dtype}; first {N}: {a[:N]}')
print(f'\nnet charge = {obj.atom_charge.sum():.4e}')
df = obj.inspect_system
print('\nobj.inspect_system (pandas DataFrame, one row per atom):')
print(df.head(N))
df.to_csv('output/inspect_system.csv', index=False)

# 0.3.2 force-field attributes (filled from the .top)
print('\n== force field')
for name in ('atomtypes', 'bondtypes', 'angletypes', 'dihedraltypes'):
    head(f'obj.ff.{name}', getattr(obj.ff, name), N)

# 0.3.3 frames
print('\n== frames')
print(f'frames before reading a trajectory: {obj.nframes}')
obj.read_file(TRR, num_end=MAX_FRAMES)
print(f'read {TRR}: {obj.nframes} frames')
t0, t1 = obj.timeframes[0]['time'], obj.timeframes[obj.nframes - 1]['time']
print(f"time of first/last frame: {t0} / {t1} ps; box of first frame {obj.timeframes[0]['boxsize']}")
box0, c0 = obj.get_box(0), obj.get_coords(0)
print(f'get_box(0) shape {box0.shape}, get_coords(0) shape {c0.shape} (natoms = {obj.natoms})')
frames = np.array([[k, f['time'], *f['boxsize']] for k, f in obj.timeframes.items()])
np.savetxt('output/frames.csv', frames, delimiter=',', header='frame,time_ps,box_x,box_y,box_z', comments='')

# a gro file holds a single frame
obj.timeframes = dict()
obj.read_file(GRO)
print(f'\nafter reading {GRO} into empty timeframes: {obj.nframes} frame(s)')
try:
    obj.get_coords(1)
except KeyError:
    print("get_coords(1) -> KeyError: frame 1 is not in obj.timeframes")

print('\nwritten output/inspect_system.csv, output/frames.csv')
