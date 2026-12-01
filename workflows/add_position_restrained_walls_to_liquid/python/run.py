"""
Liquid between two walls (Tutorial 1, section 1.6):
  1. read the liquid, set the box height to BOX_Z and centre the liquid in z;
  2. build wall atoms on periodic x/y grids at the heights WALL_Z (mdp.Topology), with their own
     atom type and LJ parameters, and position restraints (WALL_K) so they stay in place;
  3. merge and write gro + top + itps (WM.itp holds the walls and their restraints).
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


def wall_coordinates(box, spacing_target=0.4, zs=(0.0,)):
    """Periodic x/y grid of wall atoms at every z in zs; the spacing is adjusted to fit the box."""
    nx, ny = int(round(box[0] / spacing_target)), int(round(box[1] / spacing_target))
    xs = np.arange(0, box[0] - 1e-6, box[0] / nx)
    ys = np.arange(0, box[1] - 1e-6, box[1] / ny)
    return np.array([[x, y, z] for z in zs for x in xs for y in ys])


GRO, TOP, ITPS = cfg('GRO'), cfg('TOP'), cfg('ITPS', '').split()
BOX_Z, SPACING = cfg('BOX_Z', 20.0, float), cfg('SPACING', 0.4, float)
WALL_Z = [float(z) for z in cfg('WALL_Z', '1.0 18.0').split()]
WT, WM = cfg('WALL_TYPE', 'Wa'), cfg('WALL_MOLECULE', 'WM')
NAME = cfg('NAME', 'wall_system')
need(GRO, TOP, *ITPS)
mdp.ass.make_dir('output')

obj = mdp.Analysis(GRO, ITPS if len(ITPS) > 1 else ITPS[0], fftop=TOP)
obj.read_file(GRO)
box = obj.get_box(0)
print(f'liquid: {obj.natoms} atoms, box {box}')

# taller box, liquid centred in z
obj.timeframes[0]['boxsize'][2] = BOX_Z
obj.timeframes[0]['coords'][:, 2] -= obj.get_coords(0)[:, 2].mean() - BOX_Z / 2
z = obj.get_coords(0)[:, 2]
print(f'box z = {BOX_Z} nm, liquid from z = {z.min():.3f} to {z.max():.3f} nm')
if min(WALL_Z) > z.min() or max(WALL_Z) < z.max():
    print(f'WARNING: liquid atoms lie outside the walls at {WALL_Z}; change BOX_Z or WALL_Z')

# wall atoms: a Topology with one atom type, LJ parameters and position restraints
cw = wall_coordinates(box, SPACING, WALL_Z)
walls = mdp.Topology(cw.shape[0], at_types=WT, atom_code=WT, mol_names=WM)
walls.timeframes = {0: dict()}
walls.timeframes[0]['coords'] = cw
walls.ff.atomtypes = {WT: (WT, WT, cfg('WALL_MASS', '10.0'), '0.00000', 'A',
                           cfg('WALL_SIGMA', '0.4000'), cfg('WALL_EPSILON', '0.01000'))}
walls.ff.posres = [{'by': 'mol_names', 'val': WM, 'k': cfg('WALL_K', 10**6, float)}]
print(f'walls: {cw.shape[0]} atoms at z = {WALL_Z}')

obj.merge_system(walls)
print(f'merged: {obj.natoms} atoms, box {obj.get_box(0)}')
obj.write_gro_file(f'output/{NAME}.gro')
obj.write_topfile(f'output/{NAME}.top')
print(f'written output/{NAME}.gro, output/{NAME}.top and the itps ({WM}.itp: walls + position restraints)')
