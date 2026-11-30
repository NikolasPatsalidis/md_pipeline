"""
Wulff-shaped fcc metal nanoparticle (ASE wulff_construction) with its GROMACS
gro and itp (non-bonded model: one residue, atom type = element, charge 0).
Adapted from the colleague's wulff_au.py / wulff_ag.py and make_gold_itp-new.py.

Size by diameter (2 x largest distance from the centroid, as in wulff_au.py):
the atom counts around the fcc-density estimate are scanned and the particle
with the closest diameter is kept. --natoms skips the scan.

Usage:
    python build_particle.py --element Au --diameter 5.2 --name AUNP --out-dir inputs
    python build_particle.py --element Au --natoms 3101 --name AUNP --out-dir inputs
"""
import argparse
import os
import numpy as np
from ase.cluster.wulff import wulff_construction
from scipy.spatial import ConvexHull

# lattice constant (A), facets and relative surface energies (wulff_au.py / wulff_ag.py), mass (amu)
ELEMENTS = {
    'Au': dict(a=4.078, surfaces=[(1, 1, 1), (1, 0, 0), (1, 1, 0), (2, 1, 0)],
               energies=[1.00, 1.23, 1.29, 1.33], mass=196.966569),
    'Ag': dict(a=4.060, surfaces=[(1, 1, 1), (1, 0, 0), (1, 1, 0)],
               energies=[1.16, 1.18, 1.33], mass=107.8682),
}


def make_np(element, natoms):
    e = ELEMENTS[element]
    return wulff_construction(symbol=element, surfaces=e['surfaces'], energies=e['energies'],
                              size=natoms, structure='fcc', latticeconstant=e['a'])


def diameter_nm(atoms):
    p = atoms.get_positions()
    return 2*np.linalg.norm(p - p.mean(axis=0), axis=1).max()/10.0


def search_diameter(element, target_nm):
    """Atom count whose Wulff particle diameter is closest to target_nm."""
    a = ELEMENTS[element]['a']
    n0 = int(4/a**3*np.pi/6*(10*target_nm)**3)      # fcc: 4 atoms per a^3
    tried = {}

    def d_of(n):
        if n not in tried:
            atoms = make_np(element, n)
            tried[n] = (len(atoms), diameter_nm(atoms))
        return tried[n][1]

    grid = np.unique(np.linspace(0.6*n0, 1.6*n0, 21).astype(int))
    best = min(grid, key=lambda n: abs(d_of(n) - target_nm))
    step = max(int(grid[1] - grid[0]), 1)
    while step > 1:
        step //= 4
        step = max(step, 1)
        local = range(max(best - 4*step, 10), best + 4*step + 1, step)
        best = min(local, key=lambda n: abs(d_of(n) - target_nm))
        if step == 1:
            break
    return best, tried


def write_files(atoms, element, name, out_dir, margin=1.0):
    os.makedirs(out_dir, exist_ok=True)
    pos = atoms.get_positions()/10.0                   # nm
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    box = hi - lo + 2*margin
    pos = pos - (lo + hi)/2 + box/2                    # centred in the box
    gro, itp = os.path.join(out_dir, f'{name}.gro'), os.path.join(out_dir, f'{name}.itp')
    with open(gro, 'w') as f:
        f.write(f'{element} Wulff nanoparticle\n{len(pos):5d}\n')
        for i, (x, y, z) in enumerate(pos, start=1):
            f.write(f'{1:5d}{name:<5s}{element:>5s}{i % 100000:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n')
        f.write(f'{box[0]:10.5f}{box[1]:10.5f}{box[2]:10.5f}\n')
    mass = ELEMENTS[element]['mass']
    with open(itp, 'w') as f:
        f.write(f'; ITP for a {element} nanoparticle (nonbonded model), build_particle.py\n\n')
        f.write('[ moleculetype ]\n; name   nrexcl\n')
        f.write(f'{name}   1\n\n')
        f.write('[ atoms ]\n; nr   type  resnr  residue  atom   cgnr    charge      mass\n')
        for i in range(1, len(pos) + 1):
            f.write(f'{i:5d} {element:<5s} {1:5d} {name:<6s} {element:<6s} {i:5d} {0.0:9.5f} {mass:10.6f}\n')
        f.write('\n; No bonds for the nonbonded NP model\n')
    return gro, itp


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--element', default='Au', choices=sorted(ELEMENTS))
    ap.add_argument('--diameter', type=float, help='target diameter (nm)')
    ap.add_argument('--natoms', type=int, help='atom count passed to wulff_construction (overrides --diameter)')
    ap.add_argument('--name', default='AUNP', help='moleculetype and residue name')
    ap.add_argument('--out-dir', default='.')
    args = ap.parse_args()

    if args.natoms:
        n = args.natoms
    elif args.diameter:
        n, tried = search_diameter(args.element, args.diameter)
        print(f'diameter scan (requested atoms -> atoms, diameter nm) around the target {args.diameter} nm:')
        for k in sorted(tried, key=lambda k: abs(tried[k][1] - args.diameter))[:5]:
            print(f'  {k:6d} -> {tried[k][0]:6d}  {tried[k][1]:.3f}')
    else:
        ap.error('give --diameter or --natoms')

    atoms = make_np(args.element, n)
    d = diameter_nm(atoms)
    hull = ConvexHull(atoms.get_positions())
    dens = len(atoms)*ELEMENTS[args.element]['mass']/hull.volume*1.66054
    gro, itp = write_files(atoms, args.element, args.name, args.out_dir)
    print(f'{args.element} Wulff particle: {len(atoms)} atoms (requested {n}), diameter {d:.3f} nm, '
          f'convex hull {hull.volume/1000:.2f} nm3, density {dens:.2f} g/cm3')
    print(f'written {gro}, {itp}')
