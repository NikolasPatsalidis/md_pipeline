"""
Put a particle + polymer system in a cubic box of edge L (bigger, smaller or
the same), with every molecule whole and next to the particle and the particle
centre of mass in the box middle (a translation of all coordinates).

1. Particle whole: PBC-aware centre of mass, re-anchored on the particle atom
   nearest to it until converged (exact while the particle radius < L_old/2),
   then every particle atom at its minimum image from that centre.
2. Polymer chains whole: start from the chain atom closest to the particle,
   placed at its minimum image from the particle centre, then walk the bonds
   (md_pipeline neibs) with minimum image steps.
3. Translate the particle centre to the middle of the new box.
Checks without PBC: longest bond, every chain within dcheck of the particle,
all atoms inside the new box.

The input gro must have residue number = molecule index (molnum_gro.py).

Usage:
    python center_whole_box.py in_molnum.gro out.gro L polymer.itp particle.itp [dcheck]
"""
import sys
from collections import deque
import numpy as np
import md_pipeline as mdp
from itp_tools import molecule_info

gro, out, L_new = sys.argv[1], sys.argv[2], float(sys.argv[3])
itps = sys.argv[4:6]
dcheck = float(sys.argv[6]) if len(sys.argv) > 6 else None
polymer, particle = molecule_info(itps[0])[0], molecule_info(itps[1])[0]


def mic(r, box):
    return r - box*np.round(r/box)


def particle_com(c, m, box, niter=10):
    """PBC-aware COM, re-anchored on the atom nearest to the estimate."""
    anchor = c[0]
    for _ in range(niter):
        com = anchor + np.sum(m[:, None]*mic(c - anchor, box), axis=0)/m.sum()
        new = c[np.argmin(np.sum(mic(c - com, box)**2, axis=1))]
        if np.allclose(new, anchor):
            break
        anchor = new
    return com


obj = mdp.Analysis(gro, itps)
obj.read_file(gro)
# copies: the system is changed only when the new coords and box are set
box = obj.get_box(0).copy()
c = obj.get_coords(0).copy() % box
mol_ids = obj.mol_ids.copy()
mol_names = obj.mol_names.copy()
mass = obj.atom_mass.copy()
neibs = obj.neibs
new = c.copy()

# 1. particle whole around its centre of mass
fpa = mol_names == particle
com = particle_com(c[fpa], mass[fpa], box)
new[fpa] = com + mic(c[fpa] - com, box)
gold = new[fpa]

# 2. every chain whole, starting from its atom closest to the particle
fpo = mol_names == polymer
for m in np.unique(mol_ids[fpo]):
    ids = np.where(mol_ids == m)[0]
    dmin = np.full(ids.size, np.inf)
    for g in gold:
        dmin = np.minimum(dmin, np.sum(mic(c[ids] - g, box)**2, axis=1))
    start = ids[np.argmin(dmin)]
    new[start] = com + mic(c[start] - com, box)
    done = {start}
    queue = deque([start])
    while queue:
        i = queue.popleft()
        for j in neibs[i]:
            if j not in done:
                new[j] = new[i] + mic(c[j] - c[i], box)
                done.add(j)
                queue.append(j)
    if len(done) != ids.size:
        raise ValueError(f'chain {m}: {len(done)} of {ids.size} atoms reached through bonds')

# 3. particle centre to the middle of the new box
new += L_new/2 - com

# checks without PBC
bonds = np.array(list(obj.connectivity.keys()))
longest = np.sqrt(np.sum((new[bonds[:, 0]] - new[bonds[:, 1]])**2, axis=1)).max()
d = np.full(fpo.sum(), np.inf)
for g in new[fpa]:
    d = np.minimum(d, np.sqrt(np.sum((new[fpo] - g)**2, axis=1)))
chain_min = np.array([d[mol_ids[fpo] == m].min() for m in np.unique(mol_ids[fpo])])
lo, hi = new.min(axis=0), new.max(axis=0)
print(f'{gro}: {chain_min.size} chains, longest bond {longest:.3f} nm, '
      f'farthest chain from {particle} {chain_min.max():.2f} nm, '
      f'atoms span {np.round(lo, 2)} to {np.round(hi, 2)} in a {L_new} nm box')
if longest > 0.2:
    raise ValueError('a bond is longer than 0.2 nm: a molecule was not made whole')
if dcheck is not None and chain_min.max() >= dcheck:
    raise ValueError(f'a chain is {chain_min.max():.2f} nm from the particle (dcheck {dcheck})')
if (lo < 0).any() or (hi > L_new).any():
    print('WARNING: some atoms are outside the new box (they are wrapped by GROMACS)')

obj.timeframes[0]['coords'] = new
obj.timeframes[0]['boxsize'] = np.array([L_new]*3)
obj.write_gro_file(out)
print(f'written {out}')
