"""
Keep only the polymer chains adsorbed on the particle: a chain is adsorbed
when any of its atoms is closer than dcut to any particle atom (minimum image
atom-atom distance, md_pipeline). The particle is always kept.

The input gro must have residue number = molecule index (molnum_gro.py).

Usage:
    python select_adsorbed_chains.py in_molnum.gro out.gro dcut polymer.itp particle.itp
    (polymer itp first: md_pipeline builds its ff from the last itp, which must
     have no comments in [ atoms ])
"""
import sys
import numpy as np
import md_pipeline as mdp
from itp_tools import molecule_info

gro, out, dcut = sys.argv[1], sys.argv[2], float(sys.argv[3])
itps = sys.argv[4:6]
polymer, particle = molecule_info(itps[0])[0], molecule_info(itps[1])[0]

obj = mdp.Analysis(gro, itps)
obj.read_file(gro)
# copies: nothing below changes the system before filter_system
box = obj.get_box(0).copy()
coords = obj.get_coords(0).copy() % box
mol_ids = obj.mol_ids.copy()
mol_names = obj.mol_names.copy()

# distance of every polymer atom to the nearest particle atom (minimum image)
fp = mol_names == polymer
cp = coords[fp]
d = np.full(cp.shape[0], np.inf)
for cg in coords[mol_names == particle]:
    d = np.minimum(d, mdp.minimum_image_distance(cp, cg, box))

chain_ids = np.unique(mol_ids[fp])
adsorbed = np.unique(mol_ids[fp][d < dcut])
removed = chain_ids[~np.isin(chain_ids, adsorbed)]
obj.filter_system(~np.isin(mol_ids, removed), filter_topology=False)
obj.write_gro_file(out)
print(f'dcut = {dcut} nm: {adsorbed.size} of {chain_ids.size} {polymer} chains adsorbed and kept, '
      f'{removed.size} removed, {obj.natoms} atoms -> {out}')
