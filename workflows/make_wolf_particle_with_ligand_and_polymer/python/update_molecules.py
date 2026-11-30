"""
Count the molecules of a gro (atoms per molecule from the itps) and write them
into the [ molecules ] section of a topology, in gro order. Prints the
composition and mass fractions.

Usage:
    python update_molecules.py conf.gro topol.top itp [itp ...]
"""
import os
import sys
from itp_tools import molecules_from_itps, read_gro, gro_molecules

gro, top, itps = sys.argv[1], sys.argv[2], sys.argv[3:]
info = molecules_from_itps(itps)
_, atoms, _ = read_gro(gro)
mols = gro_molecules(atoms, info)

out, section = [], ''
for line in open(top):
    s = line.strip()
    if s.startswith('['):
        section = s.strip('[] ').lower()
        out.append(line)
        if section == 'molecules':
            out.append('; Compound \t#mols\n')
            out.extend(f'{name} \t{n}\n' for name, n in mols)
        continue
    if section == 'molecules':
        continue
    out.append(line)
with open(top, 'w') as f:
    f.writelines(out)

mass = {name: n*info[name][1] for name, n in mols}
total = sum(mass.values())
print(f'{gro}: {len(atoms)} atoms; ' + ', '.join(f'{name} {n}' for name, n in mols))
print('mass fractions: ' + ', '.join(f'{k} {100*v/total:.1f}%' for k, v in mass.items()))
lig, sol = os.environ.get('LIGAND'), os.environ.get('SOLVENT')     # set by steps/common.sh
if lig in mass and sol in mass:
    print(f'{lig} in {lig}+{sol}: {100*mass[lig]/(mass[lig] + mass[sol]):.1f} wt%')
print(f'[ molecules ] of {top} updated')
