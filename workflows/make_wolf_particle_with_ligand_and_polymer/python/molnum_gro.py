"""
Renumber a gro so the residue number is the molecule index, which md_pipeline
uses as molecule id (GROMACS writes residue numbers per residue, and they
restart in every PVP chain). Atoms per molecule come from the itps; the gro
residue names must be the moleculetype names.

Usage:
    python molnum_gro.py in.gro out.gro itp [itp ...]
"""
import sys
from itp_tools import molecules_from_itps, read_gro

gro_in, gro_out, itps = sys.argv[1], sys.argv[2], sys.argv[3:]
info = molecules_from_itps(itps)
title, atoms, box = read_gro(gro_in)

out, mol, cnt, prev = [], 0, 0, None
for line in atoms:
    name = line[5:10].strip()
    if name not in info:
        raise KeyError(f'residue name {name} has no itp (molecule types: {list(info)})')
    if cnt == 0 or cnt == info[name][0] or name != prev:
        mol += 1
        cnt = 0
    cnt += 1
    prev = name
    out.append(f'{mol % 100000:5d}' + line[5:])

with open(gro_out, 'w') as f:
    f.write('\n'.join([title, f'{len(out):5d}'] + out + [box]) + '\n')
print(f'{gro_out}: {mol} molecules')
