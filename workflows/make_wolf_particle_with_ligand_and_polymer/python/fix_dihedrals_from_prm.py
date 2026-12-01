"""
CHARMM-GUI writes into its GROMACS charmm36.itp every definition of a
dihedral found in all streams it read, e.g. both
toppar_all36_synthetic_polymer.str (penalty 113) and the ligand dea.prm
(penalty 0.9) for CG331 CG321 NG311 CG321. CHARMM itself keeps only the last
one read (ligandrm.out: "Repeated DIHE parameter ... is replaced"), which is
the ligand .prm, but GROMACS would sum all lines of a type 9 dihedral.

This replaces, in a GROMACS forcefield itp, every dihedraltype that the
ligand .prm defines by exactly the .prm terms (kcal/mol -> kJ/mol x 4.184).

Usage:
    python fix_dihedrals_from_prm.py forcefield.itp ligand.prm
"""
import sys

itp, prm = sys.argv[1:3]


def key(t):
    t = tuple(t)
    return min(t, t[::-1])


# dihedrals of the ligand .prm
terms, sec = {}, None
for line in open(prm):
    s = line.split('!')[0].strip()
    if s.upper() in ('BONDS', 'ANGLES', 'DIHEDRALS', 'IMPROPERS', 'END'):
        sec = s.upper()
        continue
    if sec == 'DIHEDRALS' and s:
        w = s.split()
        k, n, phi = float(w[4]), int(w[5]), float(w[6])
        terms.setdefault(key(w[:4]), []).append((tuple(w[:4]), phi, k*4.184, n))

out, sec, replaced, done = [], None, {}, set()
for line in open(itp):
    s = line.split(';')[0].strip()
    if s.startswith('['):
        sec = s.strip('[] ').lower()
        out.append(line)
        continue
    if sec == 'dihedraltypes' and s:
        w = s.split()
        k = key(w[:4])
        if k in terms:
            replaced[k] = replaced.get(k, 0) + 1
            if k not in done:   # write the .prm terms once, where the first old line was
                for t, phi, kj, n in terms[k]:
                    out.append(f'{t[0]:>8s}{t[1]:>8s}{t[2]:>8s}{t[3]:>8s}     9  {phi:.6e}  {kj:.6e}      {n}'
                               f'  ; from {prm}\n')
                done.add(k)
            continue
    out.append(line)

missing = set(terms) - done
if missing:
    raise ValueError(f'dihedrals of {prm} not found in {itp}: {missing}')
with open(itp, 'w') as f:
    f.writelines(out)
for k in sorted(replaced):
    print(f'{" ".join(k)}: {replaced[k]} old lines -> {len(terms[k])} from {prm}')
