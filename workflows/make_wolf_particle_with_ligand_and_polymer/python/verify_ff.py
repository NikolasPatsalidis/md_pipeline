"""
Checks of the metal-adapted (AL) force field written by
match_atom_types_for_surface_interactions.py, run in the folder where it ran
(new_type_map.py, the surface table, toppar/):
1. Every new atom type has its metal pair in [ nonbond_params ] with the value
   of the surface table (A, kcal/mol -> nm, kJ/mol), found through new_type_map.py.
2. The AL molecules keep atoms, charges, masses and all bonded terms of the
   original CHARMM itps; only type names change.
3. Every bond/angle/dihedral/pair of the AL molecules finds the same
   parameters in forcefield_AL.itp as the original did in forcefield.itp.
4. No dihedral type has a repeated multiplicity (would be summed by GROMACS).

Usage:
    python verify_ff.py <element> <surface_table.txt> <moleculetype> [...] [--alias water=TIP3 ...]
    (toppar/<moleculetype>.itp is the original, toppar/<moleculetype>_AL.itp the adapted one)
"""
import sys
import numpy as np
from itp_tools import itp_sections

KCAL = 4.1868
args = sys.argv[1:]
alias_args = args[args.index('--alias') + 1:] if '--alias' in args else []
args = args[:args.index('--alias')] if '--alias' in args else args
metal, table_file, mols = args[0], args[1], args[2:]
aliases = dict(a.split('=') for a in alias_args)          # table group name -> moleculetype
pairs_itp = [(f'{m}.itp', f'{m}_AL.itp') for m in mols]

ok = True


def check(cond, msg):
    global ok
    if not cond:
        ok = False
        print('FAIL:', msg)


def num(words):
    out = []
    for x in words:
        try:
            out.append(round(float(x), 6))
        except ValueError:
            out.append(x)
    return tuple(out)


ff_al = itp_sections('toppar/forcefield_AL.itp')
ff_orig = itp_sections('toppar/forcefield.itp')
nb = {tuple(sorted(w[:2])): (float(w[3]), float(w[4])) for w in ff_al.get('nonbond_params', [])}

# 1. metal-X ---------------------------------------------------------------
table = {}
for line in open(table_file):
    w = line.split()
    if w and not w[0].startswith('#'):
        mol = w[0].split('/', 1)[1]
        table[(aliases.get(mol, mol), w[1])] = (float(w[2])/10, float(w[3])*KCAL)
ns = {}
exec(open('new_type_map.py').read(), ns)
print(f'{metal}-X nonbond_params (nm, kJ/mol)')
for (curr, (mol, elem, bonds)), new in sorted(ns['new_type_map'].items(), key=lambda x: x[1]):
    key = (mol, f'{metal}-{elem}_{bonds}' if bonds else f'{metal}-{elem}')
    ref = table.get(key)
    got = nb.get(tuple(sorted((metal, new))))
    good = ref is not None and got is not None and np.allclose(got, ref, rtol=1e-7, atol=1e-9)
    check(good, f'{metal}-{new} ({curr}, {mol}): {got} vs table {key} {ref}')
    print(f'  {metal}-{new:8s} {mol:5s} {curr:8s} {key[1]:12s} {got}  {"ok" if good else "MISMATCH"}')

# 2./3. molecules ------------------------------------------------------------
atomtypes = {w[0] for w in ff_al['atomtypes']}
metal_paired = {k[0] if k[1] == metal else k[1] for k in nb}
term = {'bonds': ('bondtypes', 2), 'angles': ('angletypes', 3),
        'dihedrals': ('dihedraltypes', 4), 'pairs': ('pairtypes', 2)}


def typed_keys(ff, sec, n):
    keys = {}
    for w in ff.get(sec, []):
        t = tuple(w[:n])
        keys.setdefault(min(t, t[::-1]), []).append(num(w[n:]))
    return keys


for orig, al in pairs_itp:
    mo, ma = itp_sections(f'toppar/{orig}'), itp_sections(f'toppar/{al}')
    ao, aa = mo['atoms'], ma['atoms']
    check(len(ao) == len(aa), f'{al}: atom count')
    for x, y in zip(ao, aa):
        check(x[0] == y[0] and x[4] == y[4] and abs(float(x[6]) - float(y[6])) < 1e-6
              and abs(float(x[7]) - float(y[7])) < 1e-6, f'{al}: atom {x} vs {y}')
    to, ta = [w[1] for w in ao], [w[1] for w in aa]
    for t in set(ta):
        check(t in atomtypes, f'{al}: type {t} not in [ atomtypes ]')
        check(t in metal_paired, f'{al}: type {t} has no {metal} pair')
    line = f'{al}: {len(aa)} atoms, charge {sum(float(w[6]) for w in aa):+.4f}'
    for sec, (tsec, n) in term.items():
        lo, la = mo.get(sec, []), ma.get(sec, [])
        check(len(lo) == len(la), f'{al}: [ {sec} ] {len(lo)} vs {len(la)}')
        ko, ka = typed_keys(ff_orig, tsec, n), typed_keys(ff_al, tsec, n)
        found = 0
        for x, y in zip(lo, la):
            check(x[:n] == y[:n], f'{al}: [ {sec} ] atoms {x[:n]} vs {y[:n]}')
            i = [int(a) - 1 for a in x[:n]]
            so, sa = tuple(to[j] for j in i), tuple(ta[j] for j in i)
            po, pa = ko.get(min(so, so[::-1])), ka.get(min(sa, sa[::-1]))
            check((po is None) == (pa is None), f'{al}: [ {sec} ] {so}->{sa} parameters found {po is not None}/{pa is not None}')
            if po is not None and pa is not None:
                check(sorted(po) == sorted(pa), f'{al}: [ {sec} ] {so}->{sa} parameters differ')
                found += 1
        line += f', {sec} {len(la)} ({found} typed)'
    for sec in ('settles', 'exclusions'):
        if sec in mo:
            check([num(w) for w in mo[sec]] == [num(w) for w in ma.get(sec, [])], f'{al}: [ {sec} ] changed')
            line += f', {sec} kept'
    print(line)

# 4. repeated dihedral multiplicities ---------------------------------------
seen = {}
for w in ff_al.get('dihedraltypes', []):
    t = tuple(w[:4])
    k = (min(t, t[::-1]), w[4], round(float(w[-1])))
    seen[k] = seen.get(k, 0) + 1
rep = [k for k, v in seen.items() if v > 1 and k[1] == '9']
check(not rep, f'dihedral types with repeated multiplicity: {rep}')
print(f'dihedral types: {len(seen)} terms, repeated multiplicities: {len(rep)}')

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
