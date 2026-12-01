"""
Short methods paragraph of a run, from the settings of config.sh (exported in
the environment by steps/09_methods.sh) and, where available, the run folder
(particle size, chains kept, ligand/solvent inserted, final NPT time). Anything
not known is written as $X$.

Usage (through steps/09_methods.sh):
    python methods_text.py <run_folder> <out.md>
"""
import os
import re
import sys
import numpy as np
from itp_tools import itp_sections, read_gro, molecules_from_itps, gro_molecules

RUN, OUT = sys.argv[1], sys.argv[2]
E = os.environ
X = '$X$'

# element data of the Wulff builder (same values as build_particle.py, without importing ase)
WULFF = {'Au': ('4.078', '{111}, {100}, {110} and {210}', '1.00, 1.23, 1.29 and 1.33'),
         'Ag': ('4.060', '{111}, {100} and {110}', '1.16, 1.18 and 1.33')}


def get(key):
    v = E.get(key, '').strip()
    return v if v else X


def fnum(v):
    """Number without trailing zeros ('550' -> '550', '0.50' -> '0.5')."""
    try:
        return f'{float(v):g}'
    except ValueError:
        return v


def path(*p):
    return os.path.join(RUN, *p)


def last_time_ns(gro):
    """Simulation time of a gro written by mdrun (title '... t= <ps> ...')."""
    try:
        m = re.search(r't=\s*([0-9.eE+-]+)', open(gro).readline())
        return f'{float(m.group(1))/1000:g}' if m else None
    except OSError:
        return None


def molecule_counts(gro, itps):
    try:
        info = molecules_from_itps([i for i in itps if os.path.exists(i)])
        return dict(gro_molecules(read_gro(gro)[1], info))
    except (OSError, KeyError, ValueError):
        return {}


el, particle, polymer = get('NP_ELEMENT'), get('PARTICLE'), get('POLYMER')
ligand, solvent = get('LIGAND'), get('SOLVENT')
lab_pol, lab_lig, lab_sol = get('POLYMER_LABEL'), get('LIGAND_LABEL'), get('SOLVENT_LABEL')
ff = path('ff')
itps = [os.path.join(ff, f) for f in ('particle.itp', f'{polymer}.itp', f'{ligand}.itp', f'{solvent}.itp')]

# particle: atoms and diameter (2 x largest distance from the centroid)
natoms, diam = X, X
pgro = path('ff', 'particle.gro')
if os.path.exists(pgro):
    c = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in read_gro(pgro)[1]])
    natoms, diam = str(len(c)), f'{2*np.linalg.norm(c - c.mean(axis=0), axis=1).max():.2f}'
elif get('NP_NATOMS') != X:
    natoms = get('NP_NATOMS')
if diam == X and get('NP_DIAMETER') != X:
    diam = fnum(get('NP_DIAMETER'))

# polymer repeat units per chain
nres = X
pitp = path('ff_build', 'toppar', f'{polymer}.itp')
if os.path.exists(pitp):
    nres = str(len({w[2] for w in itp_sections(pitp)['atoms']}))

wulff = WULFF.get(el)
if wulff:
    np_text = (f'A Wulff-shaped {el} nanoparticle (fcc, $a$ = {wulff[0]} Å; {wulff[1]} facets with relative '
               f'surface energies {wulff[2]}) of diameter {diam} nm ({natoms} atoms) was built with ASE and '
               f'modelled as a non-bonded, uncharged particle.')
else:
    np_text = f'A {el} nanoparticle of diameter {diam} nm ({natoms} atoms) was modelled as a non-bonded, uncharged particle.'

# adsorbed systems: chains kept, ligand and solvent inserted, NPT time, per dcrit
dcrits = get('DCRITS').split() if get('DCRITS') != X else []
kept, nlig, nsol, tnpt = [], [], [], []
for d in dcrits:
    m = molecule_counts(path(f'ads_{d}', 'start.gro'), itps)
    kept.append(str(m[polymer]) if polymer in m else X)
    m = molecule_counts(path(f'ads_{d}', '07_fill', 'md.gro'), itps)
    nlig.append(str(m[ligand]) if ligand in m else X)
    nsol.append(str(m[solvent]) if solvent in m else X)
    t = last_time_ns(path(f'ads_{d}', '08_npt', 'md.gro'))
    tnpt.append(t if t else (fnum(get('NPT_NS')) if get('NPT_NS') not in (X, '-1') else X))


def per_dcrit(values, unit=''):
    if len(dcrits) <= 1:
        return (values[0] if values else X) + unit
    return ', '.join(f'{v}{unit}' for v in values[:-1]) + f' and {values[-1]}{unit}'


dc_text = per_dcrit([fnum(d) for d in dcrits], '') if dcrits else X
w_lig = get('W_LIGAND')
w_text = f'{100*float(w_lig):g}' if w_lig != X else X
dt_fs = f'{1000*float(get("DT")):g}' if get('DT') != X else X

if get('SURFACE_INTERACTIONS') == 'lb':
    ff_text = (f'Metal–organic interactions were obtained from the {el} Lennard-Jones parameters by '
               f'Lorentz–Berthelot mixing. ')
else:
    ff_text = (f'Metal–organic interactions were described by fitted {el}–X Lennard-Jones cross terms, with the '
               f'organic atom types split by molecule and chemical environment. ')

text = (
    f'{np_text} '
    f'{get("NPOLYMER")} {lab_pol} chains ({nres}-mers, CHARMM36/CGenFF) were inserted randomly around it in a '
    f'cubic box of {fnum(get("BOX0"))} nm edge. {ff_text}After energy minimisation, the system '
    f'was compressed for {fnum(get("COMP_NS"))} ns at {fnum(get("COMP_T"))} K and {fnum(get("COMP_P"))} bar, '
    f'annealed linearly from {fnum(get("ANNEAL_T0"))} to {fnum(get("ANNEAL_T1"))} K over '
    f'{fnum(get("ANNEAL_NS"))} ns at {fnum(get("ANNEAL_P"))} bar, and equilibrated for {fnum(get("EQUIL_NS"))} ns '
    f'at {fnum(get("EQUIL_T"))} K and {fnum(get("EQUIL_P"))} bar. Chains with any atom closer than '
    f'$d_c$ = {dc_text} nm to a metal atom were retained ({per_dcrit(kept)} chains, respectively), centred in a '
    f'cubic box of {fnum(get("BOX_FINAL"))} nm edge and equilibrated for {fnum(get("NVT_NS"))} ns at '
    f'{fnum(get("NVT_T"))} K (NVT). The free volume was then filled with a {w_text} wt% {lab_lig} '
    f'(CGenFF)/{lab_sol} mixture ({per_dcrit([f"{a} {lab_lig}/{b} {lab_sol}" for a, b in zip(nlig, nsol)])} '
    f'molecules{", respectively" if len(dcrits) > 1 else ""}), minimised, and simulated for '
    f'{per_dcrit(tnpt, " ns")} at {fnum(get("NPT_T"))} K and {fnum(get("NPT_P"))} bar (NPT). '
    f'All simulations used GROMACS with a {dt_fs} fs time step, LINCS constraints on bonds to hydrogen, '
    f'1.2 nm cut-offs with PME electrostatics and LJ-PME, the v-rescale thermostat ($\\tau_T$ = 1 ps) and '
    f'the isotropic C-rescale barostat ($\\tau_P$ = 5 ps).'
)
with open(OUT, 'w', encoding='utf-8') as f:
    f.write(text + '\n')
