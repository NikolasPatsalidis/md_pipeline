"""
Ligand-exchange data: adsorbed mass of every molecule name on a particle (surface)
vs time, from md_pipeline's Analysis.calc_adsorbed_mass_t.

An atom is adsorbed when its minimum-image distance to any surface atom is < dads.
Stored per molecule name and time (ps):
    'atoms'      mass of the directly adsorbed atoms (amu; surface coverage)
    'molecules'  full mass of the molecules with >= 1 adsorbed atom (amu)
    'nmolecules' number of those molecules
    'gamma_atoms', 'gamma_molecules'  the two masses per particle surface (mg/m^2),
                 only if the surface area is given (estimate_np_area.py, A_r)

The trajectory is streamed frame by frame (memory_demanding), so its size does not
matter. The gro is renumbered so the residue number is the molecule index
(md_pipeline uses it as molecule id) -> <output>/<gro name>_molnum.gro.

Usage:
    python compute_exchange.py --gro start.gro --trr traj.trr \
        --itps P1.itp DEA.itp TIP3.itp AUNP.itp --surface AUNP [--dads 0.4] [--area 77.0] \
        [--out output/exchange_dads0.4.pickle]
The itp of the surface must be the LAST one (md_pipeline builds its force-field info
from the last itp). The gro must be the start of the trajectory, with the same atoms.
"""
import argparse
import os
import time

import md_pipeline as mdp


def atoms_per_molecule(itp):
    """moleculetype name and number of atoms of an itp."""
    name, n, sec = None, 0, None
    for line in open(itp):
        s = line.split(';')[0].strip()
        if not s:
            continue
        if s.startswith('['):
            sec = s.strip('[] ').lower()
            continue
        if sec == 'moleculetype' and name is None:
            name = s.split()[0]
        elif sec == 'atoms':
            n += 1
    return name, n


def molnum(gro_in, gro_out, natoms):
    """Residue number = molecule index (GROMACS numbers residues, not molecules)."""
    lines = open(gro_in).read().splitlines()
    nat = int(lines[1])
    out, mol, cnt, prev = [], 0, 0, None
    for line in lines[2:2 + nat]:
        name = line[5:10].strip()
        if name not in natoms:
            raise KeyError(f'residue name {name} has no itp (have {list(natoms)}); '
                           f'residue names must equal the moleculetype names')
        if cnt == 0 or cnt == natoms[name] or name != prev:
            mol, cnt = mol + 1, 0
        cnt, prev = cnt + 1, name
        out.append(f'{mol % 100000:5d}' + line[5:])
    with open(gro_out, 'w') as f:
        f.write('\n'.join(lines[:2] + out + [lines[2 + nat]]) + '\n')
    return mol


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gro', required=True, help='start configuration of the trajectory')
    p.add_argument('--trr', required=True, help='trajectory (trr)')
    p.add_argument('--itps', nargs='+', required=True, help='molecule itps, surface itp last')
    p.add_argument('--surface', required=True, help='moleculetype name of the particle, e.g. AUNP')
    p.add_argument('--dads', type=float, default=0.4, help='adsorption distance (nm), default 0.4')
    p.add_argument('--area', type=float, default=None, help='particle surface (nm^2) -> Gamma (mg/m^2)')
    p.add_argument('--out', default=None, help='output pickle (default output/exchange_dads<dads>.pickle)')
    a = p.parse_args()

    out = a.out or os.path.join('output', f'exchange_dads{a.dads:g}.pickle')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    natoms = dict(atoms_per_molecule(i) for i in a.itps)
    gro_mn = os.path.join(os.path.dirname(out) or '.',
                          os.path.splitext(os.path.basename(a.gro))[0] + '_molnum.gro')
    print(f'{gro_mn}: {molnum(a.gro, gro_mn, natoms)} molecules')

    obj = mdp.Analysis(gro_mn, a.itps, memory_demanding=True)
    # frame key = absolute time (ps). get_timekey needs frame 0, which streaming deletes.
    obj.get_abstimekey = lambda: round(float(obj.get_time(obj.current_frame)), 3)
    obj.key_method = 'get_abstimekey'
    obj.setup_reading(a.trr)

    t0 = time.time()
    data = obj.calc_adsorbed_mass_t(a.surface, a.dads)
    data['info'] = {'gro': a.gro, 'trr': a.trr, 'dads': a.dads, 'surface': a.surface,
                    'time_unit': 'ps', 'mass_unit': 'amu',
                    'total_mass': {nm: float(obj.atom_mass[obj.mol_names == nm].sum()) for nm in data['atoms']},
                    'nmol': {nm: int(len(set(obj.mol_ids[obj.mol_names == nm]))) for nm in data['atoms']},
                    'surface_natoms': int((obj.mol_names == a.surface).sum())}
    # number of adsorbed molecules from the adsorbed-molecule mass (mass / molecular mass)
    mmol = {nm: data['info']['total_mass'][nm] / data['info']['nmol'][nm] for nm in data['molecules']}
    data['nmolecules'] = {nm: {k: int(round(m / mmol[nm])) for k, m in v.items()}
                          for nm, v in data['molecules'].items()}
    data['info']['molecular_mass'] = mmol
    data['info']['keys'] = {'atoms': 'mass of the atoms within dads of the surface (amu)',
                            'molecules': 'full mass of the molecules with >= 1 atom within dads (amu)',
                            'nmolecules': 'number of molecules with >= 1 atom within dads'}

    # Gamma (mg/m^2) = m (amu) * 1.66054e-21 mg / (A nm^2 * 1e-18 m^2)
    if a.area is not None:
        k = 1.66054e-3 / a.area
        for key in ('atoms', 'molecules'):
            data[f'gamma_{key}'] = {nm: {t: m * k for t, m in v.items()} for nm, v in data[key].items()}
        data['info']['area_nm2'] = a.area
        data['info']['keys']['gamma_atoms'] = "'atoms' per particle surface (mg/m^2)"
        data['info']['keys']['gamma_molecules'] = "'molecules' per particle surface (mg/m^2)"
    mdp.ass.save_data(data, out)
    nfr = len(next(iter(data['nmolecules'].values())))
    print(f'{nfr} frames in {time.time() - t0:.0f} s -> {out}')


if __name__ == '__main__':
    main()
