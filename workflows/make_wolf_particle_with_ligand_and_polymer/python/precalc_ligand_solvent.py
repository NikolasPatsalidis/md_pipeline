"""
Number of ligand and solvent molecules that fill the free volume of a gro box
(particle + polymer) with a ligand/solvent mixture of ligand weight fraction w_lig,
assuming ideal mixing of the bulk densities.

Writes calculated_params.sh (ligand_nmols, solvent_nmols) and prints the counts.

Usage:
    python precalc_ligand_solvent.py conf.gro w_lig rho_particle rho_polymer rho_ligand rho_solvent \
        particle.itp polymer.itp ligand.itp solvent.itp
    (densities in g/cm^3, e.g. Au 19.32, Ag 10.49, PVP 1.04, DEA 0.7074, water 0.99)
"""
import sys
from itp_tools import molecule_info, read_gro, molecules_from_itps, gro_molecules

AMU_PER_NM3 = 602.214     # (g/cm^3) -> amu/nm^3

gro, w_lig = sys.argv[1], float(sys.argv[2])
METAL, POLYMER, LIGAND, SOLVENT = (float(x) for x in sys.argv[3:7])
itp_particle, itp_polymer, itp_ligand, itp_solvent = sys.argv[7:11]
names = [molecule_info(f)[0] for f in (itp_particle, itp_polymer, itp_ligand, itp_solvent)]
info = molecules_from_itps([itp_particle, itp_polymer, itp_ligand, itp_solvent])

_, atoms, box = read_gro(gro)
box = [float(x) for x in box.split()[:3]]
nmol = dict(gro_molecules(atoms, info))
n_particle, n_polymer = nmol.get(names[0], 0), nmol.get(names[1], 0)

V = box[0]*box[1]*box[2]
V_particle = n_particle*info[names[0]][1]/(METAL*AMU_PER_NM3)
V_polymer = n_polymer*info[names[1]][1]/(POLYMER*AMU_PER_NM3)
V_free = V - V_particle - V_polymer

rho_mix = 1.0/(w_lig/LIGAND + (1 - w_lig)/SOLVENT)
mass_mix = rho_mix*AMU_PER_NM3*V_free
n_lig = round(w_lig*mass_mix/info[names[2]][1])
n_sol = round((1 - w_lig)*mass_mix/info[names[3]][1])

print(f'{gro}: box {box}, {names[0]} {n_particle}, {names[1]} {n_polymer}')
print(f'V = {V:.1f} nm3, V_{names[0]} = {V_particle:.1f}, V_{names[1]} = {V_polymer:.1f}, V_free = {V_free:.1f} nm3')
print(f'mixture: {100*w_lig:.0f} wt% {names[2]}, ideal density {rho_mix:.4f} g/cm3')
print(f'{names[2]} = {n_lig}, {names[3]} = {n_sol}')

with open('calculated_params.sh', 'w') as f:
    f.write(f'ligand_nmols={n_lig}\nsolvent_nmols={n_sol}\n')
