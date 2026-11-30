"""
Match atom types for surface interactions: split the atom types of the molecules that
interact with a metal surface by molecule and chemical environment (element + bonded
neighbours), and give every new type its own metal-X Lennard-Jones pair from a fitted
surface table. Bonded and pair types are copied to the new types, so only the metal-X
interactions change.

Surface table (one line per pair): group  pair  sigma(A)  epsilon(kcal/mol)
    Au/S1P1   Au-C_CCHH   3.80  0.10
    group = <metal>/<moleculetype> (aliases: --alias water=TIP3 PVPm=S1P1)
    pair  = <metal>-<element>[_<sorted bonded elements>]

Reads topol.top (with the forcefield and the molecule itps), writes
<out-dir>/forcefield_AL.itp, <out-dir>/<molecule>_AL.itp for every molecule,
new_type_map.py and topol_AL.top. Prints "Checks ok" when every atom has a table entry
and every table entry is used.

Usage:
    python match_atom_types_for_surface_interactions.py --metal Au --table surface_table.txt \
        --molecules S1P1 DEA TIP3 [--alias water=TIP3 PVPm=S1P1] [--top topol.top] [--out-dir toppar]

Original code by a colleague (make_al_ff.py); generalised to any molecules and metal.
"""
import argparse
import sys
from grotop import GromacsTopology, NonBondParam, norm_pair_type, norm_triplet_type, norm_quad_type
import copy
from collections import deque

# set from the command line in main
metal = 'Au'
molecules = []
aliases = {}


def load_surface_ff(filename):
    with open(filename,'r') as f:
        lines = f.readlines()

    ff = {mol: {} for mol in molecules}

    for line in lines:
        parts = line.split()
        if not parts or parts[0].startswith('#'):
            continue

        group = parts[0]
        pair = parts[1]
        sigma = float(parts[2])
        epsilon = float(parts[3])

        gm = group.split('/')
        if len(gm) != 2 or gm[0] != metal:
            raise Exception(f"Bad group {group}: must be {metal}/<moleculetype>")
        group = aliases.get(gm[1], gm[1])
        if group not in ff:
            raise Exception(f"Bad group {parts[0]}: {group} is not one of the molecules {molecules}")

        ats = pair.split('-')
        if ats[0] != metal:
            raise Exception('Bad atom type')
        at_parts = ats[1].split('_')
        if len(at_parts) == 2:
            at = at_parts[0]
            bonded = at_parts[1]
        elif len(at_parts) == 1:
            at = at_parts[0]
            bonded = ''
        else:
            raise Exception('Bad atom parts')
        
        bonded = ''.join(sorted([chr for chr in bonded]))
        full_at = (at, bonded)

        ff[group][full_at] = {'sigma': sigma, 'epsilon': epsilon, 'ref_count': 0}
        
    return ff

def print_surface_ff(nik_ff):
    print("Surface FF table")
    print("----------------")
    for mol in sorted(nik_ff.keys()):
        print("Molecule:", mol)
        mol_ff = nik_ff[mol]
        for at in sorted(mol_ff.keys()):
            print(at, mol_ff[at])
    print()

def extract_mol_atoms_with_bonds(topol_mol, mol_name):
    atoms = [{'name': at.typ, 'mol_name': mol_name, 'elem': at.atom[0], 'charge': int(round(at.charge*1000)), 'bonds': []} for at in topol_mol.atoms]

    for bond in topol_mol.bonds:
        at1, at2 = bond[0]-1, bond[1]-1
        atoms[at1]['bonds'].append(atoms[at2]['elem'])
        atoms[at2]['bonds'].append(atoms[at1]['elem'])        

    for atom in atoms:
        atom['bonds'].sort()
        atom['bonds'] = ''.join(atom['bonds'])  

    return atoms    

def make_surface_types_per_current_type_map(atom_list):
    type_map = {}
    for atom in atom_list:
        name = atom['name']
        mol_name = atom['mol_name']
        nik_type = (mol_name, atom['elem'], atom['bonds'])
        if name in type_map:
            type_map[name].add(nik_type)
        else:
            type_map[name] = set([nik_type])    
    return type_map

def print_surface_types_per_current_type_map(org_type_map):
    print('Initial Surface Types Per Current Type')
    print('--------------------------------------')
    for name in sorted(org_type_map.keys()):
        print(name, sorted(list(org_type_map[name])))
    print()

def make_current_to_new_type_map(type_map):
    diffs = ['A','B','C','D','E','F','G']
    new_map = {}
    for org_type in sorted(type_map.keys()):
        nik_types = sorted(list(type_map[org_type]))
        if len(nik_types) == 1:
            nik_type = nik_types[0]
            new_map[(org_type, nik_type)] = org_type
        else:
            for i in range(len(nik_types)):
                nik_type = nik_types[i]
                diff = diffs[i]
                new_map[(org_type, nik_type)] = org_type + diff
    fts = set()
    for t in new_map.values():
        if t in fts:
            raise Exception('Oops, double type')
        fts.add(t)
    return new_map        

def print_current_to_new_type_map(new_type_map):
    print('New Type Map')
    print('--------------------------------------')
    for typ in sorted(new_type_map.keys()):
        print(typ[0], typ[1], '-->', new_type_map[typ])
    print()

def check_proper_mapping(new_type_map, nik_ff):
    error_count = 0
    print("Checking Proper Mapping...")
    print("--------------------------")

    for mol in nik_ff.values():
        for details in mol.values():
            details['ref_count'] = 0

    for typ in sorted(new_type_map.keys()):
        nik_mol_and_type = typ[1]
        nik_mol = nik_mol_and_type[0]
        nik_type = (nik_mol_and_type[1], nik_mol_and_type[2])
        if nik_mol in nik_ff and nik_type in nik_ff[nik_mol]:
            nik_ff[nik_mol][nik_type]['ref_count'] += 1
        else:
            error_count += 1
            print("!!! Type not found in the surface table:", nik_mol, nik_type)

    for mol in sorted(nik_ff.keys()):
        mol_ff = nik_ff[mol]
        for at in sorted(mol_ff.keys()):
            if mol_ff[at]['ref_count'] == 0:
                print('-->', at)
                print('-->', mol_ff[at])
                error_count += 1
                print("!!! Surface table type not referenced:", mol, at)

    if error_count > 0:
        print('Aborting...')
        sys.exit(1)
    else:
        print("Checks ok")

    print()

def extract_new_type_creations(new_type_map):
    ct2ntr = {}     # current_type to new_type reduced
    nt2ctf = {}     # new_type to current_type full
    for typ in sorted(new_type_map.keys()):
        curr_type = typ[0]
        new_type = new_type_map[typ]
        if curr_type != new_type:
            if curr_type in ct2ntr:
                ct2ntr[curr_type].append(new_type)
            else:
                ct2ntr[curr_type] = [new_type]
        nt2ctf[new_type] = curr_type
    return ct2ntr, nt2ctf

def create_new_atom_types(new_type_map, top):
    print('Creating New Atom Types...')
    print('--------------------------')
    max_id = max([typ.id for typ in top.atom_types.values()])
    for full_typ in sorted(new_type_map.keys()):
        curr_type = full_typ[0]
        new_type = new_type_map[full_typ]
        if curr_type != new_type:
            new_item = copy.deepcopy(top.atom_types[curr_type])
            new_item.atom_type = new_type
            new_item.id = max_id + 1
            top.atom_types[new_type] = new_item
            max_id += 1
            print(new_item)
    print()

def assign_new_types_to_mol(mol_struct, extracted_atoms, new_type_map):
    print('Assigning New Atom Types to', mol_struct.name, '...')
    print('-----------------------------------')

    assert(len(mol_struct.atoms) == len(extracted_atoms))

    new_atoms = []
    for iatom, atom in enumerate(mol_struct.atoms):
        extr_atom = extracted_atoms[iatom]
        new_atom = copy.deepcopy(atom)
        assert(extr_atom['name'] == new_atom.typ)
        typ = (extr_atom['name'], (mol_struct.name, extr_atom['elem'], extr_atom['bonds']))
        new_typ = new_type_map[typ]
        new_atom.typ = new_typ
        new_atoms.append(new_atom)
        print(new_atom)    

    mol_struct.atoms = new_atoms

    print()

def create_new_nonbond_params(top, nik_ff, new_type_map):
    print('Creating NonBond_Params...')
    print('--------------------------')
    ids = [nbp.id for nbp in top.nonbond_params.values()]
    max_id = max(ids) if len(ids) > 0 else -1
    for typ in sorted(new_type_map.keys()):
        curr_type = typ[0]
        new_type = new_type_map[typ]
        nik_mol_and_type = typ[1]
        nik_mol = nik_mol_and_type[0]
        nik_type = (nik_mol_and_type[1], nik_mol_and_type[2])

        if nik_mol in nik_ff and nik_type in nik_ff[nik_mol]:
            epsilon = nik_ff[nik_mol][nik_type]['epsilon'] * 4.1868
            sigma = nik_ff[nik_mol][nik_type]['sigma'] / 10.0
            nbt = NonBondParam()
            nbt.id = max_id + 1
            max_id += 1
            nbt.atype = metal
            nbt.btype = new_type
            nbt.func = 1    # TODO: check
            nbt.coeffs = (sigma, epsilon)
            top.nonbond_params[norm_pair_type(nbt.atype, nbt.btype)] = nbt
            print(nbt)
        else:
            raise Exception(f"Type not found in the surface table: {nik_mol} {nik_type}")
    print()

def detect_used_atom_types(top):
    result = set()
    for mol in top.molecule_types.values():
        for atom in mol.atoms:
            result.add(atom.typ)
    return result

def detect_used_pair_types(top):
    result = set()
    for mol in top.molecule_types.values():
        for pair in mol.pairs:
            idx0, idx1 = pair[0]-1, pair[1]-1
            at0, at1 = mol.atoms[idx0], mol.atoms[idx1]
            typ0, typ1 = at0.typ, at1.typ
            result.add(norm_pair_type(typ0, typ1))
    return result

def remove_unused_atom_types(top):
    print('Removing Unused Atom Types...')
    print('-----------------------------')

    used = detect_used_atom_types(top)

    kept = removed = 0
    ks = [k for k in top.atom_types.keys()]
    for k in ks:
        if k not in used:
            # print('Removing:', k)
            top.atom_types.pop(k)
            removed += 1
        else:
            kept += 1

    print("Kept", kept, "Removed", removed, "atom types")
    print()


def remove_unused_pair_types(top):
    print('Removing Unused Pair Types...')
    print('-----------------------------')

    used = detect_used_pair_types(top)

    kept = removed = 0
    ks = [k for k in top.pair_types.keys()]
    for k in ks:
        if norm_pair_type(*k) not in used:
            top.pair_types.pop(k)
            removed += 1
        else:
            kept += 1

    print("Kept", kept, "Removed", removed, "pair types")
    print()

def detect_used_bond_types(top):
    result = set()
    for mol in top.molecule_types.values():
        for bnd in mol.bonds:
            idx0, idx1 = bnd[0]-1, bnd[1]-1
            at0, at1 = mol.atoms[idx0], mol.atoms[idx1]
            typ0, typ1 = at0.typ, at1.typ
            result.add(norm_pair_type(typ0, typ1))
    return result

def remove_unused_bond_types(top):
    print('Removing Unused Bond Types...')
    print('-----------------------------')

    used = detect_used_bond_types(top)

    kept = removed = 0
    ks = [k for k in top.bond_types.keys()]
    for k in ks:
        if norm_pair_type(*k) not in used:
            top.bond_types.pop(k)
            removed += 1
        else:
            kept += 1

    print("Kept", kept, "Removed", removed, "bond types")
    print()

def detect_used_angle_types(top):
    result = set()
    for mol in top.molecule_types.values():
        for ang in mol.angles:
            idx0, idx1, idx2 = ang[0]-1, ang[1]-1, ang[2]-1
            at0, at1, at2 = mol.atoms[idx0], mol.atoms[idx1], mol.atoms[idx2]
            typ0, typ1, typ2 = at0.typ, at1.typ, at2.typ
            result.add(norm_triplet_type(typ0, typ1, typ2))
    return result

def remove_unused_angle_types(top):
    print('Removing Unused Angle Types...')
    print('-----------------------------')

    used = detect_used_angle_types(top)

    kept = removed = 0
    ks = [k for k in top.angle_types.keys()]
    for k in ks:
        if norm_triplet_type(*k) not in used:
            top.angle_types.pop(k)
            removed += 1
        else:
            kept += 1

    print("Kept", kept, "Removed", removed, "angle types")
    print()

def detect_used_dihedral_types(top):
    result = set()
    for mol in top.molecule_types.values():
        for dih in mol.dihedrals:
            idx0, idx1, idx2, idx3 = dih[0]-1, dih[1]-1, dih[2]-1, dih[3]-1
            at0, at1, at2, at3 = mol.atoms[idx0], mol.atoms[idx1], mol.atoms[idx2], mol.atoms[idx3]
            typ0, typ1, typ2, typ3 = at0.typ, at1.typ, at2.typ, at3.typ
            result.add(norm_quad_type(typ0, typ1, typ2, typ3))
    return result

def remove_unused_dihedral_types(top):
    print('Removing Unused Dihedral Types...')
    print('---------------------------------')

    used = detect_used_dihedral_types(top)

    kept = removed = 0
    ks = [k for k in top.dihedral_types.keys()]
    for k in ks:
        if norm_quad_type(*k) not in used:
            top.dihedral_types.pop(k)
            removed += 1
        else:
            kept += 1

    print("Kept", kept, "Removed", removed, "dihedral types")
    print()


def create_new_pair_types(new_type_map, top):
    print('Creating Pair Types...')
    print('----------------------')

    ct2ntr, nt2ctf = extract_new_type_creations(new_type_map)

    q = deque()
    for tk, tv in top.pair_types.items():
        ta, tb = tv.atype, tv.btype
        if ta in ct2ntr or tb in ct2ntr:
            q.append((ta, tb))

    st = set()
    while len(q) > 0:
        qe = q.popleft()
        ta, tb = qe[0], qe[1]
        if ta in ct2ntr:
            for t in ct2ntr[ta]:
                q.append((t,tb))
        elif tb in ct2ntr:
            for t in ct2ntr[tb]:
                q.append((ta,t))
        else:
            st.add(norm_pair_type(ta,tb))
    
    lst = sorted(list(st))

    ids = [pt.id for pt in top.pair_types.values()]
    max_id = max(ids) if len(ids) > 0 else -1

    for it in lst:
        atype = it[0]
        btype = it[1]
        ot = norm_pair_type(nt2ctf[atype], nt2ctf[btype])
        pt = top.pair_types[ot]
        npt = copy.deepcopy(pt)
        npt.id = max_id
        max_id += 1
        npt.atype = atype
        npt.btype = btype
        top.pair_types[(atype,btype)] = npt
        print(npt)

    print()

def create_new_bond_types(new_type_map, top):
    print('Creating BondTypes...')
    print('---------------------')

    ct2ntr, nt2ctf = extract_new_type_creations(new_type_map)

    q = deque()
    for btk, btv in top.bond_types.items():
        ta, tb = btv.atype, btv.btype
        if ta in ct2ntr or tb in ct2ntr:
            q.append((ta, tb))

    st = set()
    while len(q) > 0:
        qe = q.popleft()
        ta, tb = qe[0], qe[1]
        if ta in ct2ntr:
            for t in ct2ntr[ta]:
                q.append((t,tb))
        elif tb in ct2ntr:
            for t in ct2ntr[tb]:
                q.append((ta,t))
        else:
            st.add(norm_pair_type(ta,tb))
    
    lst = sorted(list(st))                

    ids = [bt.id for bt in top.bond_types.values()]
    max_id = max(ids) if len(ids) > 0 else -1

    for it in lst:
        atype = it[0]
        btype = it[1]
        ot = norm_pair_type(nt2ctf[atype], nt2ctf[btype])
        bt = top.bond_types[ot]
        nbt = copy.deepcopy(bt)
        nbt.id = max_id
        max_id += 1
        nbt.atype = atype
        nbt.btype = btype
        top.bond_types[(atype,btype)] = nbt
        print(nbt)

    print()

def create_new_angle_types(new_type_map, top):
    print('Creating AngleTypes...')
    print('---------------------')

    ct2ntr, nt2ctf = extract_new_type_creations(new_type_map)
    
    q = deque()
    for tk, tv in top.angle_types.items():
        ta, tb, tc = tv.atype, tv.btype, tv.ctype
        if ta in ct2ntr or tb in ct2ntr or tc in ct2ntr:
            q.append((ta, tb, tc))

    st = set()
    while len(q) > 0:
        qe = q.popleft()
        ta, tb, tc = qe[0], qe[1], qe[2]
        if ta in ct2ntr:
            for t in ct2ntr[ta]:
                q.append((t,tb,tc))
        elif tb in ct2ntr:
            for t in ct2ntr[tb]:
                q.append((ta,t,tc))
        elif tc in ct2ntr:
            for t in ct2ntr[tc]:
                q.append((ta,tb,t))
        else:
            st.add(norm_triplet_type(ta,tb,tc))
    
    lst = sorted(list(st))                

    ids = [at.id for at in top.angle_types.values()]
    max_id = max(ids) if len(ids) > 0 else -1

    for it in lst:
        atype = it[0]
        btype = it[1]
        ctype = it[2]
        ot = norm_triplet_type(nt2ctf[atype], nt2ctf[btype], nt2ctf[ctype])
        at = top.angle_types[ot]
        nat = copy.deepcopy(at)
        nat.id = max_id
        max_id += 1
        nat.atype = atype
        nat.btype = btype
        nat.ctype = ctype
        top.angle_types[(atype,btype,ctype)] = nat
        print(nat)

    print()

def create_new_dihedral_types(new_type_map, top):
    print('Creating DihedralTypes...')
    print('---------------------')

    ct2ntr, nt2ctf = extract_new_type_creations(new_type_map)
    
    q = deque()
    for tk, tv in top.dihedral_types.items():
        ta, tb, tc, td = tv.atype, tv.btype, tv.ctype, tv.dtype
        if ta in ct2ntr or tb in ct2ntr or tc in ct2ntr or td in ct2ntr:
            q.append((ta, tb, tc, td))

    st = set()
    while len(q) > 0:
        qe = q.popleft()
        ta, tb, tc, td = qe[0], qe[1], qe[2], qe[3]
        if ta in ct2ntr:
            for t in ct2ntr[ta]:
                q.append((t,tb,tc,td))
        elif tb in ct2ntr:
            for t in ct2ntr[tb]:
                q.append((ta,t,tc,td))
        elif tc in ct2ntr:
            for t in ct2ntr[tc]:
                q.append((ta,tb,t,td))
        elif td in ct2ntr:
            for t in ct2ntr[td]:
                q.append((ta,tb,tc,t))
        else:
            st.add(norm_quad_type(ta,tb,tc,td))
    
    lst = sorted(list(st))                

    ids = [at.id for at in top.dihedral_types.values()]
    max_id = max(ids) if len(ids) > 0 else -1

    for it in lst:
        atype = it[0]
        btype = it[1]
        ctype = it[2]
        dtype = it[3]
        ot = norm_quad_type(nt2ctf[atype], nt2ctf[btype], nt2ctf[ctype], nt2ctf[dtype])
        dt = top.dihedral_types[ot]
        ndt = copy.deepcopy(dt)
        ndt.id = max_id
        max_id += 1
        ndt.atype = atype
        ndt.btype = btype
        ndt.ctype = ctype
        ndt.dtype = dtype
        top.dihedral_types[(atype,btype,ctype,dtype)] = ndt
        print(ndt)

    print()



def main():
    global metal, molecules, aliases
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metal', required=True, help='atom type of the metal, e.g. Au')
    ap.add_argument('--table', required=True, help='fitted surface table (group pair sigma[A] epsilon[kcal/mol])')
    ap.add_argument('--molecules', nargs='+', required=True,
                    help='moleculetype names whose atom types are matched, e.g. S1P1 DEA TIP3')
    ap.add_argument('--alias', nargs='*', default=[],
                    help='table group name = moleculetype, e.g. water=TIP3 PVPm=S1P1')
    ap.add_argument('--top', default='topol.top', help='topology including forcefield and molecule itps')
    ap.add_argument('--out-dir', default='toppar', help='folder of the written itps')
    args = ap.parse_args()
    metal, molecules = args.metal, args.molecules
    aliases = dict(a.split('=') for a in args.alias)

    # Load the fitted surface table

    nik_ff = load_surface_ff(args.table)
    print_surface_ff(nik_ff)

    # Load Current Gromacs Topology and Mols

    top = GromacsTopology(args.top)
    mols = {}
    for name in molecules:
        if name not in top.molecule_types:
            sys.exit(f'moleculetype {name} not in {args.top} (have {list(top.molecule_types)})')
        mols[name] = top.molecule_types[name]

    # Gather Atoms of Mols of Interest

    mol_atoms = {name: extract_mol_atoms_with_bonds(mols[name], name) for name in molecules}
    all_atoms = []
    for name in molecules:
        all_atoms.extend(mol_atoms[name])

    # Create Mapping from Current Type to Possible New Types

    org_type_map = make_surface_types_per_current_type_map(all_atoms)
    print_surface_types_per_current_type_map(org_type_map)

    # Create Mapping from Current Type to Distinct New Type

    new_type_map = make_current_to_new_type_map(org_type_map)
    with open('new_type_map.py','w') as f:
        print('new_type_map =', repr(new_type_map), file=f)
    print_current_to_new_type_map(new_type_map)

    # Check Mapping

    check_proper_mapping(new_type_map, nik_ff)

    # Create New Atom Types

    create_new_atom_types(new_type_map, top)

    # Assign New Atom Types to Molecules

    for name in molecules:
        assign_new_types_to_mol(mols[name], mol_atoms[name], new_type_map)

    # Create NonBond Params

    create_new_nonbond_params(top, nik_ff, new_type_map)

    # Create New Pair, Bond, Angle and Dihedral Types

    create_new_pair_types(new_type_map, top)
    create_new_bond_types(new_type_map, top)
    create_new_angle_types(new_type_map, top)
    create_new_dihedral_types(new_type_map, top)

    # Remove Unused Pair, Bond, Angle and Dihedral Types

    remove_unused_atom_types(top)
    remove_unused_pair_types(top)
    remove_unused_bond_types(top)
    remove_unused_angle_types(top)
    remove_unused_dihedral_types(top)

    # Write New Files

    out = args.out_dir
    with open(f'{out}/forcefield_AL.itp','w') as f:
        top.write_topology(f)
    for name in molecules:
        with open(f'{out}/{name}_AL.itp','w') as f:
            top.molecule_types[name].write_topology(f)

    with open('topol_AL.top','w') as f:
        f.write(f'#include "{out}/forcefield_AL.itp"\n')
        for name in molecules:
            f.write(f'#include "{out}/{name}_AL.itp"\n')
        f.write('\n')
        f.write('[ system ]\n')
        f.write('; Name\n')
        f.write('surface interactions\n')
        f.write('\n')
        f.write('[ molecules ]\n')
        f.write('; Compound \t#mols\n')
        for mol_with_count in top.molecules:
            f.write(f'{mol_with_count.mol_name} \t{mol_with_count.mol_count}\n')


if __name__ == "__main__":
    main()
