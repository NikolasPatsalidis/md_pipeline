import re
import os
import math
from collections import UserDict
from typing import Optional, Tuple, Dict, List, Set, Any
import copy
from dataclasses import dataclass
from collections import deque

# TODO: left to right settles etc not implemented
# TODO: exclusion lists mostly wrong when multiple exclusions are defined per line

def safe_compare_floats(a,b) -> bool:
    if (type(a) == float or type(a) == int) and (type(b) == float or type(b) == int):
        return math.isclose(a, b)
    else:
        return a == b
    
def safe_compare_coeffs(a,b) -> bool:
    if (type(a) == list or type(a) == tuple) and (type(b) == list or type(b) == tuple):
        if len(a) == len(b):
            for i in range(len(a)):
                ai = a[i]
                bi = b[i]
                if type(ai) == float and type(bi) == float:
                    if not safe_compare_floats(ai, bi):
                        return False
                elif (type(ai) == list or type(ai) == tuple) and (type(bi) == list or type(bi) == tuple):
                    if not safe_compare_coeffs(ai, bi):
                        return False
                else:
                    return False
            return True
        else:
            return False
    elif a is None:
        return b is None or ((type(b) == list or type(b) == tuple) and len(b) == 0)
    elif b is None:
        return a is None or ((type(a) == list or type(a) == tuple) and len(a) == 0)
    else:
        return a == b

def norm_pair_type(atype, btype):
    if atype is None or btype is None:
        return (atype, btype)
    elif atype <= btype:
        return (atype, btype)
    else:
        return (btype, atype)
    
def norm_triplet_type(atype: str, btype: str, ctype: str) -> Tuple[str,str,str]:
    if atype <= ctype:
        return (atype, btype, ctype)
    else:
        return (ctype, btype, atype)

def norm_quad_type(atype: str, btype: str, ctype: str, dtype: str) -> Tuple[str,str,str,str]:
    if atype < dtype:
        return (atype, btype, ctype, dtype)
    elif atype > dtype:
        return (dtype, ctype, btype, atype)
    else:
        if btype <= ctype:
            return (atype, btype, ctype, dtype)
        else:
            return (dtype, ctype, btype, atype)
        
def normalized_bond_atoms(atAindex, atBindex):
	if atAindex > atBindex:
		return (atBindex, atAindex)
	else:
		return (atAindex, atBindex)

def normalized_angle_atoms(atAindex, atBindex, atCindex):
	if atAindex > atCindex:
		return (atCindex, atBindex, atAindex)
	else:
		return (atAindex, atBindex, atCindex)

def normalized_dihedral_atoms(atAindex, atBindex, atCindex, atDindex):
    if atAindex > atDindex:
        return (atDindex, atCindex, atBindex, atAindex)
    elif atDindex > atAindex:
        return (atAindex, atBindex, atCindex, atDindex)
    else:
        raise Exception("Dihedral with same endpoints.")        
        
def wordsToFloats(words: List[str]) -> List[float]:
    return [float(word) for word in words]

def is_packed_sequence(lst: list[int]) -> bool:
    for i in lst:
        if type(i) != int:
            raise Exception('Expected a list of integers.')
    if len(lst) < 2:
        return True
    for i in range(1,len(lst)):
        if lst[i] - lst[i-1] != 1:
            return False
    return True

def separate_bonds(bond_list, middle_atom_indices, left_atom_indices, right_atom_indices):
    middle_bonds = []
    to_left_bonds = []
    to_right_bonds = []

    for bond in bond_list:
        middle_count = 0
        left_count = 0
        right_count = 0

        for atom in (bond[0], bond[1]):
            if atom in middle_atom_indices:
                middle_count += 1
            elif atom in left_atom_indices:
                left_count += 1                
            elif atom in right_atom_indices:
                right_count += 1

        total_count = middle_count + left_count + right_count
        if total_count > 2 or (left_count > 0 and right_count > 0):
            raise Exception("Oops")
        
        if total_count != 2:
            continue
        
        if middle_count > 0:
            if middle_count == 2:
                middle_bonds.append(bond)                            
            elif left_count == 1:                
                to_left_bonds.append(bond)
            else:
                to_right_bonds.append(bond)

    return middle_bonds, to_left_bonds, to_right_bonds 

def separate_angles(angle_list, middle_atom_indices, left_atom_indices, right_atom_indices):
    middle_angles = []
    to_left_angles = []
    to_right_angles = []

    for angle in angle_list:
        middle_count = 0
        left_count = 0
        right_count = 0

        for atom in (angle[0], angle[1], angle[2]):
            if atom in middle_atom_indices:
                middle_count += 1
            elif atom in left_atom_indices:
                left_count += 1                
            elif atom in right_atom_indices:
                right_count += 1

        total_count = middle_count + left_count + right_count
        if total_count > 3 or (left_count > 0 and right_count > 0):
            raise Exception("Oops")
        
        if total_count != 3:
            continue
        
        if middle_count > 0:
            if middle_count == 3:
                middle_angles.append(angle)                            
            elif left_count >= 1:
                to_left_angles.append(angle)
            else:
                to_right_angles.append(angle)

    return middle_angles, to_left_angles, to_right_angles 

def separate_dihedrals(dihedral_list, middle_atom_indices, left_atom_indices, right_atom_indices):
    middle_dihedrals = []
    to_left_dihedrals = []
    to_right_dihedrals = []

    for dihedral in dihedral_list:
        middle_count = 0
        left_count = 0
        right_count = 0

        for atom in (dihedral[0], dihedral[1], dihedral[2], dihedral[3]):
            if atom in middle_atom_indices:
                middle_count += 1
            elif atom in left_atom_indices:
                left_count += 1                
            elif atom in right_atom_indices:
                right_count += 1

        total_count = middle_count + left_count + right_count
        if total_count > 4: #or (left_count > 0 and right_count > 0):
            raise Exception(f"Oops {total_count} {left_count} {right_count}")
        
        if total_count != 4:
            continue
        
        if middle_count > 0:
            if middle_count == 4:
                middle_dihedrals.append(dihedral)                            
            elif left_count >= 1:
                to_left_dihedrals.append(dihedral)
            else:
                to_right_dihedrals.append(dihedral)

    return middle_dihedrals, to_left_dihedrals, to_right_dihedrals 

def separate_pairs(pair_list, middle_atom_indices, left_atom_indices, right_atom_indices):
    middle_pairs = []
    to_left_pairs = []
    to_right_pairs = []

    for pair in pair_list:
        middle_count = 0
        left_count = 0
        right_count = 0

        for atom in (pair[0], pair[1]):
            if atom in middle_atom_indices:
                middle_count += 1
            elif atom in left_atom_indices:
                left_count += 1                
            elif atom in right_atom_indices:
                right_count += 1

        total_count = middle_count + left_count + right_count
        if total_count > 2: # or (left_count > 0 and right_count > 0):
            raise Exception("Oops")
        
        if total_count != 2:
            continue
        
        if middle_count > 0:
            if middle_count == 2:
                middle_pairs.append(pair)                            
            elif left_count == 1:
                to_left_pairs.append(pair)
            else:
                to_right_pairs.append(pair)

    return middle_pairs, to_left_pairs, to_right_pairs 

def separate_exclusions(exclusion_list, middle_atom_indices, left_atom_indices, right_atom_indices):
    # TODO: does not work well with multiple exclusions defined in one line (like 1,3,2)
    middle_exclusions = []
    to_left_exclusions = []
    to_right_exclusions = []

    for exclusion in exclusion_list:
        middle_count = 0
        left_count = 0
        right_count = 0

        for atom in (exclusion[0], exclusion[1]):
            if atom in middle_atom_indices:
                middle_count += 1
            elif atom in left_atom_indices:
                left_count += 1                
            elif atom in right_atom_indices:
                right_count += 1

        total_count = middle_count + left_count + right_count
        if total_count > 2 or (left_count > 0 and right_count > 0):
            raise Exception("Oops")
        
        if total_count != 2:
            continue
        
        if middle_count > 0:
            if middle_count == 2:
                middle_exclusions.append(exclusion)                            
            elif left_count == 1:
                to_left_exclusions.append(exclusion)
            else:
                to_right_exclusions.append(exclusion)

    return middle_exclusions, to_left_exclusions, to_right_exclusions 

class AtomType:
    def __init__(self, id : Optional[int] = None, atom_type : Optional[str] = None, bond_type : Optional[str] = None, 
                 atomic_number : Optional[int] = None, mass : Optional[float] = None, charge : Optional[float] = None, 
                 ptype : Optional[str] = None, coeffs : Optional[Tuple[float,...]] = None):
        self.id = id
        self.atom_type = atom_type
        self.bond_type = bond_type
        self.atomic_number = atomic_number
        self.mass = mass
        self.charge = charge
        self.ptype = ptype
        self.coeffs = coeffs

    def __repr__(self):
        attrs = []
        if self.id is not None: attrs.append(f"id={repr(self.id)}")
        if self.atom_type is not None: attrs.append(f"atom_type={repr(self.atom_type)}")
        if self.bond_type is not None: attrs.append(f"bond_type={repr(self.bond_type)}")
        if self.atomic_number is not None: attrs.append(f"atomic_number={repr(self.atomic_number)}")
        if self.mass is not None: attrs.append(f"mass={repr(self.mass)}")
        if self.charge is not None: attrs.append(f"charge={repr(self.charge)}")
        if self.ptype is not None: attrs.append(f"ptype={repr(self.ptype)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        all_attrs = ", ".join(attrs)
        return f"AtomType({all_attrs})"
    
    def is_equivalent_to(self, other: 'AtomType'):
        return self.bond_type == other.bond_type and self.atomic_number == other.atomic_number and \
               safe_compare_floats(self.mass, other.mass) and safe_compare_floats(self.charge, other.charge) and \
               self.ptype == other.ptype and safe_compare_coeffs(self.coeffs, other.coeffs)
    
    def __eq__(self,other):
        if isinstance(other, AtomType):
            return self.atom_type == other.atom_type and self.is_equivalent_to(other)
        else:
            return NotImplemented
       
class NonBondParam:
    def __init__(self, id : Optional[int] = None, atype : Optional[str] = None, btype : Optional[str] = None, 
                 func : Optional[int] = None, coeffs : Optional[Tuple[float,...]] = None):
        self.id = id
        self.atype = atype
        self.btype = btype
        self.func = func
        self.coeffs = coeffs

    def unnorm_type(self) -> Tuple[str,str]:
        if self.atype is None or self.btype is None:
            raise ValueError('Not all atom types of the nonbonded parameter have been defined.')
        return (self.atype, self.btype)
    
    def norm_type(self) -> Tuple[str,str]:
        if self.atype is None or self.btype is None:
            raise ValueError('Not all atom types of the nonbonded parameter have been defined.')
        return norm_pair_type(self.atype, self.btype)

    def set_type(self, atype: str, btype: str) -> None:
        self.atype = atype
        self.btype = btype

    def __repr__(self):
        attrs = []
        if self.id is not None: attrs.append(f"id={repr(self.id)}")
        if self.atype is not None: attrs.append(f"atype={repr(self.atype)}")
        if self.btype is not None: attrs.append(f"btype={repr(self.btype)}")
        if self.func is not None: attrs.append(f"func={repr(self.func)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        all_attrs = ", ".join(attrs)
        return f"NonBondParam({all_attrs})"
    
    def __eq__(self,other):
        if isinstance(other, NonBondParam):
            return self.norm_type() == other.norm_type() and self.func == other.func and safe_compare_coeffs(self.coeffs, other.coeffs)
        else:
            return NotImplemented

class BondType:
    def __init__(self, id : Optional[int] = None, atype : Optional[str] = None, btype : Optional[str] = None, 
                 func : Optional[int] = None, coeffs : Optional[Tuple[float,...]] = None):
        self.id = id
        self.atype = atype
        self.btype = btype
        self.func = func
        self.coeffs = coeffs

    def unnorm_type(self) -> Tuple[str,str]:
        if self.atype is None or self.btype is None:
            raise ValueError('Not all atom types of the bond have been defined.')
        return (self.atype, self.btype)

    def norm_type(self) -> Tuple[str,str]:
        if self.atype is None or self.btype is None:
            raise ValueError('Not all atom types of the bond have been defined.')
        return norm_pair_type(self.atype, self.btype)

    def set_type(self, atype: str, btype: str) -> None:
        self.atype = atype
        self.btype = btype

    def __repr__(self):
        attrs = []
        if self.id is not None: attrs.append(f"id={repr(self.id)}")
        if self.atype is not None: attrs.append(f"atype={repr(self.atype)}")
        if self.btype is not None: attrs.append(f"btype={repr(self.btype)}")
        if self.func is not None: attrs.append(f"func={repr(self.func)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        all_attrs = ", ".join(attrs)
        return f"BondType({all_attrs})"
    
    def __eq__(self,other):
        if isinstance(other, BondType):
            return self.unnorm_type() == other.unnorm_type() and self.func == other.func and safe_compare_coeffs(self.coeffs, other.coeffs)
        else:
            return NotImplemented

class PairType:
    def __init__(self, id : Optional[int] = None, atype : Optional[str] = None, btype : Optional[str] = None, 
                 func : Optional[int] = None, coeffs : Optional[Tuple[float,...]] = None):
        self.id = id
        self.atype = atype
        self.btype = btype
        self.func = func
        self.coeffs = coeffs

    def unnorm_type(self) -> Tuple[str,str]:
        if self.atype is None or self.btype is None:
            raise ValueError('Not all atom types of the pair have been defined.')
        return (self.atype, self.btype)
    
    def norm_type(self) -> Tuple[str,str]:
        if self.atype is None or self.btype is None:
            raise ValueError('Not all atom types of the pair have been defined.')
        return norm_pair_type(self.atype, self.btype)

    def set_type(self, atype:str , btype: str) -> None:
        self.atype = atype
        self.btype = btype

    def __repr__(self):
        attrs = []
        if self.id is not None: attrs.append(f"id={repr(self.id)}")
        if self.atype is not None: attrs.append(f"atype={repr(self.atype)}")
        if self.btype is not None: attrs.append(f"btype={repr(self.btype)}")
        if self.func is not None: attrs.append(f"func={repr(self.func)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        all_attrs = ", ".join(attrs)
        return f"PairType({all_attrs})"
    
    def __eq__(self,other):
        if isinstance(other, PairType):
            return self.norm_type() == other.norm_type() and self.func == other.func and safe_compare_coeffs(self.coeffs, other.coeffs)
        else:
            return NotImplemented

class AngleType:
    def __init__(self, id : Optional[int] = None, atype : Optional[str] = None, btype : Optional[str] = None, 
                 ctype : Optional[str] = None, func : Optional[int] = None, coeffs : Optional[Tuple[float,...]] = None):
        self.id = id
        self.atype = atype
        self.btype = btype
        self.ctype = ctype
        self.func = func
        self.coeffs = coeffs

    def unnorm_type(self) -> Tuple[str,str,str]:
        if self.atype is None or self.btype is None or self.ctype is None:
            raise ValueError('Not all atom types of the angle have been defined.')
        return (self.atype, self.btype, self.ctype)
    
    def norm_type(self) -> Tuple[str,str,str]:
        if self.atype is None or self.btype is None or self.ctype is None:
            raise ValueError('Not all atom types of the angle have been defined.')
        return norm_triplet_type(self.atype, self.btype, self.ctype)

    def set_type(self, atype: str, btype: str, ctype: str) -> None:
        self.atype = atype
        self.btype = btype
        self.ctype = ctype

    def __repr__(self):
        attrs = []
        if self.id is not None: attrs.append(f"id={repr(self.id)}")
        if self.atype is not None: attrs.append(f"atype={repr(self.atype)}")
        if self.btype is not None: attrs.append(f"btype={repr(self.btype)}")
        if self.ctype is not None: attrs.append(f"ctype={repr(self.ctype)}")
        if self.func is not None: attrs.append(f"func={repr(self.func)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        all_attrs = ", ".join(attrs)
        return f"AngleType({all_attrs})"
    
    def __eq__(self,other):
        if isinstance(other, AngleType):
            return self.unnorm_type() == other.unnorm_type() and self.func == other.func and safe_compare_coeffs(self.coeffs, other.coeffs)
        else:
            return NotImplemented

class DihedralType:
    def __init__(self, id : Optional[int] = None, atype : Optional[str] = None, btype : Optional[str] = None, 
                 ctype : Optional[str] = None, dtype : Optional[str] = None, func : Optional[int] = None, 
                 coeffs : Optional[Tuple[float|int,...] | List[Tuple[float|int,...]]] = None):
        self.id = id
        self.atype = atype
        self.btype = btype
        self.ctype = ctype
        self.dtype = dtype
        self.func = func
        self.coeffs = coeffs

    def unnorm_type(self) -> Tuple[str,str,str,str]:
        if self.atype is None or self.btype is None or self.ctype is None or self.dtype is None:
            raise ValueError('Not all atome types of the dihedral have been defined.')
        return (self.atype, self.btype, self.ctype, self.dtype)

    def norm_type(self) -> Tuple[str,str,str,str]:
        if self.atype is None or self.btype is None or self.ctype is None or self.dtype is None:
            raise ValueError('Not all atome types of the dihedral have been defined.')
        return norm_quad_type(self.atype, self.btype, self.ctype, self.dtype)
    
    def set_type(self, atype: str, btype: str, ctype: str, dtype: str) -> None:
        self.atype = atype
        self.btype = btype
        self.ctype = ctype
        self.dtype = dtype

    def sanitize_multiplicity(self):
        if self.func == 9 and type(self.coeffs) == list:
            new_coeffs = []
            for c in self.coeffs:
                replaced = False
                for i in range(len(new_coeffs)):
                    if math.isclose(c[2], new_coeffs[i][2]):
                        new_coeffs[i] = c
                        replaced = True
                        break
                if not replaced:
                    new_coeffs.append(c)
            new_coeffs.sort(key = lambda x: x[2])
            if len(new_coeffs) == 1:
                self.coeffs = new_coeffs[0]
            else:
                self.coeffs = new_coeffs

    def __repr__(self):
        attrs = []
        if self.id is not None: attrs.append(f"id={repr(self.id)}")
        if self.atype is not None: attrs.append(f"atype={repr(self.atype)}")
        if self.btype is not None: attrs.append(f"btype={repr(self.btype)}")
        if self.ctype is not None: attrs.append(f"ctype={repr(self.ctype)}")
        if self.dtype is not None: attrs.append(f"dtype={repr(self.dtype)}")
        if self.func is not None: attrs.append(f"func={repr(self.func)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        all_attrs = ", ".join(attrs)
        return f"DihedralType({all_attrs})"
    
    def __eq__(self,other):
        if isinstance(other, DihedralType):
            return self.unnorm_type() == other.unnorm_type() and self.func == other.func and safe_compare_coeffs(self.coeffs, other.coeffs)
        else:
            return NotImplemented

class MolAtom:
    def __init__(self, nr : Optional[int] = None, typ : Optional[str] = None, resnr : Optional[int] = None, 
                 residue : Optional[str] = None, atom : Optional[str] = None, cgnr : Optional[int] = None, 
                 charge : Optional[float] = None, mass : Optional[float] = None):
        self.nr = nr
        self.typ = typ
        self.resnr = resnr
        self.residue = residue
        self.atom = atom
        self.cgnr = cgnr
        self.charge = charge        
        self.mass = mass
        self.final_charge : Optional[float] = None
        self.final_mass : Optional[float] = None

    def copy(self) -> 'MolAtom':
        return copy.copy(self)

    def __repr__(self):
        attrs = []
        if self.nr is not None: attrs.append(f"nr={repr(self.nr)}")
        if self.typ is not None: attrs.append(f"typ={repr(self.typ)}")
        if self.resnr is not None: attrs.append(f"resnr={repr(self.resnr)}")
        if self.residue is not None: attrs.append(f"residue={repr(self.residue)}")
        if self.atom is not None: attrs.append(f"atom={repr(self.atom)}")
        if self.cgnr is not None: attrs.append(f"cgnr={repr(self.cgnr)}")
        if self.charge is not None: attrs.append(f"charge={repr(self.charge)}")
        if self.mass is not None: attrs.append(f"mass={repr(self.mass)}")
        all_attrs = ", ".join(attrs)
        return f"MolAtom({all_attrs})"
    
    def is_equal_2(self,other):
        return self.nr == other.nr and self.typ == other.typ and self.resnr == other.resnr and \
                self.residue == other.residue and self.cgnr == other.cgnr and \
                safe_compare_floats(self.mass, other.mass)
    
    def __eq__(self,other):
        if isinstance(other, MolAtom):
            return self.nr == other.nr and self.typ == other.typ and self.resnr == other.resnr and \
                   self.residue == other.residue and self.atom == other.atom and self.cgnr == other.cgnr and \
                   safe_compare_floats(self.charge, other.charge) and safe_compare_floats(self.mass, other.mass)
        else:
            return NotImplemented
        
class AtomWithBondList:
    def __init__(self, atom_index):
        self.atom_index = atom_index
        self.bond_list = []
        self.visited = False

BondTuple = Tuple[int|float,...]
AngleTuple = Tuple[int|float,...]
DihedralTuple = Tuple[int|float,...]
PairTuple = Tuple[int|float,...]
SettlesTuple = Tuple[int|float,...]
ExclusionList = List[int]

class Bond:
    def __init__(self, atom1: int=0, atom2: int=0, func: Optional[int]=None, coeffs=Optional[Tuple[float,...]], mol_struct: Optional['MolStruct'] = None):
        self.atom1 = atom1
        self.atom2 = atom2
        self.func = func
        self.coeffs = copy.copy(coeffs)
        self.mol_struct = mol_struct

    def __repr__(self):
        attrs = []
        attrs.append(f"atom1={repr(self.atom1)}")
        attrs.append(f"atom2={repr(self.atom2)}")
        if self.func is not None: attrs.append(f"func={repr(self.func)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        # if self.mol_struct is not None: attrs.append(f"mol_struct={repr(self.mol_struct)}")
        all_attrs = ", ".join(attrs)
        return f"Bond({all_attrs})"
    
    def get_participating_atom_types(self, normalized: bool = True) -> Tuple[str,str]:
        if self.mol_struct is None:
            return ('','')
        atom1 = self.mol_struct.get_atom(self.atom1-1)
        atom2 = self.mol_struct.get_atom(self.atom2-1)
        typ1 = atom1.typ        # type: ignore
        typ2 = atom2.typ        # type: ignore
        if typ1 and typ2 and self.mol_struct.topology is not None:
            atom1 = self.mol_struct.topology.atom_types[typ1]
            atom2 = self.mol_struct.topology.atom_types[typ2]
            if atom1.bond_type: typ1 = atom1.bond_type
            if atom2.bond_type: typ2 = atom2.bond_type
        if typ1 is None: typ1 = ''
        if typ2 is None: typ2 = ''
        if normalized:
            return norm_pair_type(typ1, typ2)
        else:
            return (typ1,typ2)
        
    def is_equivalent_to(self, other: 'Bond') -> bool:
        if self.coeffs is not None or other.coeffs is not None:
            if self.func != other.func:
                return False
            return safe_compare_coeffs(self.coeffs, other.coeffs)
        else:
            if self.get_participating_atom_types(normalized=True) != other.get_participating_atom_types(normalized=True):
                return False
            if self.func != other.func:
                return False
        return True
    
    def is_same_as(self, other: 'Bond') -> bool:
        if normalized_bond_atoms(self.atom1, self.atom2) != normalized_bond_atoms(other.atom1, other.atom2):
            return False
        if not self.is_equivalent_to(other):
            return False
        return True

class Angle:
    def __init__(self, atom1: int=0, atom2: int=0, atom3: int=0, func: Optional[int]=None, coeffs=Optional[Tuple[float,...]], mol_struct: Optional['MolStruct'] = None):
        self.atom1 = atom1
        self.atom2 = atom2
        self.atom3 = atom3
        self.func = func
        self.coeffs = copy.copy(coeffs)
        self.mol_struct = mol_struct

    def __repr__(self):
        attrs = []
        attrs.append(f"atom1={repr(self.atom1)}")
        attrs.append(f"atom2={repr(self.atom2)}")
        attrs.append(f"atom3={repr(self.atom3)}")
        if self.func is not None: attrs.append(f"func={repr(self.func)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        # if self.mol_struct is not None: attrs.append(f"mol_struct={repr(self.mol_struct)}")
        all_attrs = ", ".join(attrs)
        return f"Angle({all_attrs})"

    def get_participating_atom_types(self, normalized: bool = True) -> Tuple[str,str,str]:
        if self.mol_struct is None:
            return ('','','')
        atom1 = self.mol_struct.get_atom(self.atom1-1)
        atom2 = self.mol_struct.get_atom(self.atom2-1)
        atom3 = self.mol_struct.get_atom(self.atom3-1)
        typ1 = atom1.typ
        typ2 = atom2.typ
        typ3 = atom3.typ
        if typ1 and typ2 and typ3 and self.mol_struct.topology is not None:
            atom1 = self.mol_struct.topology.atom_types[typ1]
            atom2 = self.mol_struct.topology.atom_types[typ2]
            atom3 = self.mol_struct.topology.atom_types[typ3]
            if atom1.bond_type: typ1 = atom1.bond_type
            if atom2.bond_type: typ2 = atom2.bond_type
            if atom3.bond_type: typ3 = atom3.bond_type
        if typ1 is None: typ1 = ''
        if typ2 is None: typ2 = ''
        if typ3 is None: typ3 = ''
        if normalized:
            return norm_triplet_type(typ1, typ2, typ3)
        else:
            return (typ1, typ2, typ3)

    def is_equivalent_to(self, other: 'Angle') -> bool:
        if self.coeffs is not None or other.coeffs is not None:
            if self.func != other.func:
                return False
            return safe_compare_coeffs(self.coeffs, other.coeffs)
        else:
            if self.get_participating_atom_types(normalized=True) != other.get_participating_atom_types(normalized=True):
                return False
            if self.func != other.func:
                return False
        return True
    
    def is_same_as(self, other: 'Angle') -> bool:
        if normalized_angle_atoms(self.atom1, self.atom2, self.atom3) != normalized_angle_atoms(other.atom1, other.atom2, other.atom3):
            return False
        if not self.is_equivalent_to(other):
            return False
        return True

class Dihedral:
    def __init__(self, atom1: int=0, atom2: int=0, atom3: int=0, atom4: int=0, func: Optional[int]=None, coeffs=Optional[Tuple[float,...]], mol_struct: Optional['MolStruct'] = None):
        self.atom1 = atom1
        self.atom2 = atom2
        self.atom3 = atom3
        self.atom4 = atom4
        self.func = func
        self.coeffs = copy.copy(coeffs)
        self.mol_struct = mol_struct

    def __repr__(self):
        attrs = []
        attrs.append(f"atom1={repr(self.atom1)}")
        attrs.append(f"atom2={repr(self.atom2)}")
        attrs.append(f"atom3={repr(self.atom3)}")
        attrs.append(f"atom4={repr(self.atom4)}")
        if self.func is not None: attrs.append(f"func={repr(self.func)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        # if self.mol_struct is not None: attrs.append(f"mol_struct={repr(self.mol_struct)}")
        all_attrs = ", ".join(attrs)
        return f"Dihedral({all_attrs})"

    def get_participating_atom_types(self, normalized: bool = True) -> Tuple[str,str,str,str]:
        if self.mol_struct is None:
            return ('','','','')
        atom1 = self.mol_struct.get_atom(self.atom1-1)
        atom2 = self.mol_struct.get_atom(self.atom2-1)
        atom3 = self.mol_struct.get_atom(self.atom3-1)
        atom4 = self.mol_struct.get_atom(self.atom4-1)
        typ1 = atom1.typ    # type: ignore
        typ2 = atom2.typ    # type: ignore
        typ3 = atom3.typ    # type: ignore
        typ4 = atom4.typ    # type: ignore
        if typ1 and typ2 and typ3 and typ4 and self.mol_struct.topology is not None:
            atom1 = self.mol_struct.topology.atom_types[typ1]
            atom2 = self.mol_struct.topology.atom_types[typ2]
            atom3 = self.mol_struct.topology.atom_types[typ3]
            atom4 = self.mol_struct.topology.atom_types[typ4]
            if atom1.bond_type: typ1 = atom1.bond_type
            if atom2.bond_type: typ2 = atom2.bond_type
            if atom3.bond_type: typ3 = atom3.bond_type
            if atom4.bond_type: typ4 = atom4.bond_type
        if typ1 is None: typ1 = ''
        if typ2 is None: typ2 = ''
        if typ3 is None: typ3 = ''
        if typ4 is None: typ4 = ''
        if normalized:
            return norm_quad_type(typ1, typ2, typ3, typ4)
        else:
            return (typ1, typ2, typ3, typ4)

    def is_equivalent_to(self, other: 'Dihedral') -> bool:
        if self.coeffs is not None or other.coeffs is not None:
            if self.func != other.func:
                return False
            return safe_compare_coeffs(self.coeffs, other.coeffs)
        else:
            if self.get_participating_atom_types(normalized=True) != other.get_participating_atom_types(normalized=True):
                return False
            if self.func != other.func:
                return False
        return True
    
    def is_same_as(self, other: 'Dihedral') -> bool:
        if normalized_dihedral_atoms(self.atom1, self.atom2, self.atom3, self.atom4) != normalized_dihedral_atoms(other.atom1, other.atom2, other.atom3, other.atom4):
            return False
        if not self.is_equivalent_to(other):
            return False
        return True

class Pair:
    def __init__(self, atom1: int=0, atom2: int=0, func: Optional[int]=None, coeffs=Optional[Tuple[float,...]], mol_struct: Optional['MolStruct'] = None):
        self.atom1 = atom1
        self.atom2 = atom2
        self.func = func
        self.coeffs = copy.copy(coeffs)
        self.mol_struct = mol_struct

    def __repr__(self):
        attrs = []
        attrs.append(f"atom1={repr(self.atom1)}")
        attrs.append(f"atom2={repr(self.atom2)}")
        if self.func is not None: attrs.append(f"func={repr(self.func)}")
        if self.coeffs is not None: attrs.append(f"coeffs={repr(self.coeffs)}")
        # if self.mol_struct is not None: attrs.append(f"mol_struct={repr(self.mol_struct)}")
        all_attrs = ", ".join(attrs)
        return f"Pair({all_attrs})"
    
    def get_participating_atom_types(self, normalized: bool = True) -> Tuple[str,str]:
        if self.mol_struct is None:
            return ('','')
        atom1 = self.mol_struct.get_atom(self.atom1-1)
        atom2 = self.mol_struct.get_atom(self.atom2-1)
        typ1 = atom1.typ    # type: ignore
        typ2 = atom2.typ    # type: ignore
        if typ1 is None: typ1 = ''
        if typ2 is None: typ2 = ''
        if normalized:
            return norm_pair_type(typ1, typ2)
        else:
            return (typ1,typ2)
        
    def is_equivalent_to(self, other: 'Pair') -> bool:
        if self.coeffs is not None or other.coeffs is not None:
            if self.func != other.func:
                return False
            return safe_compare_coeffs(self.coeffs, other.coeffs)
        else:
            if self.get_participating_atom_types(normalized=True) != other.get_participating_atom_types(normalized=True):
                return False
            if self.func != other.func:
                return False
        return True
    
    def is_same_as(self, other: 'Pair') -> bool:
        if normalized_bond_atoms(self.atom1, self.atom2) != normalized_bond_atoms(other.atom1, other.atom2):
            return False
        if not self.is_equivalent_to(other):
            return False
        return True

class MolStruct:
    def __init__(self):
        self.topology : Optional['GromacsTopology'] = None
        self.name : str = ''
        self.nrexcl : int = 0
        self.atoms : List[MolAtom] = []
        self.max_resnr : int = 0
        self.bonds : List[BondTuple] = []
        self.angles : List[AngleTuple] = []
        self.dihedrals : List[DihedralTuple] = []
        self.pairs : List[PairTuple] = []
        self.settles : List[SettlesTuple] = []
        self.exclusions : List[ExclusionList] = []
        self.excluded_pairs : List[Tuple[int,int]] = []     # zero based

        self.prev_molecule : Optional['MolStruct'] = None
        self.next_molecule : Optional['MolStruct'] = None
        self.to_prev_bonds : List[BondTuple] = []
        self.to_next_bonds : List[BondTuple] = []
        self.to_prev_angles : List[AngleTuple] = []
        self.to_next_angles : List[AngleTuple] = []
        self.to_prev_dihedrals : List[DihedralTuple] = []
        self.to_next_dihedrals : List[DihedralTuple] = []
        self.to_prev_exclusions : List[ExclusionList] = []
        self.to_next_exclusions : List[ExclusionList] = []
        self.to_prev_pairs : List[PairTuple] = []
        self.to_next_pairs : List[PairTuple] = []


    def write_atoms(self,f):
        has_mass = True
        for t in self.atoms:
            if not t.mass: 
                has_mass = False

        f.write('[ atoms ]\n')
        f.write('; nr \ttype \tresnr \tresidu \tatom \tcgnr \tcharge \t')
        if has_mass:
            f.write('mass \t')
        f.write('\n')
        
        for at in self.atoms:
            f.write(f'{at.nr} \t{at.typ} \t{at.resnr} \t{at.residue} \t{at.atom} \t{at.cgnr} \t{at.charge} \t')
            if has_mass:
                f.write(f'{at.mass} \t')
            f.write('\n')

        f.write('\n')

    def write_bonds(self,f):
        if len(self.bonds) == 0:
            return 
        f.write('[ bonds ]\n')
        f.write('; ai \taj \tfunct \tcoeffs\n');
        for b in self.bonds:
            for el in b:
                f.write(f'{el} \t')
            f.write('\n')
        f.write('\n')

    def write_pairs(self,f):
        if len(self.pairs) == 0:
            return
        f.write('[ pairs ]\n')
        f.write('; ai \taj \tfunct \tc6 \tc12 or\n')
        f.write('; ai \taj \tfunct \tfudgeQQ \tq1 \tq2 \tc6 \tc12\n');
        for p in self.pairs:
            for el in p:
                f.write(f'{el} \t')
            f.write('\n')
        f.write('\n')

    def write_angles(self,f):
        if len(self.angles) == 0:
            return
        f.write('[ angles ]\n')
        f.write('; ai \taj \tak \tfunct \tcoeffs\n');
        for a in self.angles:
            for el in a:
                f.write(f'{el} \t')
            f.write('\n')
        f.write('\n')

    def write_dihedrals(self,f):
        if len(self.dihedrals) == 0:
            return
        f.write('[ dihedrals ]\n')
        f.write('; ai \taj \tak \tal \tfunct \tcoeffs\n');
        for d in self.dihedrals:
            for el in d:
                f.write(f'{el} \t')
            f.write('\n')
        f.write('\n')

    def write_settles(self,f):
        if len(self.settles) == 0:
            return
        f.write('[ settles ]\n')
        f.write('; OW \tfunct \tdoh \tdhh\n');
        for s in self.settles:
            for el in s:
                f.write(f'{el} \t')
            f.write('\n')
        f.write('\n')

    def write_exclusions(self,f):
        if len(self.exclusions) == 0:
            return
        f.write('[ exclusions ]\n')
        for e in self.exclusions:
            for el in e:
                f.write(f'{el} \t')
            f.write('\n')
        f.write('\n')

    def write_topology(self,f):
        f.write('[ moleculetype ]\n')
        f.write('; name \tnrexcl\n')
        f.write(f'{self.name} \t{self.nrexcl}\n')
        f.write('\n')

        self.write_atoms(f)
        self.write_bonds(f)
        self.write_pairs(f)
        self.write_angles(f)
        self.write_dihedrals(f)
        self.write_settles(f)
        self.write_exclusions(f)


    def calc_max_resnr(self) -> int:
        result = 0
        for at in self.atoms:
            if at.resnr is not None and at.resnr > result:
                result = at.resnr
        return result

    def total_final_mass(self):
        result = 0.0
        for atom in self.atoms:
            if atom.final_mass is not None:
                result += atom.final_mass
        return result

    def extract_atoms_of_name(self, atom: str) -> List[MolAtom]:
        return [a for a in self.atoms if a.atom == atom]

    def get_atom(self, index: int) -> Optional[MolAtom]:
        if index >= 0 and index < len(self.atoms):
            return self.atoms[index]
        elif index < 0 and self.prev_molecule is not None:
            prev_index = len(self.prev_molecule.atoms) + index
            return self.prev_molecule.get_atom(prev_index)
        elif index >= len(self.atoms) and self.next_molecule is not None:
            next_index = index - len(self.atoms)
            return self.next_molecule.get_atom(next_index)
        else:
            return None

    def get_bond_list(self, internal: bool=True, to_prev: bool=False, to_next: bool=False) -> List[Bond]:
        lst = []
        if internal: lst.extend(self.bonds)
        if to_prev: lst.extend(self.to_prev_bonds)
        if to_next: lst.extend(self.to_next_bonds)
        result = []
        for b in lst:
            func = None
            coeffs = None
            if len(b) > 2:
                func = b[2]
                if len(b) > 3:
                    coeffs = b[3:]
            result.append(Bond(b[0],b[1],func,coeffs,self))     # type: ignore
        return result
    
    def get_angle_list(self, internal: bool=True, to_prev: bool=False, to_next: bool=False) -> List[Angle]:
        lst = []
        if internal: lst.extend(self.angles)
        if to_prev: lst.extend(self.to_prev_angles)
        if to_next: lst.extend(self.to_next_angles)
        result = []
        for a in lst:
            func = None
            coeffs = None
            if len(a) > 3:
                func = a[3]
                if len(a) > 4:
                    coeffs = a[4:]
            result.append(Angle(a[0],a[1],a[2],func,coeffs,self))     # type: ignore
        return result

    def get_dihedral_list(self, internal: bool=True, to_prev: bool=False, to_next: bool=False) -> List[Dihedral]:
        lst = []
        if internal: lst.extend(self.dihedrals)
        if to_prev: lst.extend(self.to_prev_dihedrals)
        if to_next: lst.extend(self.to_next_dihedrals)
        result = []
        for d in lst:
            func = None
            coeffs = None
            if len(d) > 4:
                func = d[4]
                if len(d) > 5:
                    coeffs = d[5:]
            result.append(Dihedral(d[0],d[1],d[2],d[3],func,coeffs,self))     # type: ignore
        return result

    def get_pair_list(self, internal: bool=True, to_prev: bool=False, to_next: bool=False) -> List[Pair]:
        lst = []
        if internal: lst.extend(self.pairs)
        if to_prev: lst.extend(self.to_prev_pairs)
        if to_next: lst.extend(self.to_next_pairs)
        result = []
        for p in lst:
            func = None
            coeffs = None
            if len(p) > 2:
                func = p[2]
                if len(p) > 3:
                    coeffs = p[3:]
            result.append(Pair(p[0],p[1],func,coeffs,self))     # type: ignore
        return result

    def get_used_atom_types(self) -> Set[str]:
        used = set()
        for atom in self.atoms:
            used.add(atom.typ)
        return used        

    def get_used_bond_types(self) -> Set[Tuple[str,str]]:
        used = set()
        atoms = self.atoms
        bonds = self.bonds
        for bond in bonds:
            i, j = bond[0]-1, bond[1]-1
            assert type(i) == int and type(j) == int
            used.add(norm_pair_type(atoms[i].typ, atoms[j].typ))
        return used

    def get_used_pair_types(self) -> Set[Tuple[str,str]]:
        used = set()
        atoms = self.atoms
        pairs = self.pairs
        for pair in pairs:
            i, j = pair[0]-1, pair[1]-1
            assert type(i) == int and type(j) == int
            used.add(norm_pair_type(atoms[i].typ, atoms[j].typ))
        return used

    def get_used_angle_types(self) -> Set[Tuple[str,str,str]]:
        used = set()
        atoms = self.atoms
        angles = self.angles
        for angle in angles:
            i, j, k = angle[0]-1, angle[1]-1, angle[2]-1
            used.add(norm_triplet_type(atoms[i].typ, atoms[j].typ, atoms[k].typ))       # type: ignore
        return used

    def get_used_dihedral_types(self) -> Set[Tuple[str,str,str,str]]:
        used = set()
        atoms = self.atoms
        dihedrals = self.dihedrals
        for dihedral in dihedrals:
            i, j, k, l = dihedral[0]-1, dihedral[1]-1, dihedral[2]-1, dihedral[3]-1
            assert type(i) == int and type(j) == int
            used.add(norm_quad_type(atoms[i].typ, atoms[j].typ, atoms[k].typ, atoms[l].typ))    # type: ignore
        return used
    
    def locate_dihedrals_of_atom_type(self, atype, normalized=True) -> List[Tuple[int, Tuple[int,int,int,int]]]:
        result = []
        atoms = self.atoms
        dihedrals = self.dihedrals
        if normalized:
            aatype = norm_quad_type(*atype)
        else:
            aatype = atype
        for idihedral, dihedral in enumerate(dihedrals):
            i, j, k, l = dihedral[0]-1, dihedral[1]-1, dihedral[2]-1, dihedral[3]-1
            if normalized:
                dtype = norm_quad_type(atoms[i].typ, atoms[j].typ, atoms[k].typ, atoms[l].typ)  # type: ignore
            else:
                dtype = (atoms[i].typ, atoms[j].typ, atoms[k].typ, atoms[l].typ)                # type: ignore
            if aatype == dtype:
                result.append((idihedral, dihedral))
        return result
    
    def extract_atoms(self, atom1: int, atom2: Optional[int], stops: Optional[List[Tuple[int,bool]]]):

        def is_not_endpoint(atom_index):
            if stops is None or len(stops) == 0:
                return True
            for s in stops:
                if s[0] == atom_index:
                    return False
            return True

        def is_acceptable_if_endpoint(atom_index):
            if stops is None or len(stops) == 0:
                return True
            for s in stops:
                if s[0] == atom_index:
                    return s[1]
            return True

        bidir_bonds = set()
        max_at_no = 0
        assert self.bonds is not None
        for bond in self.bonds:
            bidir_bonds.add((bond[0]-1, bond[1]-1))
            bidir_bonds.add((bond[1]-1, bond[0]-1))
            max_at_no = max(bond[0]-1, bond[1]-1, max_at_no)

        atoms_with_bonds = [AtomWithBondList(atom_number) for atom_number in range(max_at_no + 1)]  # type: ignore
        for bond in bidir_bonds:
            atoms_with_bonds[ bond[0] ].bond_list.append( (bond[0], bond[1]) )

        atom = atoms_with_bonds[atom1]
        atom.visited = True
        atom_indices = [atom1]

        stack = deque()
        for bond in atom.bond_list:
            if atom2 is None or bond[1] == atom2:
                if is_acceptable_if_endpoint(atoms_with_bonds[ bond[1] ].atom_index):
                    stack.append( atoms_with_bonds[ bond[1] ] ) 

        while len(stack) > 0:
            atom = stack.popleft()
            if atom.visited:
                continue
            atom_indices.append( atom.atom_index )
            atom.visited = True

            if is_not_endpoint(atom.atom_index):
                for bond in atom.bond_list:
                    nei_atom = atoms_with_bonds[ bond[1] ]
                    if not nei_atom.visited:
                        if is_acceptable_if_endpoint(nei_atom.atom_index):
                            stack.append(nei_atom)

        return sorted(atom_indices)
    
    def remove_offset(self) -> None:
        atom_numbers = sorted([a.nr for a in self.atoms])       # type: ignore
        if not is_packed_sequence(atom_numbers):
            raise Exception('The atom indices of the monomer are not sequential.')        
        offset = min(atom_numbers) - 1

        for a in self.atoms:
            a.nr -= offset

        def offset_tuple(tpl,n,offset):
            lst = list(tpl)
            for i in range(n):
                lst[i] -= offset
            return tuple(lst)
        
        for i, b in enumerate(self.bonds):
            self.bonds[i] = offset_tuple(b,2,offset)
        for i, b in enumerate(self.to_prev_bonds):
            self.to_prev_bonds[i] = offset_tuple(b,2,offset)
        for i, b in enumerate(self.to_next_bonds):
            self.to_next_bonds[i] = offset_tuple(b,2,offset)

        for i, a in enumerate(self.angles):
            self.angles[i] = offset_tuple(a,3,offset)
        for i, a in enumerate(self.to_prev_angles):
            self.to_prev_angles[i] = offset_tuple(a,3,offset)
        for i, a in enumerate(self.to_next_angles):
            self.to_next_angles[i] = offset_tuple(a,3,offset)

        for i, d in enumerate(self.dihedrals):
            self.dihedrals[i] = offset_tuple(d,4,offset)
        for i, d in enumerate(self.to_prev_dihedrals):
            self.to_prev_dihedrals[i] = offset_tuple(d,4,offset)
        for i, d in enumerate(self.to_next_dihedrals):
            self.to_next_dihedrals[i] = offset_tuple(d,4,offset)

        # TODO: does not work well with multiple exclusions defined in one line (like 1,3,2)
        for i, e in enumerate(self.exclusions):
            self.exclusions[i] = offset_tuple(e,2,offset)               # type: ignore
        for i, e in enumerate(self.to_prev_exclusions):
            self.to_prev_exclusions[i] = offset_tuple(e,2,offset)       # type: ignore
        for i, e in enumerate(self.to_next_exclusions):
            self.to_next_exclusions[i] = offset_tuple(e,2,offset)       # type: ignore

        for i, p in enumerate(self.pairs):
            self.pairs[i] = offset_tuple(p,2,offset)
        for i, p in enumerate(self.to_prev_pairs):
            self.to_prev_pairs[i] = offset_tuple(p,2,offset)
        for i, p in enumerate(self.to_next_pairs):
            self.to_next_pairs[i] = offset_tuple(p,2,offset)

        for i, e in enumerate(self.excluded_pairs):
            self.excluded_pairs[i] = offset_tuple(e,2,offset)           # type: ignore
    
    def split_to_monomers(self, monomer_atom_indices: List[List[int]]) -> List['MolStruct']:
        if len(monomer_atom_indices) < 3:
            raise Exception("I need at least three monomers!")
        
        for monomer in monomer_atom_indices:
            if not is_packed_sequence(monomer):
                raise Exception('Expecting the atom indices of all monomers to be sequential.')
            
        atom_numbers = [atom.nr for atom in self.atoms]
        if len(atom_numbers) == 0:
            raise Exception('No atoms in the molecule.')
        if not is_packed_sequence(atom_numbers) or atom_numbers[0] != 1:    # type: ignore
            raise Exception("Badly numbered atoms.")
            
        result : List[MolStruct] = []

        first = MolStruct()
        first.topology = self.topology
        first.atoms = [self.atoms[index].copy() for index in monomer_atom_indices[0]]
        first.bonds, _, first.to_next_bonds = separate_bonds(self.bonds, monomer_atom_indices[0], [], monomer_atom_indices[1])
        first.angles, _, first.to_next_angles = separate_angles(self.angles, monomer_atom_indices[0], [], monomer_atom_indices[1])
        first.dihedrals, _, first.to_next_dihedrals = separate_dihedrals(self.dihedrals, monomer_atom_indices[0], [], monomer_atom_indices[1])
        first.exclusions, _, first.to_next_exclusions = separate_exclusions(self.exclusions, monomer_atom_indices[0], [], monomer_atom_indices[1])
        first.pairs, _, first.to_next_pairs = separate_pairs(self.pairs, monomer_atom_indices[0], [], monomer_atom_indices[1])
        first.remove_offset()
        result.append(first)

        for imonomer in range(1,len(monomer_atom_indices)-1):
            left_indices = monomer_atom_indices[imonomer-1]
            middle_indices = monomer_atom_indices[imonomer]
            right_indices = monomer_atom_indices[imonomer+1]
            mid = MolStruct()
            mid.topology = self.topology
            mid.atoms = [self.atoms[index].copy() for index in middle_indices]
            mid.bonds, mid.to_prev_bonds, mid.to_next_bonds = separate_bonds(self.bonds, middle_indices, left_indices, right_indices)
            mid.angles, mid.to_prev_angles, mid.to_next_angles = separate_angles(self.angles, middle_indices, left_indices, right_indices)
            mid.dihedrals, mid.to_prev_dihedrals, mid.to_next_dihedrals = separate_dihedrals(self.dihedrals, middle_indices, left_indices, right_indices)
            mid.exclusions, mid.to_prev_exclusions, mid.to_next_exclusions = separate_exclusions(self.exclusions, middle_indices, left_indices, right_indices)
            mid.pairs, mid.to_prev_pairs, mid.to_next_pairs = separate_pairs(self.pairs, middle_indices, left_indices, right_indices)
            mid.remove_offset()
            result.append(mid)

        last = MolStruct()
        last.topology = self.topology
        last.atoms = [self.atoms[index].copy() for index in monomer_atom_indices[-1]]
        last.bonds, last.to_prev_bonds, _ = separate_bonds(self.bonds, monomer_atom_indices[-1], monomer_atom_indices[-2], [])
        last.angles, last.to_prev_angles, _ = separate_angles(self.angles, monomer_atom_indices[-1], monomer_atom_indices[-2], [])
        last.dihedrals, last.to_prev_dihedrals, _ = separate_dihedrals(self.dihedrals, monomer_atom_indices[-1], monomer_atom_indices[-2], [])
        last.exclusions, last.to_prev_exclusions, _ = separate_exclusions(self.exclusions, monomer_atom_indices[-1], monomer_atom_indices[-2], [])
        last.pairs, last.to_prev_pairs, _ = separate_pairs(self.pairs, monomer_atom_indices[-1], monomer_atom_indices[-2], [])
        last.remove_offset()
        result.append(last)

        if len(result) > 1:
            result[0].next_molecule = result[1]
            for i in range(1,len(result)-1):
                result[i].prev_molecule = result[i-1]
                result[i].next_molecule = result[i+1]
            result[-1].prev_molecule = result[-2]

        return result
    
    def has_same_atoms_with(self, other: 'MolStruct'):
        if len(other.atoms) != len(self.atoms):
            return False
        for i in range(len(self.atoms)):
            if not self.atoms[i].is_equal_2(other.atoms[i]):
                return False
        return True
    
    def compare_bond_types(self, other: 'MolStruct', internal: bool=True, to_prev: bool=False, to_next: bool=False) -> Tuple[List[Bond], List[Bond]]:
        bond_list = self.get_bond_list(internal=internal, to_prev=to_prev, to_next=to_next)
        other_bond_list = other.get_bond_list(internal=internal, to_prev=to_prev, to_next=to_next)
        i=0
        while i < len(bond_list):
            j=0
            while j < len(other_bond_list):
                if bond_list[i].is_same_as(other_bond_list[j]):
                    bond_list.pop(i)
                    other_bond_list.pop(j)
                    i -= 1
                    break
                j += 1
            i += 1
        return bond_list, other_bond_list

    def compare_angle_types(self, other: 'MolStruct', internal: bool=True, to_prev: bool=False, to_next: bool=False) -> Tuple[List[Angle], List[Angle]]:
        angle_list = self.get_angle_list()
        other_angle_list = other.get_angle_list()
        i=0
        while i < len(angle_list):
            j=0
            while j < len(other_angle_list):
                if angle_list[i].is_same_as(other_angle_list[j]):
                    angle_list.pop(i)
                    other_angle_list.pop(j)
                    i -= 1
                    break
                j += 1
            i += 1
        return angle_list, other_angle_list
       
    def compare_dihedral_types(self, other: 'MolStruct', internal: bool=True, to_prev: bool=False, to_next: bool=False) -> Tuple[List[Dihedral], List[Dihedral]]:
        dihedral_list = self.get_dihedral_list(internal=internal, to_prev=to_prev, to_next=to_next)
        other_dihedral_list = other.get_dihedral_list(internal=internal, to_prev=to_prev, to_next=to_next)
        i=0
        while i < len(dihedral_list):
            j=0
            while j < len(other_dihedral_list):
                if dihedral_list[i].is_same_as(other_dihedral_list[j]):
                    dihedral_list.pop(i)
                    other_dihedral_list.pop(j)
                    i -= 1
                    break
                j += 1
            i += 1
        return dihedral_list, other_dihedral_list

    def compare_pair_types(self, other: 'MolStruct', internal: bool=True, to_prev: bool=False, to_next: bool=False) -> Tuple[List[Pair], List[Pair]]:
        pair_list = self.get_pair_list(internal=internal, to_prev=to_prev, to_next=to_next)
        other_pair_list = other.get_pair_list(internal=internal, to_prev=to_prev, to_next=to_next)
        i=0
        while i < len(pair_list):
            j=0
            while j < len(other_pair_list):
                if pair_list[i].is_same_as(other_pair_list[j]):
                    pair_list.pop(i)
                    other_pair_list.pop(j)
                    i -= 1
                    break
                j += 1
            i += 1
        return pair_list, other_pair_list
    
    def compare_exclusion_types(self, other: 'MolStruct', internal: bool=True, to_prev: bool=False, to_next: bool=False) -> Tuple[List[ExclusionList], List[ExclusionList]]:
        # TODO: does not work well with multiple exclusions in one line (like 1,3,2)
        exclusion_list = []
        if internal: exclusion_list.extend(self.exclusions)
        if to_prev: exclusion_list.extend(self.to_prev_exclusions)
        if to_next: exclusion_list.extend(self.to_next_exclusions)
        other_exclusion_list = []
        if internal: other_exclusion_list.extend(other.exclusions)
        if to_prev: other_exclusion_list.extend(other.to_prev_exclusions)
        if to_next: other_exclusion_list.extend(other.to_next_exclusions)
        i=0
        while i < len(exclusion_list):
            j=0
            while j < len(other_exclusion_list):
                if normalized_bond_atoms(*exclusion_list[i]) == normalized_bond_atoms(*other_exclusion_list[j]):
                    exclusion_list.pop(i)
                    other_exclusion_list.pop(j)
                    i -= 1
                    break
                j += 1
            i += 1
        return exclusion_list, other_exclusion_list

class TopolAtom:
    def __init__(self, at_no: Optional[int] = None, at_name: Optional[str] = None, mol_no: Optional[int] = None, 
                 mol_name: Optional[str] = None, pos_in_mol: Optional[int] = None, mass: Optional[float] = None,
                 charge: Optional[float] = None):
        self.at_no = at_no
        self.at_name = at_name
        self.mol_no = mol_no
        self.mol_name = mol_name
        self.pos_in_mol = pos_in_mol
        self.mass = mass
        self.charge = charge

    def __repr__(self):
        attrs = []
        if self.at_no is not None: attrs.append(f"at_no={repr(self.at_no)}")
        if self.at_name is not None: attrs.append(f"at_name={repr(self.at_name)}")
        if self.mol_no is not None: attrs.append(f"mol_no={repr(self.mol_no)}")
        if self.mol_name is not None: attrs.append(f"mol_name={repr(self.mol_name)}")
        if self.pos_in_mol is not None: attrs.append(f"pos_in_mol={repr(self.pos_in_mol)}")
        if self.mass is not None: attrs.append(f"mass={repr(self.mass)}")
        if self.charge is not None: attrs.append(f"charge={repr(self.charge)}")
        all_attrs = ", ".join(attrs)
        return f"TopolAtom({all_attrs})"

class TopolMol:
    def __init__(self, mol_no: Optional[int] = None, mol_struct: Optional[MolStruct] = None):
        self.mol_no = mol_no
        self.mol_struct = mol_struct
        self.atoms : List[TopolAtom] = []

    
@dataclass
class MolWithCount:
    mol_name: str
    mol_count: int
    
def readLinesWithIncludes(filename : str) -> List[str]:
    f = open(filename, 'r')
    org_lines = f.readlines()
    f.close()

    includeRe = re.compile(r'^\s*\#include\s+\"(.+)\"\s*$', re.IGNORECASE)
    lines = []

    for l in org_lines:
        s = includeRe.search(l)
        if s:
            subfilename = os.path.join(os.path.dirname(filename), s.group(1))
            lines.extend(readLinesWithIncludes(subfilename))
        else:
            pos = l.find(';')
            if pos >= 0:
                l = l[:pos]
            l = l.strip()
            if len(l) > 0:
                lines.append(l)

    return lines

SectionList = List[Tuple[str, List[str]]]

def toSections(lines: List[str]) -> SectionList:
    sections = []
    section_title = ''
    section_lines = []
    sectionRe = re.compile(r'^\s*\[\s*(.+)\s*\]\s*$', re.IGNORECASE)

    for l in lines:
        if len(l) == 0:
            continue
        s = sectionRe.search(l)
        if s:
            if section_title != '':
                sections.append((section_title, section_lines))
            section_title = s.group(1).strip()
            section_lines = []
        else:
            if section_title == '':
                raise Exception("Line outside of section: " + l)
            else:
                section_lines.append(l)

    if section_title != '':
        sections.append((section_title, section_lines))

    return sections

def getDefaults(sections: SectionList) -> Dict[str,Any]:
    defaults = {}
    for section in sections:
        if section[0] == 'defaults':
            lines = section[1]
            if len(lines) > 0:
                words = lines[0].split()
                defaults['nbfunc'] = int(words[0])
                defaults['comb-rule'] = int(words[1])
                defaults['gen-pairs'] = words[2]
                defaults['fudgeLJ'] = float(words[3])
                defaults['fudgeQQ'] = float(words[4])
    return defaults

def getAtomTypes(sections: SectionList, nbfunc: Optional[int]) -> Dict[str, AtomType]:
    ncoeffs = 3 if nbfunc == 2 else 2
    atom_types = {}
    atom_index = 0
    for section in sections:
        if section[0] == 'atomtypes':
            lines = section[1]
            for line in lines:
                words = line.split()
                atom_name = words[0]
                rem = words[1:len(words)-ncoeffs-3]
                if len(rem) >= 2:
                    bond_type = rem[0]
                    atomic_number = int(rem[1])
                elif len(rem) == 1:
                    if words[1].isdigit():
                        bond_type = None
                        atomic_number = int(rem[0])
                    else:
                        bond_type = rem[0]
                        atomic_number = None
                atom_mass = float(words[-ncoeffs-3])
                charge = float(words[-ncoeffs-2])
                ptype = words[-ncoeffs-1]
                coeffs = tuple(wordsToFloats(words[-ncoeffs:]))
                atom_types[atom_name] = AtomType(id=atom_index, atom_type=atom_name, bond_type=bond_type, atomic_number=atomic_number,
                                                 mass=atom_mass, charge=charge, ptype=ptype, coeffs=coeffs)

                atom_index += 1
    return atom_types

def getNonBondParams(sections: SectionList) -> Dict[Tuple[str,str], NonBondParam]:
    nonbond_params = {}
    nonbond_param_index = 1
    for section in sections:
        if section[0] == 'nonbond_params':
            lines = section[1]
            for line in lines:
                words = line.split()
                atom_i = words[0]
                atom_j = words[1]
                func = int(words[2])
                coeffs = tuple(wordsToFloats(words[3:]))
                unnorm_type = (atom_i, atom_j)
                norm_type = norm_pair_type(*unnorm_type)
                if norm_type in nonbond_params:
                    nonbond_param = nonbond_params[norm_type]
                    nonbond_param.set_type(*unnorm_type)
                    nonbond_param.func = func
                    nonbond_param.coeffs = coeffs
                    print('Nonbonded parameter replacement:', unnorm_type)
                else:
                    nonbond_param = NonBondParam(id=nonbond_param_index, atype=atom_i, btype=atom_j, func=func, coeffs=coeffs)
                    nonbond_params[norm_type] = nonbond_param
                    nonbond_param_index += 1
    return nonbond_params

def getBondTypes(sections: SectionList) -> Dict[Tuple[str,str], BondType]:
    bond_types = {}
    bond_index = 1
    for section in sections:
        if section[0] == 'bondtypes':
            lines = section[1]
            for line in lines:
                # print(line)
                words = line.split()
                atom_i = words[0]
                atom_j = words[1]
                func = int(words[2])
                coeffs = tuple(wordsToFloats(words[3:]))
                unnorm_type = (atom_i, atom_j)
                norm_type = norm_pair_type(*unnorm_type)
                if norm_type in bond_types:
                    bond_type = bond_types[norm_type]
                    bond_type.set_type(*unnorm_type)
                    bond_type.func = func
                    bond_type.coeffs = coeffs
                    print('Bond type replacement:', unnorm_type)
                else:
                    bond_type = BondType(id=bond_index, atype=atom_i, btype=atom_j, func=func, coeffs=coeffs)
                    bond_types[bond_type.norm_type()] = bond_type
                    bond_index += 1
    return bond_types

def getPairTypes(sections: SectionList) -> Dict[Tuple[str,str], PairType]:
    pair_types = {}
    pair_index = 1
    for section in sections:
        if section[0] == 'pairtypes':
            lines = section[1]
            for line in lines:
                # print(line)
                words = line.split()
                atom_i = words[0]
                atom_j = words[1]
                func = int(words[2])
                coeffs = tuple(wordsToFloats(words[3:]))
                unnorm_type = (atom_i, atom_j)
                norm_type = norm_pair_type(*unnorm_type)
                if norm_type in pair_types:
                    pair_type = pair_types[norm_type]
                    pair_type.set_type(*unnorm_type)
                    pair_type.func = func
                    pair_type.coeffs = coeffs
                    print('Pair type replacement:', unnorm_type)
                else:
                    pair_type = PairType(id=pair_index, atype=atom_i, btype=atom_j, func=func, coeffs=coeffs)
                    pair_types[pair_type.norm_type()] = pair_type
                    pair_index += 1
    return pair_types

def getAngleTypes(sections: SectionList) -> Dict[Tuple[str,str,str], AngleType]:
    angle_types = {}
    angle_index = 1
    for section in sections:
        if section[0] == 'angletypes':
            lines = section[1]
            for line in lines:
                words = line.split()
                atom_i = words[0]
                atom_j = words[1]
                atom_k = words[2]
                func = int(words[3])
                coeffs = tuple(wordsToFloats(words[4:]))
                unnorm_type = (atom_i, atom_j, atom_k)
                norm_type = norm_triplet_type(*unnorm_type)
                if norm_type in angle_types:
                    angle_type = angle_types[norm_type]
                    angle_type.set_type(*unnorm_type)
                    angle_type.func = func
                    angle_type.coeffs = coeffs
                    print('Angle type replacement:', unnorm_type)
                else:
                    angle_type = AngleType(id=angle_index, atype=atom_i, btype=atom_j, ctype=atom_k, func=func, coeffs=coeffs)
                    angle_types[norm_type] = angle_type
                    angle_index += 1
    return angle_types

def getDihedralTypes(sections: SectionList) -> Dict[Tuple[str,str,str,str], DihedralType]:
    dihedral_types = {}
    dihedral_index = 1
    for section in sections:
        if section[0] == 'dihedraltypes':
            lines = section[1]
            for line in lines:
                words = line.split()
                #print(words)
                atom_i = words[0]
                atom_j = words[1]
                atom_k = words[2]
                atom_l = words[3]
                func = int(words[4])
                coeffs = tuple(wordsToFloats(words[5:]))
                unnorm_type = (atom_i, atom_j, atom_k, atom_l)
                norm_type = norm_quad_type(*unnorm_type)
                if norm_type in dihedral_types:
                    dihedral_type = dihedral_types[norm_type]
                    if func == dihedral_type.func and func in (1,4,9) and unnorm_type == dihedral_type.unnorm_type():
                        if type(dihedral_type.coeffs) == tuple:
                            dihedral_type.coeffs = [dihedral_type.coeffs]
                            dihedral_type.coeffs.append(coeffs)
                        elif type(dihedral_type.coeffs) == list:
                            dihedral_type.coeffs.append(coeffs)
                        else:
                            raise ValueError('Improperly initialized dihedral coeffs.')
                        # print('Dihedral type multiplicity:', unnorm_type, func)
                    else:
                        dihedral_type.set_type(*unnorm_type)
                        dihedral_type.func = func
                        dihedral_type.coeffs = coeffs
                        print('Dihedral type replacement:', unnorm_type, func)
                else:       
                    dihedral_type = DihedralType(id=dihedral_index, atype=atom_i, btype=atom_j, ctype=atom_k, dtype=atom_l, func=func, coeffs=coeffs)
                    dihedral_types[norm_type] = dihedral_type
                    dihedral_index += 1
    for dt in dihedral_types.values():
        dt.sanitize_multiplicity()
    return dihedral_types

def groupMolSections(sections: SectionList) -> List[Dict[str, List[str]]]:
    """
    Groups itp sections by molecule type
    """
    all_mol_sections = []
    expected_sections = ['atoms', 'bonds', 'angles', 'dihedrals', 'exclusions', 'pairs', 'settles']
    known_sections = copy.copy(expected_sections)
    known_sections.extend(['moleculetype','system','molecules'])
    # TODO: unknown expected_sections will cause known sections in the wrong order to be skipped. fix this.

    section_i = 0
    while section_i < len(sections):
        # Locate [moleculetype] section.
        if sections[section_i][0] == 'moleculetype':
            # Start a new molecule with the first section the [moleculetype] section.
            mol_sections = {sections[section_i][0]: sections[section_i][1]}
            # Loop through next sections and add them to the molecule.
            # Until an unexpected section is encountered.
            section_j = section_i + 1
            while section_j < len(sections) and sections[section_j][0] in expected_sections:
                section_name = sections[section_j][0]
                section_data = sections[section_j][1]
                if section_name in mol_sections:
                    mol_sections[section_name].extend(section_data)
                else:
                    mol_sections[section_name] = section_data
                section_j += 1
            all_mol_sections.append(mol_sections)
            section_i = section_j
            if section_j < len(sections) and sections[section_j][0] not in known_sections:
                print(80*"=")
                print(f"!!!!!! Unexpected section in Gromacs topology file: {sections[section_j][0]} !!!!!!")
                print(f"!!!!!! I have probably read the molecule wrong !!!!!!")
                print(80*"=")
        else:
            section_i += 1
    return all_mol_sections

def parseMolSections(mol_sections: Dict[str, List[str]]) -> MolStruct:
    mol_name_section = mol_sections['moleculetype']
    if len(mol_name_section) != 1: 
        raise Exception('Expected single line at molecule type section')    
    line = mol_name_section[0]
    words = line.split()
    result = MolStruct()
    result.name = words[0]
    result.nrexcl = int(words[1])

    atom_section = mol_sections['atoms']
    new_atoms = []
    nr = 1
    for line in atom_section:
        words = line.split()
        line_nr = int(words[0])
        if line_nr != nr: raise Exception('Expected atom number ' + str(line_nr))
        atom_type = words[1]
        resnr = int(words[2])
        residue = words[3]
        atom = words[4]
        cgnr = int(words[5])
        if len(words) > 6:
            atom_charge = float(words[6])
        else:
            atom_charge = None
        if len(words) > 7:
            atom_mass = float(words[7])
        else:
            atom_mass = None
        new_atoms.append(MolAtom(nr=line_nr, typ=atom_type, resnr=resnr, residue=residue,
                                 atom=atom, cgnr=cgnr, charge=atom_charge, mass=atom_mass))
        nr += 1
    result.atoms = new_atoms
    result.max_resnr = result.calc_max_resnr()

    bonds = []
    if 'bonds' in mol_sections:
        bond_section = mol_sections['bonds']
        for line in bond_section:
            words = line.split()
            atom_i = int(words[0])
            atom_j = int(words[1])
            bond_def = [atom_i, atom_j]
            if len(words) > 2:
                bond_type = int(words[2])
                bond_def.append(bond_type)
                if len(words) > 3:
                    bond_def.extend(wordsToFloats(words[3:]))   # type: ignore
            bonds.append(tuple(bond_def))
    result.bonds = bonds

    pairs = []
    if 'pairs' in mol_sections:
        pair_section = mol_sections['pairs']
        for line in pair_section:
            words = line.split()
            atom_i = int(words[0])
            atom_j = int(words[1])
            pair_def = [atom_i, atom_j]
            if len(words) > 2:
                pair_type = int(words[2])
                pair_def.append(pair_type)
                if len(words) > 3:
                    pair_def.extend(wordsToFloats(words[3:]))   # type: ignore
            pairs.append(tuple(pair_def))
    result.pairs = pairs

    angles = []
    if 'angles' in mol_sections:
        angle_section = mol_sections['angles']
        for line in angle_section:
            words = line.split()
            atom_i = int(words[0])
            atom_j = int(words[1])
            atom_k = int(words[2])
            angle_def = [atom_i, atom_j, atom_k]
            if len(words) > 3:
                angle_type = int(words[3])
                angle_def.append(angle_type)
                if len(words) > 4:
                    angle_def.extend(wordsToFloats(words[4:]))  # type: ignore
            angles.append(tuple(angle_def))
    result.angles = angles

    dihedrals = []
    if 'dihedrals' in mol_sections:
        dihedral_section = mol_sections['dihedrals']
        dihedral_index = 1
        for line in dihedral_section:
            #print(line)
            words = line.split()
            atom_i = int(words[0])
            atom_j = int(words[1])
            atom_k = int(words[2])
            atom_l = int(words[3])
            dihedral_def = [atom_i, atom_j, atom_k, atom_l]
            if len(words) > 4:
                dihedral_type = int(words[4])
                dihedral_def.append(dihedral_type)
                if len(words) > 5:
                    dihedral_def.extend(wordsToFloats(words[5:]))   # type: ignore
            dihedrals.append(tuple(dihedral_def))
    result.dihedrals = dihedrals

    exclusions = []
    if 'exclusions' in mol_sections:
        exclusions_section = mol_sections['exclusions']
        for line in exclusions_section:
            words = line.split()
            atoms = [int(w) for w in words]
            exclusions.append(tuple(atoms))
    result.exclusions = exclusions

    settles = []
    if 'settles' in mol_sections:
        settles_section = mol_sections['settles']
        for line in settles_section:
            settle = []
            words = line.split()
            settle.append(int(words[0]))
            settle.append(int(words[1]))
            for w in words[2:]:
                settle.append(float(w))
            settles.append(tuple(settle))
    result.settles = settles


    return result

def getMolecules(sections: SectionList) -> List[MolWithCount]:
    mols = []
    for section in sections:
        if section[0] == 'molecules':
            lines = section[1]
            for line in lines:
                words = line.split()
                mol_name = words[0]
                mol_count = int(words[1])
                mols.append(MolWithCount(mol_name, mol_count))
    return mols

def getSystem(sections: SectionList) -> str:
    for section in sections:
        if section[0] == 'system':
            return section[1][0]
    return ''

class AtomWithExcludingBonds:
    def __init__(self, number=0):
        self.number = number  # The position of the atom in the molecule. Starts from 1.
        self.bonds = []  # The positions of the bonded atoms.
        self.depth = None  # Used later in the algorithm.

def normalizeAtomPair(numberA, numberB):
    if (numberA <= numberB):
        return (numberA, numberB)
    else:
        return (numberB, numberA)

def combine_exclusions(containerA, containerB):
    # TODO: does not work well with multiple exclusions in one line (like 1,3,2)
    total = set()
    for excl in containerA:
        total.add(normalizeAtomPair(excl[0], excl[1]))
    for excl in containerB:
        total.add(normalizeAtomPair(excl[0], excl[1]))
    return list(total)

def duplicate_bond_direction(mol_bonds):
    result = set()
    for b in mol_bonds:
        if len(b) > 2:
            result.add((b[0],b[1],b[2]))
            result.add((b[1],b[0],b[2]))
        else:
            result.add((b[0],b[1]))
            result.add((b[1],b[0]))
    return list(result)

def build_exclusions(natoms, mol_bonds, nrexcl, filter_depth=None):
    mol_bonds = duplicate_bond_direction(mol_bonds)
    # We do not account for bonds that don't generate exclusions
    bondTypesWithoutExclusions = set([6, 9, 10])

    # First we define a map from the position to the atom
    # and we populate it.

    atomsByNumber = {}

    for i in range(natoms):
        number = i + 1
        atom = AtomWithExcludingBonds(number)
        atomsByNumber[number] = atom

    # Then we traverse the bonds and assign them to
    # their corresponding atoms.

    for bond in mol_bonds:
        from_atom = bond[0]
        to_atom = bond[1]
        bond_type = bond[2]
        if not bond_type in bondTypesWithoutExclusions:
            atom = atomsByNumber[from_atom]
            atom.bonds.append(to_atom)

    # Now we have the list  of atoms and each atom carries
    # a list with it's bonds. We will start to detect
    # the list of exclusions.

    # We will populate this list
    exclusions = set()

    # This list will be used as a LIFO stack
    nextAtoms = []

    # We loop through each atom
    for number in atomsByNumber.keys():
        # We get the atom and mark it's depth as 1.
        # We also mark it as the head atom.
        pd = atomsByNumber[number]
        pd.depth = 1
        headAtom = pd.number

        # The next atom to be examined is the first one.
        nextAtoms.append(pd)

        visited = set([headAtom])        

        # Examine while there are atoms in the stack/
        while len(nextAtoms) > 0:
            # Get the last atom appended.
            pd = nextAtoms.pop()
            # if headAtom == 12:
            #     print(pd.number, pd.depth)

            if (pd.depth <= nrexcl):
                # And append it's head->bonds combinations to the list of exclusions.
                # This will work fine when the popped atom is the first atom inserted
                # in nextAtoms.

                bondCount = len(pd.bonds)

                for j in range(bondCount):
                    bonded = pd.bonds[j]

                    if bonded not in visited:
                        visited.add(bonded)

                        if filter_depth is None or filter_depth == pd.depth:
                            # if headAtom == 12:
                            #     print("--->", headAtom, bonded, pd.depth)
                            exclusions.add(normalizeAtomPair(headAtom, bonded))

                        # If the current depth is less than the number of requested exclusions,
                        # then append the bonded atom to the stack so as to be examined later.
                        if (pd.depth < nrexcl):
                            # if headAtom == 12:
                            #     print("+", bonded)
                            pd2 = atomsByNumber[bonded]
                            pd2.depth = pd.depth + 1
                            nextAtoms.append(pd2)
        
        # break

    # print()
    # print('-'*80)
    # print()

    # We return the list of exclusions
    return list(exclusions)

class GromacsTopology:
    def __init__(self, filename: str=''):
        self.name : str = ''
        self.nbfunc : Optional[int] = None
        self.comb_rule : Optional[int] = None
        self.gen_pairs : Optional[str] = None   # TODO: convert to boolean
        self.fudgeLJ : Optional[float] = None
        self.fudgeQQ : Optional[float] = None
        self.atom_types : Dict[str, AtomType] = {}
        self.nonbond_params : Dict[Tuple[str,str], NonBondParam] = {}
        self.bond_types : Dict[Tuple[str,str], BondType] = {}
        self.pair_types : Dict[Tuple[str,str], PairType] = {}
        self.angle_types : Dict[Tuple[str,str,str], AngleType] = {}
        self.dihedral_types : Dict[Tuple[str,str,str,str], DihedralType] = {}
        self.molecule_types : Dict[str,MolStruct] = {}
        self.molecules : List[MolWithCount] = []
        self.atom_list : List[TopolAtom] = []
        self.mol_list : List[TopolMol] = []

        self.lines : List[str] = []
        self.sections : SectionList = []

        if len(filename) > 0:
            self.read_from_file(filename)


    def get_pair_type(self, typa, typb):
        norm_type = normalizeAtomPair(typa, typb)
        return self.pair_types.get(norm_type, None)
    
    def get_used_atom_types(self):
        used = set()
        for mol_struct in self.molecule_types.values():
            used |= mol_struct.get_used_atom_types()
        return used

    def get_used_bond_types(self):
        used = set()
        for mol_struct in self.molecule_types.values():
            used |= mol_struct.get_used_bond_types()
        return used

    def get_used_pair_types(self):
        used = set()
        for mol_struct in self.molecule_types.values():
            used |= mol_struct.get_used_pair_types()
        return used

    def get_used_angle_types(self):
        used = set()
        for mol_struct in self.molecule_types.values():
            used |= mol_struct.get_used_angle_types()
        return used

    def get_used_dihedral_types(self):
        used = set()
        for mol_struct in self.molecule_types.values():
            used |= mol_struct.get_used_dihedral_types()
        return used
    
    def locate_dihedrals_of_type(self, atype, normalized=True):
        result = {}
        for mol_struct in self.molecule_types.values():
            result[mol_struct.name] = mol_struct.locate_dihedrals_of_atom_type(atype, normalized)
        return result

    def read_from_file(self, filename):
        self.lines = readLinesWithIncludes(filename)
        self.sections = toSections(self.lines)

        defaults = getDefaults(self.sections)
        self.nbfunc = defaults.get('nbfunc')
        self.comb_rule = defaults.get('comb-rule')
        self.gen_pairs =  defaults.get('gen-pairs')
        self.fudgeLJ = defaults.get('fudgeLJ')
        self.fudgeQQ = defaults.get('fudgeQQ')

        self.atom_types = getAtomTypes(self.sections, self.nbfunc)
        self.atom_name_to_atom_id_map = {}
        self.atom_id_to_atom_name_map = {}
        for atName in self.atom_types:
            atId = self.atom_types[atName].id
            assert atId is not None
            self.atom_name_to_atom_id_map[atName] = atId
            self.atom_id_to_atom_name_map[atId] = atName

        self.nonbond_params = getNonBondParams(self.sections)
        self.bond_types = getBondTypes(self.sections)
        self.pair_types = getPairTypes(self.sections)
        self.angle_types = getAngleTypes(self.sections)
        self.dihedral_types = getDihedralTypes(self.sections)

        self.all_mol_sections = groupMolSections(self.sections)
        mol_structs = {}
        for mol_sections in self.all_mol_sections:
            mol_structure = parseMolSections(mol_sections)
            mol_structs[mol_structure.name] = mol_structure
        self.molecule_types = mol_structs

        self.molecules = getMolecules(self.sections)

        self.build_derived_members()

    def build_derived_members(self):
        for molecule_type in self.molecule_types.values():
            for mol_atom in molecule_type.atoms:
                mol_atom.final_mass = mol_atom.mass if mol_atom.mass is not None else self.atom_types[mol_atom.typ].mass
                mol_atom.final_charge = mol_atom.charge if mol_atom.charge is not None else self.atom_types[mol_atom.typ].charge

        at_no = 0
        mol_no = 0
        self.atom_list.clear()

        for mol in self.molecules:
            molStruct = self.molecule_types[mol.mol_name]
            autoExclusions = build_exclusions(len(molStruct.atoms), molStruct.bonds, molStruct.nrexcl)
            manualExclusions = molStruct.exclusions
            exclusions = combine_exclusions(autoExclusions, manualExclusions)
            excl_zero_based = []
            for e in exclusions:
                excl_zero_based.append((e[0]-1, e[1]-1))
            molStruct.excluded_pairs.clear()
            molStruct.excluded_pairs.extend(excl_zero_based)
            for moli in range(mol.mol_count):
                tm = TopolMol(mol_no, molStruct)
                self.mol_list.append(tm)
                pos_in_mol = 0
                for atom in molStruct.atoms:                    
                    mass = atom.mass if atom.mass else self.atom_types[atom.typ].mass
                    charge = atom.charge if atom.charge else self.atom_types[atom.typ].charge
                    ta = TopolAtom(at_no=at_no, 
                                   at_name=atom.typ, mol_no=mol_no, mol_name=molStruct.name, 
                                   pos_in_mol=pos_in_mol, mass=mass, charge=charge)
                    self.atom_list.append(ta)
                    tm.atoms.append(ta)
                    pos_in_mol += 1
                    at_no += 1
                mol_no += 1

    def reduce_atom_types(self):
        # First get a list of the existing atom types and augment it with the new atom types 
        # that will be mapped to each existing atom type.
        atom_types = copy.deepcopy([v for v in self.atom_types.values()])
        for atom_type in atom_types:
            atom_type.new_atom_type_obj = None  # type: ignore[attr-defined]

        # This mapping will get us from the current atom type (string) to the
        # reduced set to atom types (string)
        old_to_new_atom_type : Dict[str, str] = {}

        for index1 in range(len(atom_types)-1):        
            atom_type1 = atom_types[index1]
            if atom_type1.new_atom_type_obj is None:                                # type: ignore[attr-defined]
                new_atom_type_obj = copy.deepcopy(atom_type1)
                atom_type1.new_atom_type_obj = new_atom_type_obj                    # type: ignore[attr-defined]
                assert atom_type1.atom_type is not None and new_atom_type_obj.atom_type is not None
                old_to_new_atom_type[atom_type1.atom_type] = new_atom_type_obj.atom_type
                for index2 in range(index1+1, len(atom_types)):
                    atom_type2 = atom_types[index2]
                    if atom_type1.is_equivalent_to(atom_type2):
                        atom_type2.new_atom_type_obj = atom_type1.new_atom_type_obj                           # type: ignore[attr-defined]
                        old_to_new_atom_type[atom_type2.atom_type] = atom_type2.new_atom_type_obj.atom_type   # type: ignore[attr-defined]

        # Build the new atom types dictionary
        new_atom_types : Dict[str,AtomType] = {}
        for i, atom_type_str in enumerate(sorted(list(set(old_to_new_atom_type.values())))):
            atom_type_obj = self.atom_types[atom_type_str]
            atom_type_obj.id = i
            new_atom_types[atom_type_str] = atom_type_obj

        self.atom_types.clear()
        for k, v in new_atom_types.items():
            self.atom_types[k] = v

        # Update molecules with the new atom types
        for molecule_type in self.molecule_types.values():
            for atom in molecule_type.atoms:
                assert atom.typ is not None
                atom.typ = old_to_new_atom_type[atom.typ]

        # Rebuild derived members
        self.build_derived_members()

    def write_atom_types(self,f):
        has_bonded_types = has_atomic_numbers = True
        for t in self.atom_types.values():
            if not t.bond_type: 
                has_bonded_types = False
            if not t.atomic_number:
                has_atomic_numbers = False

        f.write('[ atomtypes ]\n')
        f.write('; name \t')
        if has_bonded_types:
            f.write('bonded_type \t')
        if has_atomic_numbers:
            f.write('at.num \t')
        f.write('mass \tcharge \tptype \tsigma? \tepsilon?\n')

        for k in sorted(self.atom_types.keys()):
            t = self.atom_types[k]
            f.write(f'{t.atom_type} \t')
            if has_bonded_types:
                f.write(f'{t.bond_type} \t')
            if has_atomic_numbers:
                f.write(f'{t.atomic_number} \t')            
            f.write(f'{t.mass} \t{t.charge} \t{t.ptype} \t')
            for coeff in t.coeffs:
                f.write(f'{coeff} \t')
            f.write('\n')
        
        f.write('\n')

    def write_nonbond_params(self,f):
        if len(self.nonbond_params) == 0:
            return
        f.write('[ nonbond_params ]\n')
        f.write('; atom_a \tatom_b \tfunc \tsigma? \tepsilon?\n')
        for k in sorted(self.nonbond_params.keys()):
            p = self.nonbond_params[k]
            f.write(f'{p.atype} \t{p.btype} \t{p.func} \t')
            for coeff in p.coeffs:
                f.write(f'{coeff} \t')
            f.write('\n')
        f.write('\n')

    def write_bondtypes(self,f):
        if len(self.bond_types) == 0:
            return
        f.write('[bondtypes]\n')
        f.write('; i \tj \tfunc \tb0? \tKb?\n')
        for k in sorted(self.bond_types.keys()):
            b = self.bond_types[k]
            f.write(f'{b.atype} \t{b.btype} \t{b.func} \t')
            for coeff in b.coeffs:
                f.write(f'{coeff} \t')
            f.write('\n')
        f.write('\n')

    def write_pairtypes(self,f):
        if len(self.pair_types) == 0:
            return
        f.write('[pairtypes]\n')
        f.write('; i \tj \tfunc \tsigma1-4? \tepsilon1-4?\n')
        for k in sorted(self.pair_types.keys()):
            p = self.pair_types[k]
            f.write(f'{p.atype} \t{p.btype} \t{p.func} \t')
            for coeff in p.coeffs:
                f.write(f'{coeff} \t')
            f.write('\n')
        f.write('\n')

    def write_angletypes(self,f):
        if len(self.angle_types) == 0:
            return
        f.write('[angletypes]\n')
        f.write('; i \tj \tk \tfunc \tcoeffs\n')
        for k in sorted(self.angle_types.keys()):
            a = self.angle_types[k]
            f.write(f'{a.atype} \t{a.btype} \t{a.ctype} \t{a.func} \t')
            for coeff in a.coeffs:
                f.write(f'{coeff} \t')
            f.write('\n')
        f.write('\n')

    def write_dihedraltypes(self,f):
        if len(self.dihedral_types) == 0:
            return
        f.write('[dihedraltypes]\n')
        f.write('; i \tj \tk \tfunc \tcoeffs\n')
        for k in sorted(self.dihedral_types.keys()):
            d = self.dihedral_types[k]
            if type(d.coeffs) == list:
                for lcoeffs in d.coeffs:
                    f.write(f'{d.atype} \t{d.btype} \t{d.ctype} \t{d.dtype} \t{d.func} \t')
                    for coeff in lcoeffs:
                        f.write(f'{coeff} \t')
                    f.write('\n')
            else:
                f.write(f'{d.atype} \t{d.btype} \t{d.ctype} \t{d.dtype} \t{d.func} \t')
                for coeff in d.coeffs:
                    f.write(f'{coeff} \t')
                f.write('\n')
        f.write('\n')
    

    def write_topology(self,f):
        f.write('[ defaults ]\n')
        f.write('; nbfunc \tcomb-rule \tgen-pairs \tfudgeLJ \tfudgeQQ\n')
        f.write(f'{self.nbfunc} \t{self.comb_rule} \t{self.gen_pairs} \t{self.fudgeLJ} \t{self.fudgeQQ}\n')
        f.write('\n')

        self.write_atom_types(f)
        self.write_nonbond_params(f)
        self.write_bondtypes(f)
        self.write_pairtypes(f)
        self.write_angletypes(f)
        self.write_dihedraltypes(f)





