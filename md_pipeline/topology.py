"""Topology: reading/writing GROMACS and LAMMPS topologies and trajectories, merging, filtering.

Part of the md_pipeline package (split from md_pipeline.py without changes)."""
import numpy as np
from matplotlib import pyplot as plt

from time import perf_counter
from scipy.optimize import minimize #,dual_annealing
from numba import jit,prange
from numba.experimental import jitclass
import os
import sys
import inspect
import logging
import coloredlogs

from scipy.integrate import simpson
from pytrr import GroTrrReader
from scipy.optimize import dual_annealing,differential_evolution
import pandas as pd

import matplotlib

#import lammpsreader

import pickle
import psutil
import os

from .logs import *
from .utilities import *
from .kernels import *
from .fitting import *
from .energy_xpcs_plotting import *
from . import lammpsreader          # used by the LAMMPS readers




class Topology:
    """Minimal container for atomistic topology and force-field data.

    This class stores per-atom arrays (types, charges, masses,
    molecule ids/names) together with coordinate timeframes and
    force-field parameter tables. It acts as the common in-memory
    representation for molecular systems manipulated by the analysis
    and reaction workflow classes.

    Parameters
    ----------
    natoms : int
        Number of atoms in the system.
    at_types : array-like or str, optional
        Atom type identifiers for each atom. If a scalar is given it is
        broadcast to all atoms.
    atom_code : array-like or str, optional
        Alternate per-atom label, typically mirroring ``at_types``.
    mol_ids : array-like or int, optional
        Molecule id for each atom; broadcast if scalar.
    mol_names : array-like or str, optional
        Molecule name for each atom; broadcast if scalar.
    atom_charge : array-like or float, optional
        Partial atomic charges; broadcast if scalar.
    atom_mass : array-like or float, optional
        Atomic masses; broadcast if scalar.
    timeframes : dict, optional
        Mapping from frame index to dictionaries containing e.g.
        coordinates, box vectors, time, step.
    neibs, connectivity, angles, dihedrals, pairs, exclusions : dict, optional
        Topology dictionaries describing bonded and nonbonded
        connectivity.
    atomtypes, bondtypes, angletypes, dihedraltypes : dict, optional
        Force-field parameter tables stored under ``self.ff``.
    """

    def __init__(self,natoms,at_types='ATOP',atom_code='ATOP',mol_ids=1,mol_names='MTOP',
                 atom_charge=0.0,atom_mass=10.0,timeframes= dict(),neibs=dict(),
                 connectivity=dict(),angles=dict(),dihedrals=dict(),pairs=dict(),exclusions=dict(),
                 atomtypes=dict(),bondtypes=dict(),angletypes=dict(),dihedraltypes=dict(),
                 ):
        self.at_ids = np.arange(0,natoms,1,dtype='i')
        self.ff = self.FFparams()
        defaults_str = ['at_types','mol_names','atom_code']
        defaults_int = ['mol_ids']
        defaults_float = ['atom_charge','atom_mass']
        update_defaults = ['timeframes','neibs','connectivity','angles','dihedrals','pairs','exclusions']
        update_ff_defaults = ['atomtypes','bondtypes','angletypes','dihedraltypes']
        self.exclusions_map = dict()
        for a in defaults_str:
            setattr(self,a,np.empty(natoms,dtype=object))
        for a in defaults_int:
            setattr(self,a,np.empty(natoms,dtype=int))
        for a in defaults_float:
            setattr(self,a,np.empty(natoms,dtype=float))

        if mol_ids is not None:
            self.mol_ids[:] = mol_ids
        if atom_code is not None:
            self.atom_code[:] = atom_code
        if mol_names is not None:
            self.mol_names[:] = mol_names
        if at_types is not None:
            self.at_types[:] = at_types

        if atom_charge is not None:
            self.atom_charge[:] = atom_charge
        if atom_mass is not None:
            self.atom_mass[:] = atom_mass


        for a in update_defaults:
            d = locals()[a]
            setattr(self,a,d)
        for a in update_ff_defaults:
            d = locals()[a]
            setattr(self.ff,a,d)
        return

    class FFparams():
        """Lightweight container for force-field parameter tables."""

        def __init__(self):
            self.atomtypes = dict()
            self.bondtypes = dict()
            self.angletypes = dict()
            self.dihedraltypes = dict()
            self.nonbond_params = dict()
            self.pairtypes = dict()        # [ pairtypes ] (e.g. CHARMM 1-4 LJ)
            self.defaults = None           # [ defaults ] line of the .top as a tuple of strings
            return
        def add_posres(self,data):
            """Attach positional restraint definitions to the force field.

            Parameters
            ----------
            data : dict or list of dict
                Positional restraint entries, each describing the atoms
                and restraint parameters to be applied.
            """
            if type(data) is list:
                if type(data[0]) is not dict:
                    raise Exception('give prober informations see function documentation')
            if type(data) is dict:
                data = [data]
            self.posres = data
            return
        @property
        def nbondtypes(self):
            """Number of bond types"""
            return len(self.bondtypes)

        @property
        def nangletypes(self):
            """Number of angle types"""
            return len(self.angletypes)

        @property
        def natomtypes(self):
            """Number of atom types"""
            return len(self.atomtypes)

        @property
        def ndihedraltypes(self):
            """Number of dihedral types"""
            return len(self.dihedraltypes)

    @property
    def total_charge(self):
        """Total charge of the system (sum of all atomic charges)."""
        return self.atom_charge.sum()
    @property
    def total_mass(self):
        """Total mass of the system (sum of all atomic masses)."""
        return self.atom_mass.sum()
    @property
    def inspect_system(self):
        """Return a :class:`pandas.DataFrame` summarising atom properties."""
        names = ['at_ids','at_types','mol_ids',
                 'mol_names','atom_charge','atom_mass','atom_code']

        return pd.DataFrame({ a:getattr(self,a) for a in names} )


    @property
    def nframes(self):
        """Number of coordinate frames stored in ``timeframes``."""
        return len(self.timeframes)

    def get_key(self):
        """Return a frame key using the current ``key_method`` strategy."""
        key_func = getattr(self,self.key_method)
        key = key_func()
        return key

    def get_timekey(self):
        """Return time difference between current frame and first frame.

        The returned value is rounded according to ``self.round_dec``
        and is typically used as the x-axis key for time-dependent
        properties.
        """
        t0 = self.get_time(self.first_frame)
        tf = self.get_time(self.current_frame)
        return round(tf-t0,self.round_dec)

    def get_exkey(self):
        """Return relative box extension along *x* between first and current frame."""
        e0 = self.get_box(self.first_frame)[0]
        et = self.get_box(self.current_frame)[0]
        return round((et-e0)/e0,self.round_dec)

    def dict_to_sorted_numpy(self,attr_name):
        """Precompute a sorted view of dictionary keys as a 2D array.

        For a topology dictionary whose keys are tuples of atom indices
        (e.g. bonds, angles, dihedrals), this creates an ``(N, 2)``
        array with the first and last index of each key sorted by the
        first index. The array is stored as ``sorted_<attr_name>_keys``
        on the instance and is useful for efficient range searches.
        """
        #t0 = perf_counter()

        attr = getattr(self,attr_name)
        if type(attr) is not dict:
            raise TypeError('This function is for working with dictionaries')

        keys = attr.keys()
        x = np.empty((len(keys),2),dtype=int)
        for i,k in enumerate(keys):
            x[i,0]=k[0] ; x[i,1]=k[-1]

        x = x[x[:,0].argsort()]
        setattr(self,'sorted_'+attr_name+'_keys',x)

        #tf = perf_counter() - t0
        #ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return

    def keysTotype(self,attr_name):
        """Group topology keys by their type (dictionary value).

        Parameters
        ----------
        attr_name : str
            Name of the topology dictionary attribute (e.g.
            ``"connectivity"``, ``"angles"``).

        Returns
        -------
        dict
            Mapping from unique type values to an array of index
            tuples that carry that type.
        """
        dictionary = getattr(self,attr_name)
        if type(dictionary) is not dict:
            raise TypeError('This function is for working with dictionaries')
        types = self.unique_values(dictionary.values())
        temp_ids = {i:[] for i in types}
        for k,v in dictionary.items():
            temp_ids[v].append(np.array(k))
        ids = {v : np.array(temp_ids[v]) for v in types}

        return ids
    @property
    def connectivity_pertype(self):
        """Connectivity keys grouped by bond type."""
        return self.keysTotype('connectivity')
    @property
    def angles_pertype(self):
        """Angle keys grouped by angle type."""
        return self.keysTotype('angles')
    @property
    def dihedrals_pertype(self):
        """Dihedral keys grouped by dihedral type."""
        return self.keysTotype('dihedrals')

    def define_connectivity(self,bond_dists):
        """Infer bonded connectivity from distances and type pairs.

        Parameters
        ----------
        bond_dists : dict
            Mapping from sorted type pairs ``(type_i, type_j)`` to a
            tuple ``(r_min, r_max)`` describing the allowable bond
            distance range for that type pair.

        Notes
        -----
        The method reads coordinates for frame 0, loops over all atom
        pairs, and, whenever the distance lies below the upper cutoff
        ``r_max``, adds a bond to ``self.connectivity`` and updates the
        associated type mapping.
        """
        bond_dists = {tuple(np.sort(k)):v for k,v in bond_dists.items()}
        self.read_file(self.topol_file)
        c = self.get_coords(0)
        at_ids = self.at_ids
        at_types = self.at_types
        connectivity = dict()
        con_ty = dict()
        for i1,at1 in zip(at_ids,at_types):
            for i2,at2 in zip(at_ids,at_types):
                if i1==i2:
                    continue
                tyc = tuple(np.sort([at1,at2]))
                if tyc in bond_dists:
                    c1 = c[i1]
                    c2 = c[i2]
                    rd = c2 -c1
                    d = np.dot(rd,rd)**0.5
                    r = bond_dists[tyc]
                    if d<r[1]:
                        ids = (i1,i2)
                        conn_id,c_type = self.sorted_id_and_type(ids)
                        connectivity[conn_id] = c_type
                        if d>r[0]:
                            con_ty[conn_id] = 1
                        else:
                            con_ty[conn_id] = 2

        self.con_ty = con_ty
        self.connectivity = connectivity
        return

    def map_the_topology(self,mapper):
        self.mass_map = mapper['mass']
        self.charge_map = mapper['charge']
        self.define_connectivity(mapper['bonds'])
        return

    def read_topfile(self,file):
        with open(file,'r') as f:
            lines = f.readlines()
            f.closed
        lookfor = ['atomtypes','bondtypes','angletypes','dihedraltypes', 'nonbond_params'
                   'atoms','bonds','angles','pairs','exclusions']
        nline = dict()
        un_at_types = np.unique(self.at_types)
        nt = un_at_types.shape[0]
        for i,line in enumerate(lines):
            l = line.strip().split('[')[-1].split(']')[0].strip()
            if l in lookfor:
                nline[l] = i

        #finding masses and charges

        mass_map = dict()
        charge_map = dict()
        n = nline['atomtypes']+1
        jt = 0
        for line in lines[n:]:
            if ';' in line:
                continue
            l = line.strip().split()
            k = l[0]
            mass_map[k] = float(l[1])
            charge_map[k] = float(l[2])
            jt+=1
            if jt==nt:
                break

        self.read_itp_file(file,find_mass=mass_map,find_charge=charge_map)
        self.local_to_global_topology()


        self.atom_charge = self.find_with_typemap(charge_map)
        self.atom_mass = self.find_with_typemap(mass_map)
        #connectiviy

        self.ff = self.FFparams()
        for name,jd in zip(['atomtypes','bondtypes','angletypes','dihedraltypes', 'nonbond_params'],[1,2,3,4,2]):
            try:
                n = nline[name]+1
            except KeyError:
                setattr(self.ff,name,dict())
            else:
                attr = dict()
                for line in lines[n:]:
                    if '[' in line or ']' in line:
                        break

                    if ';' in line or 'include' in line:
                        continue
                    l = line.strip().split()
                    if len(l)==0:
                        continue
                    if jd>1:
                        ty = self.sorted_type(l[:jd])
                        value = (' '.join(ty),*l[jd:])
                    else:
                        if len(l) ==7:
                            ty = l[1]
                            value = (l[0],*l[jd:])
                        else:
                            ty=l[0]
                            value = (ty,*l[jd:])
                    if name =='dihedraltypes':
                        if ty not in attr:
                            attr[ty] = []
                        attr[ty].append(value)
                    else:
                        attr[ty] = value
                setattr(self.ff,name,attr)


        return
    def read_topfile_ff(self,file):

        with open(file,'r') as f:
            lines = f.readlines()
            f.closed
        lookfor = ['atomtypes','bondtypes','angletypes','dihedraltypes','nonbond_params','pairtypes']
        nline = dict()

        for i,line in enumerate(lines):
            l = line.strip().split('[')[-1].split(']')[0].strip()
            if l in lookfor or l == 'defaults':
                nline[l] = i

        self.ff = self.FFparams()
        if 'defaults' in nline:
            for line in lines[nline['defaults']+1:]:
                if '[' in line:
                    break
                d = line.split(';')[0].split()
                if d:
                    self.ff.defaults = tuple(d)
                    break
        for name,jd in zip(lookfor,[1,2,3,4,2,2]):
            try:
                n = nline[name]+1
            except KeyError:
                setattr(self.ff,name,dict())
            else:
                attr = dict()
                for line in lines[n:]:
                    if '[' in line or ']' in line:
                        break
                    line = line.split(';')[0]        # keep the data before an inline comment
                    if 'include' in line or '#' in line:
                        continue
                    l = line.strip().split()
                    if len(l)==0:
                        continue
                    if jd>1:
                        ty = self.sorted_type(l[:jd])
                        value = (' '.join(ty),*l[jd:])
                    else:
                        if len(l) ==7:
                            ty = l[1]
                            value = (l[0],*l[jd:])
                        else:
                            ty=l[0]
                            value = (ty,*l[jd:])
                    if name =='dihedraltypes':
                        if ty not in attr:
                            attr[ty] = []
                        attr[ty].append(value)
                    else:
                        attr[ty] = value
                setattr(self.ff,name,attr)
        return


    def find_with_typemap(self,usedmap):
        first_element_type =  type(list(usedmap.values())[0])
        arr = np.empty(self.natoms,dtype = first_element_type)
        for i,ty in enumerate(self.at_types):
            arr[i] = usedmap[ty]
        return arr
    def read_total_conangdih(self,lines,c,sub=1):
        cad = dict()
        if c not in ['connectivity','angles','dihedrals']:
            raise ValueError('c should be one of these {"connectivity","angles","dihedrals"}')
        if c =='connectivity':
            ld = 2
        elif c =='angles':
            ld = 3
        elif c=='dihedrals':
            ld = 4
        for line in lines:
            if ';' in line:
                continue
            l = line.strip().split()[:ld]
            if len(l)==0 or '[' in line or ']' in line:
                break
            ids = tuple(np.array(l,dtype=int)-sub)
            conn_id,c_type = self.sorted_id_and_type(ids)
            cad[conn_id] = c_type
        setattr(self,c,cad)
        return

    def read_gromacs_topology(self):
        #t0 = perf_counter()

        if ass.iterable(self.connectivity_file):
            for cf in self.connectivity_file:
                if '.itp' in cf:
                    self.read_itp_file(cf)
                else:
                    raise NotImplementedError('Non itp files are not implemented for lists. You can give a top file')
            self.local_to_global_topology()
            for cf in self.connectivity_file:       # force-field info of every itp, not only the last
                try:
                    self.make_ff_from_itp(cf)
                except (ValueError, KeyError, AssertionError, IndexError) as e:
                    logger.warning(f'no force-field information taken from {cf}: {type(e).__name__} {e}')
        elif '.top' == self.connectivity_file[-4:]:
            self.read_topfile(self.connectivity_file)
        else:
            if '.itp' == self.connectivity_file[-4:]:
                cf = self.connectivity_file
                self.read_itp_file(cf)
                self.local_to_global_topology()
                self.make_ff_from_itp(cf)
            else:
                raise NotImplementedError('Non itp files are not yet implemented')


        return

    def assign_molecule_ids_from_itps(self):
        """Molecule ids from the itp atom counts instead of the gro residue numbers.

        GROMACS numbers residues, not molecules: a molecule of several residues has
        several residue numbers, and numbering restarts or wraps (99999) in large
        systems. Walking the atoms in order, a new molecule starts when the atom count
        of its name (from the itps, ``molecule_map``) is reached or the name changes.
        Systems whose residue numbers already are molecule indices get the same grouping.
        Only applied when every name in the gro has an itp.
        """
        counts = {name: len(m['at_ids']) for name, m in self.molecule_map.items()}
        if not set(np.unique(self.mol_names)) <= set(counts):
            if getattr(self, 'loc_id_to_glob', None) is None:
                self.find_locGlob()      # residue numbers mix names and no itp fixes them: raise as before
            return
        mol_ids = np.empty(self.natoms, dtype=int)
        mol, cnt, prev = 0, 0, None
        for i, name in enumerate(self.mol_names):
            if cnt == 0 or cnt == counts[name] or name != prev:
                if prev is not None and cnt != counts[prev]:
                    raise ValueError(f'molecule {mol} ({prev}) has {cnt} atoms in {self.topol_file} '
                                     f'but {counts[prev]} in its itp')
                mol, cnt = mol + 1, 0
            cnt, prev = cnt + 1, name
            mol_ids[i] = mol
        if cnt != counts[prev]:
            raise ValueError(f'molecule {mol} ({prev}) has {cnt} atoms in {self.topol_file} '
                             f'but {counts[prev]} in its itp')
        if not np.array_equal(mol_ids, self.mol_ids):
            logger.info('molecule ids taken from the itp atom counts (they differ from the gro residue numbers)')
        self.mol_ids = mol_ids
        self.find_locGlob()
        return

    def local_to_global_topology(self,):
        if '.gro' == self.topol_file[-4:]:
            self.assign_molecule_ids_from_itps()
        self.connectivity = dict()
        self.angles = dict()
        self.dihedrals = dict()
        self.pairs = dict()
        self.exclusions = dict()
        self.refine_angles = False
        self.refine_dihedrals = False
        if not hasattr(self,'atom_charge'):
            self.atom_charge = np.empty(self.natoms,dtype=float)
        if not hasattr(self,'atom_mass'):
            self.atom_mass = np.empty(self.natoms,dtype=float)
        if not hasattr(self,'atom_code'):
            self.atom_code = np.empty(self.natoms,dtype=object)

        for j in np.unique(self.mol_ids):
            #global_mol_at_ids = self.at_ids[self.mol_ids==j]
            res_nm = np.unique(self.mol_names[self.mol_ids==j])

            assert res_nm.shape ==(1,),'many names for a residue. Check code or topology file'

            res_nm = res_nm[0]
            mol = self.molecule_map[res_nm]

            for i,idm in enumerate(mol['at_ids']):
                id0 = self.loc_id_to_glob[j][i]
                self.atom_charge[id0] = mol['charge'][i]
                self.atom_mass[id0] = mol['mass'][i]
                self.atom_code[id0] = mol['code'][i]
            local_connectivity = self.connectivity_per_resname[res_nm]
            local_angles = self.angles_per_resname[res_nm]
            local_dihedrals = self.dihedrals_per_resname[res_nm]
            local_pairs =  self.pairs_per_resname[res_nm]
            local_exclusions = self.exclusions_per_resname[res_nm]
            for b in local_connectivity:
                id0 = self.loc_id_to_glob[j][b[0]]
                id1 = self.loc_id_to_glob[j][b[1]]
                conn_id,c_type = self.sorted_id_and_type((id0,id1))
                self.connectivity[conn_id] = c_type
            for a in  local_angles:
                id0 = self.loc_id_to_glob[j][a[0]]
                id1 = self.loc_id_to_glob[j][a[1]]
                id2 = self.loc_id_to_glob[j][a[2]]
                a_id,a_t = self.sorted_id_and_type((id0,id1,id2))
                self.angles[a_id] = a_t
            for d in local_dihedrals:
                id0 = self.loc_id_to_glob[j][d[0]]
                id1 = self.loc_id_to_glob[j][d[1]]
                id2 = self.loc_id_to_glob[j][d[2]]
                id3 = self.loc_id_to_glob[j][d[3]]
                d_id,d_t = self.sorted_id_and_type((id0,id1,id2,id3))
                self.dihedrals[d_id] = d_t
            for p in local_pairs:
                id0 = self.loc_id_to_glob[j][p[0]]
                id1 = self.loc_id_to_glob[j][p[1]]
                conn_id,c_type = self.sorted_id_and_type((id0,id1))
                self.pairs[conn_id] = c_type
            for e in local_exclusions:
                id0 = self.loc_id_to_glob[j][e[0]]
                id1 = self.loc_id_to_glob[j][e[1]]
                conn_id,c_type = self.sorted_id_and_type((id0,id1))
                self.exclusions[conn_id] = c_type
        return


    def find_neibs(self):
        '''
        Computes first (bonded) neihbours of a system in dictionary format
        key: atom_id
        value: set of neihbours
        '''
        neibs = dict()
        for k in self.connectivity.keys():
            for i in k: neibs[i] = set() # initializing set of neibs
        for j in self.connectivity.keys():
            neibs[j[0]].add(j[1])
            neibs[j[1]].add(j[0])
        for m in self.at_ids:
            if m not in neibs:
                neibs[m] = set()
        self.neibs = neibs
        return

    def correct_types_from_itp(self):

        at_map = dict()
        done_mole_names = []
        for umi in np.unique(self.mol_ids):
            ids  = np.where(self.mol_ids== umi)[0]
            mol_name = self.mol_names[ids][0]
            if not (mol_name == self.mol_names[ids]).all():
                raise Exception(f'For mol_id {umi} mol_names are different!')

            if mol_name not in done_mole_names:
                done_mole_names.append(mol_name)
                at_map.update( { ty1:ty2 for ty1,ty2 in
                            zip( self.at_types[ids], self.molecule_map[mol_name]['at_types'] ) } )

            self.at_types[ids] = [at_map[ty] for ty in self.at_types[ids]]
        tt = self.at_types
        self.connectivity = { k: tuple(tt[i] for i in k) for k in self.connectivity }
        self.angles = { k: tuple(tt[i] for i in k) for k in self.angles }
        self.dihedrals = { k: tuple(tt[i] for i in k) for k in self.dihedrals }
        self.pairs = { k: tuple(tt[i] for i in k) for k in self.pairs }
        self.exclusions = { k: tuple(tt[i] for i in k) for k in self.exclusions }

        return
    def identify_element(self,ty):
        if ty[1:2].islower():
            return ty[:2]
        else:
            return ty[:1]
    @property
    def attribute_names(self):
        return list(self.__dict__.keys())

    def read_itp_file(self,file,find_mass=dict(),find_charge=dict()):
        t0 = perf_counter()

        with open(file,'r') as f:
            lines = f.readlines()
            f.closed

        # Reading atoms
        jlines = {'atoms':set(),'bonds':set(),'angles':set(),
                  'dihedrals':set(),'moleculetype':set(),'pairs':set(),
                  'exclusions':set(),'atomtypes':set(),'settles':set()}
        for j,line in enumerate(lines):
            for k in jlines:
                if k in line and '[' in line and ']' in line:
                    jlines[k].add(j)

        ma = jlines['atomtypes']
        if len(ma) ==1:
            charge_defaults = dict()
            for line in lines[list(ma)[0]+1:]:

                if ';' in line:continue
                if len(line.split()) ==0: continue
                if '[' in line or ']' in line:
                    break

                l = line.strip().split()
                charge_defaults[l[-6]] = float(l[-4])

        mt = jlines['moleculetype']

        exclusions_map = dict()
        if len(mt) ==1:
            for line in lines[list(mt)[0]+1:]:
                if ';' in line:continue
                if len(line.split()) ==0: continue
                if '[' in line or ']' in line:
                    break

                l = line.strip().split()
                #print(l[0],l[1])
                exclusions_map[l[0]] = int(l[1])
        at_ids = [] ; res_num=[];at_types = [] ;res_name = [] ; cngr =[]
        code = [] ; charge = [] ; mass = []

        atomscode_map = dict()
        jli = list(jlines['atoms'])[0]
        i=0

        for line in lines[jli+1:]:
            l = line.split()
            try:
                int(l[0])
            except:
                pass
            else:
                nl  = len(l)
                #print(l)
                at_ids.append(i) #already int
                res_name.append(l[3])
                t = l[4]
                cngr.append(l[5])
                atomscode_map[l[1]] = i
                code.append(l[1])
                at_types.append(t)
                if nl >6:
                    charge.append( float(l[6]))
                elif len(find_charge)==0:
                    try:
                        chd = charge_defaults
                    except:
                        charge.append( 0.0 )
                    else:
                        charge.append(chd[t])
                else:
                    charge.append(find_charge[l[1]])
                if nl>7:
                    ms= float(l[7])
                else:
                    if len(find_mass)==0:
                        try:
                            ms = maps.elements_mass[self.identify_element(t)]
                        except KeyError:
                            ms = maps.elements_mass[self.identify_element(t[0])]

                    else:
                        ms = find_mass[l[1]]
                mass.append(ms)
                res_num.append(int(l[2]))
                i+=1
            if '[' in line or ']' in line:
                break

        at_ids = np.array(at_ids)
        at_types = np.array(at_types)
        res_num = np.array(res_num)
        res_name = np.array(res_name)
        code = np.array(code)
        charge = np.array(charge)
        mass = np.array(mass)

        cngr = np.array(cngr)
        resnames = np.unique(res_name)
        f = {rn: res_name == rn for rn in res_name}
        molecule_map = {rn : {'at_ids':at_ids[f[rn]],
                              'at_types':at_types[f[rn]],
                              'res_num':res_num[f[rn]],
                              'res_name':res_name[f[rn]],
                              'code':code[f[rn]],
                              'charge':charge[f[rn]],
                              'cngr':cngr[f[rn]],
                              'mass':mass[f[rn]]}
                            for rn in resnames
                            }

        if not hasattr(self,'molecule_map'):
            self.molecule_map = molecule_map
        else:
            self.molecule_map.update(molecule_map)
        if not hasattr(self,'exclusions_map'):
            self.exclusions_map = exclusions_map
        else:
            self.exclusions_map.update(exclusions_map)
        if not hasattr(self,'atomscode_map'):
            self.atomscode_map = atomscode_map
        else:
            self.atomscode_map.update( atomscode_map)

        # [ settles ] (rigid water): kept as written, per residue name of the settled atom
        settles = []
        for jli in jlines['settles']:
            for line in lines[jli+1:]:
                if '[' in line:
                    break
                w = line.split(';')[0].split()
                if w:
                    settles.append(w)
        if settles:
            if not hasattr(self, 'settles_per_resname'):
                self.settles_per_resname = dict()
            self.settles_per_resname[res_name[int(settles[0][0]) - 1]] = settles


        jd = {'bonds':2,'angles':3,'dihedrals':4,'pairs':2,'exclusions':2}
        topol =  {'bonds':[],'angles':[],'dihedrals':[],'pairs':[],'exclusions':[]}


        for key in ['bonds','angles','dihedrals','pairs','exclusions']:
            for jli in jlines[key]:
                ffd = dict()
                for line in lines[jli+1:]:
                    l = line.split()
                    if len(l)<2:
                        continue
                    if key == 'exclusions':
                        # "i j k ...": atom i is excluded from every atom listed after it
                        w = line.split(';')[0].split()
                        try:
                            ids = [int(x) for x in w]
                        except ValueError:
                            pass
                        else:
                            topol[key].extend(np.array([ids[0], x]) for x in ids[1:])
                    else:
                        try:
                            b = np.array(l[:jd[key]],dtype=int)
                        except:
                            pass
                        else:
                            topol[key].append(b)
                    if '[' in line or ']' in line:
                        break


        bonds = np.array(topol['bonds'])

        try:
            bonds[0]
        except IndexError as e:
            logger.warning('Warning: File {:s} probably contains no bonds\n Excepted ValueError : {:}'.format(file,e))

        try:
            sub = bonds.min()
        except:
            sub =1
        self.sub =sub

        bonds -= sub
        angles = np.array(topol['angles']) - sub
        dihedrals = np.array(topol['dihedrals']) - sub
        pairs = np.array(topol['pairs']) - sub
        exclusions = np.array(topol['exclusions']) - sub





        pairs_per_resname = {t:[] for t in resnames }
        exclusions_per_resname = {t:[] for t in resnames }
        connectivity_per_resname = {t:[] for t in resnames }
        angles_per_resname = {t:[] for t in resnames }
        dihedrals_per_resname = {t:[] for t in resnames }

        for b in bonds:
            i0 = np.where(at_ids == b[0])[0][0]
            i1 = np.where(at_ids == b[1])[0][0]
            assert res_name[i0] == res_name[i1], 'Bond {:d} - {:d} is between two different residues'.format(i0,i1)
            res_nm = res_name[i0]
            connectivity_per_resname[res_nm].append(b)

        for a in angles:
            i0 = np.where(at_ids == a[0])[0][0]
            i1 = np.where(at_ids == a[1])[0][0]
            i2 = np.where(at_ids == a[2])[0][0]
            assert res_name[i0] == res_name[i1], 'Angle ids {:d} - {:d} is between two different residues'.format(i0,i1)
            assert res_name[i0] == res_name[i2], 'Angle ids {:d} - {:d} is between two different residues'.format(i0,i2)
            res_nm = res_name[i0]
            angles_per_resname[res_nm].append(a)

        for d in dihedrals:
            i0 = np.where(at_ids == d[0])[0][0]
            i1 = np.where(at_ids == d[1])[0][0]
            i2 = np.where(at_ids == d[2])[0][0]
            i3 = np.where(at_ids == d[2])[0][0]
            assert res_name[i0] == res_name[i1], 'Dihedral ids {:d} - {:d} is between two different residues'.format(i0,i1)
            assert res_name[i0] == res_name[i2], 'Dihedral ids {:d} - {:d} is between two different residues'.format(i0,i2)
            assert res_name[i0] == res_name[i3], 'Dihedral ids {:d} - {:d} is between two different residues'.format(i0,i3)
            res_nm = res_name[i0]
            dihedrals_per_resname[res_nm].append(d)

        for p in pairs:
            i0 = np.where(at_ids == p[0])[0][0]
            i1 = np.where(at_ids == p[1])[0][0]
            assert res_name[i0] == res_name[i1], 'Pair {:d} - {:d} is between two different residues'.format(i0,i1)
            res_nm = res_name[i0]
            pairs_per_resname[res_nm].append(p)
        for e in exclusions:
            i0 = np.where(at_ids == e[0])[0][0]
            i1 = np.where(at_ids == e[1])[0][0]
            assert res_name[i0] == res_name[i1], 'Exclusion {:d} - {:d} is between two different residues'.format(i0,i1)
            res_nm = res_name[i0]
            exclusions_per_resname[res_nm].append(e)

        for c in ['connectivity','angles','dihedrals','pairs','exclusions']:
            name = c+'_per_resname'
            var  = locals()[name]
            if not hasattr(self,name):
                setattr(self,name,var)
            else:
                attr = getattr(self,name)
                #updating
                for t,bad in var.items():

                    attr[t] = bad
                setattr(self,name,attr)
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)  # report total setup cost
        return

    def make_ff_from_itp(self,file):
        if not hasattr(self,'ff'):
            self.ff = self.FFparams()
        with open(file,'r') as f:
            lines = f.readlines()
            f.closed
        nline = dict()
        lookfor = ['atomtypes','atoms','bonds','angles','dihedrals','bondtypes','angletypes','dihedraltypes']
        nline = {k:set() for k in lookfor}
        for j,line in enumerate(lines):
            for k in lookfor:
                if k in line and '[' in line and ']' in line:
                    nline[k].add(j)
        residues = []
        for line in lines[list(nline['atoms'])[0]+1:]:
            line = line.split(';')[0]          # data before an inline comment (CHARMM-GUI '; qtot')
            if '[' in line or ']' in line :
                break
            l = line.strip().split()
            if len(l) == 0 :
                continue
            residues.append(l[3])
        ures = np.unique(residues)
        if len(ures) != 1:
            raise ValueError('Residues in this itp file are not unique')

        jd = {'atomtypes':1,'bondtypes':2,'angletypes':3,'dihedraltypes':4,'bonds':2,'angles':3,'dihedrals':4}
        names = {'atomtypes':'atomtypes','bonds':'bondtypes',
                 'angles':'angletypes','dihedrals':'dihedraltypes',
                 'bondtypes':'bondtypes','angletypes':'angletypes','dihedraltypes':'dihedraltypes'}
        mol_ids = self.mol_ids[self.mol_names==ures[0]]

        for k in ['atomtypes','bondtypes','angletypes','dihedraltypes']:
            attr = dict()
            attr_name = names[k]
            for nlin in list(nline[k]):
                for j,line in enumerate(lines[nlin+1:]):

                    line = line.split(';')[0]   # data before an inline comment
                    if '[' in line or ']' in line : break
                    l = line.strip().split()

                    if len(l) ==0: continue

                    if k =='atomtypes':
                        if not hasattr(self.ff,'atomtypes'):
                            self.ff.atomtypes = dict()
                        aid = self.atomscode_map[l[0]]
                        for res_id in np.unique(mol_ids):
                            a = self.loc_id_to_glob[res_id][aid]
                            ty = self.at_types[a]

                            mass1 = self.atom_mass[a]
                            mass2 = float(l[2]) if len(l) == 7 else float(l[1])
                            assert round(mass1,3) == round(mass2,3),'mass1 = {:4.3f}  while mass2 = {:4.3f}'.format(mass1,mass2)
                            ch = self.atom_charge[a]
                            code = self.atom_code[a]
                            atyc = ty if self.bytype else code
                            val = (atyc,str(mass1),str(ch),*l[-3:])
                            attr[ty] = val
                    elif k in ['bondtypes','angletypes','dihedraltypes']:
                        tys = getattr(self,k.split('types')[0]+'_'+'types')
                        for ty in tys:

                            atyc = ty #if self.bytype else code
                            val = ('  '.join(atyc),*l[jd[k]:])
                            attr[ty] = val

                    else:
                        raise Exception('something wrong with naming. Check your code')
                    ass.update_dict_in_object(self.ff, attr_name, attr)
        for k in ['bonds','angles','dihedrals']:
            attr = dict()
            attr_name = names[k]
            for nlin in list(nline[k]):
                for j,line in enumerate(lines[nlin+1:]):

                    line = line.split(';')[0]   # data before an inline comment
                    if '[' in line or ']' in line : break
                    l = line.strip().split()

                    if len(l) ==0: continue
                    aid =  tuple(int(i)-self.sub for i in l[:jd[k]])
                    for res_id in np.unique(mol_ids):
                        a = tuple(self.loc_id_to_glob[res_id][i] for i in aid)
                        cid,ty = self.sorted_id_and_type(a)
                        code = tuple(self.atom_code[i] for i in cid)
                        atyc = ty if self.bytype else code
                        try:
                            default_val = getattr(self.ff,attr_name)[atyc]
                        except KeyError:
                            default_val = ( 'no default value check your code',)
                        except AttributeError:
                            default_val = ( 'not in {:s} check your code'.format(attr_name),)

                        proposed_val = ('  '.join(atyc),*l[jd[k]:])
                        if len(default_val)>len(proposed_val):
                            val = default_val
                        else:
                            val = proposed_val
                        attr[ty] = val
                    ass.update_dict_in_object(self.ff, attr_name, attr)
        return

    def read_topology(self):
        if '.gro' == self.topol_file[-4:]:
            self.read_gro_topol()  # reads from gro file
            try:
                self.connectivity_file
            except:
                raise NotImplementedError('connectivity_info = {} is not implemented yet'.format(self.connectivity_file))
            else:
                if type(self.connectivity_info) is dict:
                    self.map_the_topology(self.connectivity_info)
                else:
                    self.read_gromacs_topology() # reads your itp files to get the connectivity
            if hasattr(self,'fftop'):
                self.read_topfile_ff(self.fftop)
        elif '.dat' == self.topol_file[-4:]:
            self.read_lammps_topol()
            if hasattr(self ,'fftop'):
                self.read_incfile_ff(self.fftop)

        else:
            raise Exception('file {:s} not implemented'.format(self.topol_file.split('.')[-1]))
        #elif '.mol2' == self.topol_file[-5:]:
            #self.read_mol2_topol()
        return

    def read_lammps_topol(self):
        t0 = perf_counter()
        with open(self.topol_file,'r') as f:
            lines = f.readlines()
            f.closed

        def get_value(lines,valuename,dtype=int):
            for line in lines:
                if valuename in line:
                    return dtype(line.split()[0])

        def get_line_of_header(lines,header):
            for i,line in enumerate(lines):
                if header in line:
                    return i
        values = ['atoms','bonds','angles','dihedrals','impropers',
                  'atom types', 'bond types', 'angle types',
                  'dihedral types','improper types']
        headers = ['Masses','Atoms','Bonds','Angles','Dihedrals']

        numbers = {v:get_value(lines,v) for v in values}

        header_lines = {hl:get_line_of_header(lines,hl) for hl in headers}

        natoms = numbers['atoms']
        mol_ids = np.empty(natoms,dtype=int)
        mol_nms = np.empty(natoms,dtype=object)
        at_tys  = np.empty(natoms,dtype=object)
        at_ids  = np.empty(natoms,dtype=int)
        atom_charge = np.empty(natoms,dtype=float)
        #atom_mass = np.empty(natoms,dtype=float)
        hla = header_lines['Atoms']
        atom_lines = lines[hla+2 : hla+2+natoms]
        ncols = len(atom_lines[0].split())

        self.charge_map = dict()
        for i,line in enumerate(atom_lines):
            l = line.strip().split()
            mol_ids[i] = int(l[1])
            mol_nms[i] = l[1]
            at_tys[i] = l[2]
            at_ids[i] = l[0]
            if ncols==4 or ncols ==7 or ncols==10:
                atom_charge[i] = float(l[3])
                self.charge_map[l[2]] = float(l[3])
        starts_from = at_ids.min()
        at_ids -= starts_from

        sort_ids = at_ids.argsort()
        mol_ids = mol_ids[sort_ids]
        mol_nms = mol_nms[sort_ids]
        at_tys = at_tys[sort_ids]
        at_ids = at_ids[sort_ids]
        atom_charge = atom_charge[sort_ids]

        starts_from = 1
        for i in range(1,natoms):
            if at_ids[i-1]+1 != at_ids[i]:
                raise Exception('There are missing atoms')


        self.mol_ids = mol_ids
        self.mol_names = mol_nms
        self.at_types = at_tys
        self.atom_code = at_tys
        self.at_ids = at_ids
        self.atom_charge = atom_charge

        self.find_locGlob()
        # Measure bonds
        self.connectivity= dict()

        hlb = header_lines['Bonds']
        print(header_lines)
        if hlb is None:
            pass
        else:
            nbonds = numbers['bonds']
            bond_lines = lines[hlb+2:hlb + nbonds+2]
            for  i,line in enumerate(bond_lines):
                b = line.strip().split()
                id0 = int(b[-2]) - starts_from
                id1 = int(b[-1]) - starts_from
                conn_id,c_type =  self.sorted_id_and_type((id0,id1))
                if conn_id in self.connectivity:
                    logger.warning('{} is already in connectivity '.format(conn_id))
                self.connectivity[conn_id] = c_type

        # Measure angles
        self.angles = dict()

        hla = header_lines['Angles']
        if hla is None:
            pass
        else:
            nangles = numbers['angles']
            angle_lines = lines[hla+2:hla + nangles+2]
            for  i,line in enumerate(angle_lines):
                a = line.strip().split()
                id0 = int(a[-3]) - starts_from
                id1 = int(a[-2]) - starts_from
                id2 = int(a[-1]) - starts_from
                a_id,a_type =  self.sorted_id_and_type((id0,id1, id2))
                if a_id in self.angles:
                    logger.warning('{} is already in angles '.format(conn_id))
                self.angles[a_id] = a_type


        # Measure dihedrals
        self.dihedrals = dict()

        hld = header_lines['Dihedrals']
        if hld is None:
            pass
        else:
            ndihedrals = numbers['dihedrals']
            dihedral_lines = lines[hld+2:hld + ndihedrals+2]
            for  i,line in enumerate(dihedral_lines):
                d = line.strip().split()
                id0 = int(d[-4]) - starts_from
                id1 = int(d[-3]) - starts_from
                id2 = int(d[-2]) - starts_from
                id3 = int(d[-1]) - starts_from
                d_id,d_type =  self.sorted_id_and_type((id0, id1, id2, id3))
                if d_id in self.dihedrals:
                    logger.warning('{} is already in dihedrals '.format(conn_id))
                self.dihedrals[d_id] = d_type

        # Measure mass
        self.mass_map = dict()
        hlm = header_lines['Masses']

        for line in lines[hlm+2:+hlm+2+numbers['atom types']]:
            l = line.strip().split()
            self.mass_map[l[0]] = float(l[1])

        self.atom_mass = np.array([self.mass_map[t] for t in self.at_types])
        self.find_locGlob()
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return

    def read_incfile_ff(self, incfile):
        with open(incfile,'r') as f:
            lines = f.readlines()
            f.closed

        import re

        kcal_to_kj = 4.184
        ang_to_nm  = 0.1

        pair = dict()
        bonds = dict()
        angles = dict()
        dihedrals = dict()

        fudgeLJ = 1.0
        fudgeQQ = 1.0

        for lin in lines:
            line = lin.strip('\n')

            print(line)
            # --- special_bonds ---
            if line.startswith("special_bonds"):
                # example: special_bonds lj/coul 0.0 0.0 1.0
                nums = re.findall(r"[-+]?\d*\.\d+|\d+", line)
                if len(nums) == 3:
                    # in GROMACS:
                    # fudgeLJ = 1-2 LJ scaling  (LAMMPS second number)
                    # fudgeQQ = 1-2 Coul scaling (LAMMPS second number)
                    fudgeLJ = float(nums[1])
                    fudgeQQ = float(nums[1])

            # --- pair coefficients ---
            elif line.startswith("pair_coeff"):
                # pair_coeff i j epsilon sigma
                parts = line.split()
                i, j = str(parts[1]), str(parts[2])
                eps_lmp = float(parts[3])       # kcal/mol
                sigma_lmp = float(parts[4])     # Å

                eps_gmx = eps_lmp * kcal_to_kj
                sig_gmx = sigma_lmp * ang_to_nm

                pair[(i,j)] = (sig_gmx, eps_gmx)

            # --- harmonic bonds ---
            elif line.startswith("bond_coeff"):
                # bond_coeff id k r0
                parts = line.split()
                btype = str(parts[1])
                k = float(parts[2]) * kcal_to_kj * 2.0/(ang_to_nm)**2   # LAMMPS uses K*(r-r0)^2 ; GMX uses 1/2*K*(r-r0)^2
                r0 = float(parts[3]) * ang_to_nm
                bonds[btype] = (r0, k)

            # --- angles ---
            elif line.startswith("angle_coeff"):
                # angle_coeff id k theta0
                parts = line.split()
                atype = str(parts[1])
                k = float(parts[2]) * kcal_to_kj * 2.0
                theta = float(parts[3])
                angles[atype] = ( theta, k)

            # --- fourier dihedrals ---
            elif line.startswith("dihedral_coeff"):
                # dihedral_coeff id n c0 phi0 c1 ... (LAMMPS format)
                parts = line.split()
                dtype = str(parts[1])
                # Fourier terms come in triples: k, multiplicity, phase
                # Convert to GROMACS "fourier" periodic form:
                coeffs = []
                rest = parts[3:]  # skip: id style nterms
                # Parse triples
                for k in range(0, 3*int(parts[2]), 3):
                    amp = float(rest[k]) * kcal_to_kj  # convert units
                    mult = int(float(rest[k+1]))
                    phase = int(float(rest[k+2]))
                    if phase not in [ 180, 0]: raise ValueError('phase is not 180 or 0')
                    coeffs.append(( phase, amp, mult))

                dihedrals[dtype] =  coeffs
        self.bond_coeffs = bonds
        self.angle_coeffs = angles
        self.dihedral_coeffs = dihedrals
        self.pair_coeffs = pair
        self.ff = self.FFparams()
        for p, v in  self.pair_coeffs.items():
            if p[0] == p[1]:
                s = f'{p[0]} {p[1]} {self.mass_map[str(p[0])]:6.5f} {self.charge_map[str(p[0])]:6.5f} A {v[0]:6.5f} {v[1]:6.5f}'
                self.ff.atomtypes[p[0]] = tuple(s.split())
            else:
                 s = f'{p[0]} {p[1]} 1 {v[0]:6.5f} {v[1]:6.5f}'
                 self.ff.nonbond_params[p] =  (f'{p[0]} {p[1]}', '1', f'{v[0]:6.5f}', f'{v[1]:6.5f}')
        for b,v in self.bond_coeffs.items():
            s = f'{b} 1 {v[0]:6.5f} {v[1]:6.5f}'
            self.ff.bondtypes[b] =  tuple(s.split())

        for a,v in self.angle_coeffs.items():
            s = f'{a} 1 {v[0]:6.5f} {v[1]:6.5f}'
            self.ff.angletypes[a] =  tuple(s.split())
        for d,v in self.dihedral_coeffs.items():
            if type(v) is list:
                x = [tuple(f'{d} 9 {vv[0]:1d} {vv[1]:6.5f} {vv[2]:1d}'.split()) for vv in v]
            self.ff.dihedraltypes[d] =  x
        return

    def read_gro_topol(self):
        with open(self.topol_file,'r') as f:
            f.readline()
            natoms = int(f.readline().strip())
            #allocate memory
            mol_ids = np.empty(natoms,dtype=int)
            mol_nms = np.empty(natoms,dtype=object)
            at_tys  = np.empty(natoms,dtype=object)
            at_ids  = np.empty(natoms,dtype=int)
            for i in range(natoms):
                line = f.readline()
                mol_ids[i] = int(line[0:5].strip())
                mol_nms[i] = line[5:10].strip()
                at_tys[i] = line[10:15].strip()
                at_ids[i] = i
            f.close()


        self.mol_ids = mol_ids
        self.mol_names = mol_nms
        self.at_types = at_tys
        self.at_ids = at_ids

        try:
            self.find_locGlob()
        except ValueError:
            # residue numbers are not molecules (multi-residue molecules, restarted numbering):
            # assign_molecule_ids_from_itps sets the molecules once the itps are read
            self.loc_id_to_glob = None
            self.glob_id_to_loc = None

        return

    def find_locGlob(self):
        loc_id_to_glob = dict() ; glob_id_to_loc = dict()
        for j in np.unique(self.mol_ids):
            loc_id_to_glob[j] = dict()
            glob_id_to_loc[j] = dict()
            filt = self.mol_ids== j
            res_nm = np.unique(self.mol_names[filt])
            if res_nm.shape !=(1,):
                raise ValueError('many names for a residue, res_id = {:d}'.format(j))
            else:
                res_nm = res_nm[0]
            g_at_id = self.at_ids[filt]

            for i,g in enumerate(g_at_id):
                loc_id = i
                loc_id_to_glob[j][loc_id] = g
                glob_id_to_loc[j][g] = loc_id

        self.loc_id_to_glob = loc_id_to_glob
        self.glob_id_to_loc = glob_id_to_loc
        return
    def find_same_type_atoms(self):


        same_at , same_b, same_a, same_d = set(), set(), set(), set()

        for a1, t1 in self.ff.atomtypes.items():
            for a2, t2 in  self.ff.atomtypes.items():
                if ( t1[1] == t2[1] ) and ( t1[3:] == t2[3:] ):
                    same_at.add( (a1, a2) )
        for a1, t1 in self.ff.bondtypes.items():
            for a2, t2 in  self.ff.bondtypes.items():
                if t1[1:] == t2 [1:] :
                    same_b.add( (a1, a2) )
        for a1, t1 in self.ff.angletypes.items():
            for a2, t2 in  self.ff.angletypes.items():
                if t1[1:] == t2 [1:] :
                    same_a.add( (a1, a2) )
        for a1, t1 in self.ff.dihedraltypes.items():
            for a2, t2 in  self.ff.dihedraltypes.items():
                if t1[1:] == t2 [1:] :
                    same_d.add( (a1, a2) )
        same_types = []

        for i, ti in enumerate(self.ff.atomtypes):
            for j, tj in enumerate(self.ff.atomtypes):
                Tr1 = (ti,tj) in same_at or (tj,ti) in same_at

                if not Tr1: continue

                Tr2 = False
                for bond_pairs in same_b:
                    p1, p2 = bond_pairs
                    if (p1[0], p2[1]) in same_at:

                        Tr2 = True

                Tr3 = False
                for angle_pairs in same_a:
                    p1, p2 = angle_pairs
                    tle =  (p1[0], p2[1]) in same_at
                    tri =  (p1[1], p2[2]) in same_at
                    if tle and tri:
                        Tr3 = True

                Tr4 = False
                for dih_pairs in same_d:
                    p1, p2 = dih_pairs
                    tle =  (p1[0], p2[1]) in same_at
                    trm =  (p1[1], p2[2]) in same_at
                    tri =  (p1[2], p2[3]) in same_at
                    if tle and trm and tri:
                        Tr4 = True

                if Tr1 and Tr2 and Tr3 and Tr4:

                    same_types.append( (ti, tj) )
        groups = []      # list of sets
        lookup = dict()      # maps atom -> group index

        pairs = same_types
        for a, b in pairs:
            if a in lookup and b in lookup:
                # merge groups if different
                if lookup[a] != lookup[b]:
                    ga, gb = lookup[a], lookup[b]
                    groups[ga].update(groups[gb])
                    for x in groups[gb]:
                        lookup[x] = ga
                    groups[gb] = set()  # empty merged bucket
            elif a in lookup:
                groups[lookup[a]].add(b)
                lookup[b] = lookup[a]
            elif b in lookup:
                groups[lookup[b]].add(a)
                lookup[a] = lookup[b]
            else:
                # create new group
                idx = len(groups)
                groups.append({a, b})
                lookup[a] = idx
                lookup[b] = idx

        # filter out empty merged sets
        groups = [sorted(list(g)) for g in groups if len(g) > 0]
        groups.sort()

        return groups

    def change_at_types(self, am,lammps_style=None):

        self.at_types = np.array([am[x] for x in self.at_types ])

        self.atom_code = self.at_types
        self.connectivity = {k:(am[v[0]] , am[v[1]])                   for k,v in self.connectivity.items() }
        self.angles = {k:(am[v[0]] , am[v[1]], am[v[2]])               for k,v in self.angles.items() }
        self.dihedrals = {k:(am[v[0]] , am[v[1]], am[v[2]], am[v[3]])  for k,v in self.dihedrals.items() }

        self.ff.atomtypes  = {am[k] : tuple([f'{am[k]}', *v[1:] ])
                    for k, v in self.ff.atomtypes.items() }

        def find_type( k , kind ):

            if kind == 'bonds':
                if lammps_style is None:
                    ty = (am[k[0]], am[k[1]] )
                else:
                    ty = lammps_style['bonds'][k]


            if kind == 'angles':

                if lammps_style is None:
                    ty = (am[k[0]], am[k[1]], am[k[2]] )
                else:
                    ty = lammps_style['angles'][k]

            if kind == 'dihedrals':

                if lammps_style is None:
                    ty = (am[k[0]], am[k[1]], am[k[2]], am[k[3]] )
                else:
                    ty = lammps_style['dihedrals'][k]
            return ty
        bt = dict()
        for k, v in self.ff.bondtypes.items():
            ty = find_type(k, 'bonds')
            bt[ty] = tuple( [ '  '.join(ty), *v[1:] ] )
        self.ff.bondtypes =  bt

        at = dict()
        for k, v in self.ff.angletypes.items():
            ty = find_type(k, 'angles')
            at[ty] = tuple( [ '  '.join(ty), *v[1:] ] )
        self.ff.angletypes = at

        dt = dict()
        for k,v in self.ff.dihedraltypes.items():
            ty = find_type(k, 'dihedrals')
            if type(v) is list:
                dt[ty] = [tuple([ '  '.join(ty), *vv[1:] ]) for vv in v]
            else:
                dt[ty] = tuple([ '  '.join(ty), *v[1:] ])
        self.ff.dihedraltypes = dt

        self.ff.nonbond_params  = {(am[k[0]], am[k[1]]) : tuple([f'{am[k[0]]}  {am[k[1]]}', *v[1:] ])
                    for k, v in self.ff.nonbond_params.items() }
        return

    @property
    def natoms(self):
        return self.at_ids.shape[0]
    @property
    def ndihedrals(self):
        return len(self.dihedrals)
    @property
    def nbonds(self):
        return len(self.connectivity)
    @property
    def nangles(self):
        return len(self.angles)
    @staticmethod
    def unique_values(iterable):
        try:
            iter(iterable)
        except:
            raise Exception('Give an ass.iterable variable')
        else:
            un = []
            for x in iterable:
                if x not in un:
                    un.append(x)
            return un
    @property
    def atom_types(self):
        return self.unique_values(self.at_types)
    @property
    def bond_types(self):
        return self.unique_values(self.connectivity.values())
    @property
    def angle_types(self):
        return self.unique_values(self.angles.values())
    @property
    def dihedral_types(self):
        return self.unique_values(self.dihedrals.values())


    def sorted_type(self,t):
        if t[0]<=t[-1]:
            t = tuple(t)
        else:
            t = tuple(t[::-1])
        return t
    def sorted_id_and_type(self,a_id):
        t = [self.at_types[i] for i in a_id]
        if t[0]<=t[-1]:
            t = tuple(t)
            a_id = tuple(a_id)
        else:
            t = tuple(t[::-1])
            a_id = tuple(a_id[::-1])
        #if a_id[0]<=a_id[-1]:
       #     a_id = tuple(a_id)
        #else:
        #    a_id = tuple(a_id[::-1])
        return a_id,t

    @property
    def refining_angles_condition(self):
        try:
            a  = self.refine_angles
        except:
            return False
        else:
            return  a
    @property
    def refining_dihedrals_condition(self):
        try:
            a  = self.refine_dihedrals
        except:
            return True
        else:
            return  a
    def find_new_angdihs(self,new):
        angdihs = dict()
        for neib in self.neibs[new[0]]:
            if neib in new:
                continue
            idn = (neib,*new)
            idns,t = self.sorted_id_and_type(idn)
            angdihs[idns] = t
        for neib in self.neibs[new[-1]]:
            if neib in new:
                continue
            idn = (*new,neib)
            idns,t = self.sorted_id_and_type(idn)
            angdihs[idns] = t
        return angdihs

    def find_angles(self):
        '''
        Computes the angles of a system in dictionary format
        key: (atom_id1,atom_id2,atom_id3)
        value: object Angle
        Method:
            We search the neihbours of bonded atoms.
            If another atom is bonded to one of them an angle is formed
        We add in the angle the atoms that participate
        '''
        if not self.refining_angles_condition:
            return

        #t0 = perf_counter()
        self.angles = dict()
        for k in self.connectivity.keys():
            #"left" side angles k[0]
            for neib in self.neibs[k[0]]:
                if neib in k: continue
                ang_id ,ang_type = self.sorted_id_and_type((neib,k[0],k[1]))
                if ang_id[::-1] not in self.angles.keys():
                    self.angles[ang_id] = ang_type
            #"right" side angles k[1]
            for neib in self.neibs[k[1]]:
                if neib in k: continue
                ang_id ,ang_type = self.sorted_id_and_type((k[0],k[1],neib))
                if ang_id[::-1] not in self.angles.keys():
                    self.angles[ang_id] = ang_type
        #tf = perf_counter()-t0
        #ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return

    def find_dihedrals(self):
        '''
        Computes dihedrals of a system based on angles in dictionary
        key: (atom_id1,atom_id2,atom_id3,atom_id4)
        value: object Dihedral
        Method:
            We search the neihbours of atoms at the edjes of Angles.
            If another atom is bonded to one of them a Dihedral is formed is formed
        We add in the angle the atoms that participate
        '''
        if not self.refining_dihedrals_condition:
            return
        #t0 = perf_counter()
        self.dihedrals=dict()
        for k in self.angles.keys():
            #"left" side dihedrals k[0]
            for neib in self.neibs[k[0]]:
                if neib in k: continue
                dih_id,dih_type = self.sorted_id_and_type((neib,k[0],k[1],k[2]))
                if dih_id[::-1] not in self.dihedrals:
                    self.dihedrals[dih_id] = dih_type
            #"right" side dihedrals k[2]
            for neib in self.neibs[k[2]]:
                if neib in k: continue
                dih_id,dih_type = self.sorted_id_and_type((k[0],k[1],k[2],neib))
                if dih_id[::-1] not in self.dihedrals:
                    self.dihedrals[dih_id] = dih_type
        #tf = perf_counter()
        #ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return

    def find_masses(self):

        mass = np.empty(self.natoms,dtype=float)
        for i in range(self.natoms):
            mass[i] = self.mass_map[self.at_types[i]]
        self.atom_mass = mass

        return

    @staticmethod
    def get_equal_from_string(s,v,make=float):
        try:
            x = s.split(v+'=')[-1].split()[0]
        except:
            x = s.split(v+' =')[-1].split()[0]
        return make(x)

    def read_gro_by_frame(self,ofile,frame):
        line = ofile.readline()
        l = line.strip().split()
        if len(l)==0:
            return False
        #first line
        try:
            time = self.get_equal_from_string(line.strip(),'t')
        except:
            logger.warning('Warning: in gro file. There is no time info')
            time = 0
        try:
            step = self.get_equal_from_string(line.strip(),'step',int)
        except:
            step = 0
            logger.warning('Warning: in gro file. There is no step info')
        self.timeframes[frame] = {'time':time,'step':step}
        # second line
        natoms = int(ofile.readline().strip())
        if natoms != self.natoms:
            raise ValueError('This frame has {} atoms instead of {}'.format(natoms,self.natoms))

        #file
        coords = np.empty((natoms,3),dtype=float)
        for i in range(natoms):
            line = ofile.readline()
            l=line[20:44].split()
            coords[i,0] = float(l[0])
            coords[i,1] = float(l[1])
            coords[i,2] = float(l[2])

        box = np.array(ofile.readline().strip().split(),dtype=float)

        self.timeframes[frame]['coords'] = coords
        self.timeframes[frame]['boxsize'] = box
        return True

    def read_trr_by_frame(self,ofile,frame):
        try:
            header,data = ofile.read_frame()
        except EOFError:
            raise EOFError
        except Exception:
            return True
        self.timeframes[frame] = header
        self.timeframes[frame]['boxsize'] = np.diag(data['box']).copy()
        self.timeframes[frame]['coords'] = data['x']
        try:
            self.timeframes[frame]['velocities'] = data['v']
        except:
            pass
        try:
            self.timeframes[frame]['forces'] = data['f']
        except:
            pass
        return True

    def read_lammpstrj_by_frame(self,reader,frame):
        conf = reader.readNextStep()
        if conf is None:
            return False
        if not reader.isSorted(): reader.sort()
        try:
            uxs = conf['x']
        except KeyError:
            uxs = conf['xu']
        try:
            uys = conf['y']
        except KeyError:
            uys = conf['yu']
        try:
            uzs = conf['z']
        except KeyError:
            uzs = conf['zu']
        # allocate
        natoms = uxs.shape[0]
        coords = np.empty((natoms,3))
        coords[:,0] = uxs ; coords[:,1] = uys ; coords[:,2] = uzs
        cbox = conf['box_bounds']
        tricl = cbox[:,2] != 0.0
        if tricl.any():
            raise NotImplementedError('Triclinic boxes are not implemented')
        offset = cbox[:,0]
        boxsize = cbox[:,1]-cbox[:,0]
        coords -= offset
        #make nm
        boxsize/=10
        coords/=10
        try:
            dt = self.kwargs['dt']
        except KeyError:
            dt =1e-6
        self.timeframes[frame] = {'conf':conf,'time':conf['step_no']*dt,'step':conf['step_no'],
                                  'boxsize':boxsize,'coords':coords}
        return True

    def read_from_disk_or_mem(self,ofile,frame):
        def exceptEOF():
            try:
                ret = self.read_by_frame(ofile, frame)
            except EOFError:
                return False
            else:
                return ret

        if self.memory_demanding:
            return exceptEOF()
        elif frame in self.timeframes.keys():
            self.is_the_frame_read =True
            return True
        else:
            try:
                if self.is_the_frame_read:
                    return False
            except AttributeError:
               return exceptEOF()

    def read_lammpstrj_file(self,num_end=int(1e16)):
        t0 = perf_counter()
        with lammpsreader.LammpsTrajReader(self.trajectory_file) as ofile:
            nframes = 0
            while( self.read_lammpstrj_by_frame(ofile, nframes) and nframes<=num_end):
                if self.memory_demanding:
                    del self.timeframes[nframes]
                nframes += 1
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)  # log with frame count
        return

    def read_trr_file(self,num_end=int(1e16)):
        t0 = perf_counter()
        with GroTrrReader(self.trajectory_file) as ofile:
            end = False
            nframes = 0
            while( end == False and nframes<=num_end):
                try:
                    self.read_trr_by_frame(ofile, nframes)
                except EOFError:
                    end = True
                else:
                    if self.memory_demanding:
                        del self.timeframes[nframes]
                    nframes += 1
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return

    def read_gro_file(self,num_end=int(1e16)):
        t0 = perf_counter()
        with open(self.trajectory_file,'r') as ofile:
            nframes =0
            while(self.read_gro_by_frame(ofile,nframes) and nframes<=num_end):

                if self.memory_demanding:
                    del self.timeframes[nframes]
                nframes+=1
            ofile.close()
            tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return

    def read_file(self,trajectory_file=None,num_end=int(1e16)):

        if trajectory_file is None:
            try:
                # just checking if these attributes excist
                self.trajectory_file
                self.trajectory_file_type
                self.read_by_frame
                self.traj_opener
                self.traj_opener_args
            except AttributeError:
                raise Exception('You need to provide a trajectory file to read. The reading is not set')
        else:
            self.setup_reading(trajectory_file)

        if   self.traj_file_type == 'gro':
            self.read_gro_file(num_end)
        elif self.traj_file_type == 'trr':
            self.read_trr_file(num_end)
        elif self.traj_file_type =='lammpstrj':
            self.read_lammpstrj_file(num_end)
        return

    def setup_reading(self,trajectory_file):
        self.trajectory_file = trajectory_file
        if '.gro' == self.trajectory_file[-4:]:
            self.traj_file_type = 'gro'
            self.read_by_frame = self.read_gro_by_frame # function
            self.traj_opener = open
            self.traj_opener_args = (self.trajectory_file,)
        elif '.trr' == self.trajectory_file[-4:]:
            self.traj_file_type ='trr'
            self.read_by_frame =  self.read_trr_by_frame # function
            self.traj_opener = GroTrrReader
            self.traj_opener_args = (self.trajectory_file,)
        elif '.lammpstrj' == self.trajectory_file[-10:]:
            self.traj_file_type ='lammpstrj'
            self.read_by_frame = self.read_lammpstrj_by_frame
            self.traj_opener = lammpsreader.LammpsTrajReader
            self.traj_opener_args = (self.trajectory_file,)
        else:
            raise NotImplementedError('Trajectory file format ".{:s}" is not yet Implemented'.format(trajectory_file.split('.')[-1]))

    def write_gro_file(self,fname=None,whole=False,
                       option='',frames=None,step=None,**kwargs):
        t0 = perf_counter()
        options = ['','transmiddle','translate']
        if option not in options:
            raise ValueError('Available options are : {:s}'.format(', '.join(options)))

        if fname is None:
            fname = 'Analyisis_written.gro'
        with open(fname,'w') as ofile:
            for frame,d in self.timeframes.items():
                if frames is not None:
                    if  frame <frames[0] or frame>frames[1]:
                        continue
                if step is not None:
                    if frame%step  !=0:
                        continue

                if option =='transmiddle':
                    coords = self.translate_particle_in_box_middle(self.get_coords(frame),
                                                          self.get_box(frame))
                elif option=='':
                    coords = self.get_coords(frame)

                elif option=='translate':
                    v = np.array(kwargs['trans'])
                    coords = self.get_coords(frame) + v
                    coords = implement_pbc(coords,d['boxsize'])
                else:
                    raise NotImplementedError('option "{:}" Not implemented'.format(option))
                if whole:
                        coords = self.unwrap_coords(coords, d['boxsize'])

                self.write_gro_by_frame(ofile,
                                        coords, d['boxsize'],
                                        time = d['time'],
                                        step =d['step'])
            ofile.close()
        tf = perf_counter() -t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return

    def write_gro_by_frame(self,ofile,coords,box,name='gro_by_frame',time=0,step=0):
        ofile.write('{:s},  t=   {:4.3f}  step=   {:8.0f} \n'.format(name,time,step))
        ofile.write('{:6d}\n'.format(coords.shape[0]))
        for i in range(coords.shape[0]):
            c = coords[i]
            ofile.write('%5d%-5s%5s%5d%8.3f%8.3f%8.3f\n'\
            % (self.mol_ids[i],self.mol_names[i], self.at_types[i],self.at_ids[i%99999]+1 ,c[0],c[1] ,c[2] ))
        ofile.write('%f  %f  %f\n' % (box[0],box[1],box[2]))
        return

    def renumber_residues(self,start_from=1):
        mol_ids = np.empty(self.natoms,dtype=int)
        counter =start_from
        mol_ids[0] = start_from

        for i in range(1,self.natoms):
            mid0 = self.mol_ids[i-1]
            mid1 = self.mol_ids[i]
            if mid1!=mid0:
                counter+=1
            mol_ids[i] = counter
        self.mol_ids = mol_ids

        return

    def merge_ff(self,obj,add=''):
        a = self.add_tuple
        names = ['atomtypes','bondtypes','angletypes','dihedraltypes','nonbond_params','pairtypes']
        def mod0(t):
            if type(t) is not list:
                t = list(t)
                t[0] = ' '.join([b +add for b in t[0].split(' ')  ])
                return tuple(t)
            else:
                li = []
                for xx in t:
                    x = list(xx)
                    x[0] = ' '.join([b +add for b in x[0].split(' ')  ])
                    li.append(tuple(x))
                return li
        def mod01(t):
            t = list(t)
            t[0] = t[0] + add
            t[1] = t[1] + add
            try:
                float(t[1])
            except:
                t[1] =t[1][:-1]
            return tuple(t)
        for name in names:
            if not hasattr(self.ff, name):
                setattr(self.ff, name, dict())
            ffdata = getattr(self.ff,name)
            medata = getattr(obj.ff,name,dict())
            if name =='atomtypes':
                ffdata.update({k+add:mod01(v) for k,v in medata.items() })
            else:
                ffdata.update({a(k,add):mod0(v) for k,v in medata.items() })
        if getattr(self.ff, 'defaults', None) is None:
            self.ff.defaults = getattr(obj.ff, 'defaults', None)
        if hasattr(obj.ff,'posres') and not hasattr(self.ff,'posres'):
            self.ff.posres = list(obj.ff.posres)
        elif hasattr(obj.ff,'posres') and  hasattr(self.ff,'posres'):
            self.ff.posres = list(self.ff.posres) + list(obj.ff.posres)   # posres is a list of dicts
        return
    @staticmethod
    def add_tuple(t,add=''):
        return tuple(y+add for y in list(t))
    def update_topology(self,n,obj,add=''):
        a = self.add_tuple
        self.connectivity.update( {(n+c[0],n+c[1]) : a(t,add) for c,t in obj.connectivity.items()} )
        self.pairs.update( {(n+c[0],n+c[1]):a(t,add) for c,t in obj.pairs.items()} )
        self.exclusions.update( {(n+c[0],n+c[1]):a(t,add) for c,t in obj.exclusions.items()} )
        #self.find_neibs()
        self.neibs.update({n+aid: {n+a for a in neibs} for aid,neibs in obj.neibs.items()} )
        self.angles.update( {(n+c[0],n+c[1],n+c[2]):a(t,add) for c,t in obj.angles.items()} )
        self.dihedrals.update( {(n+c[0],n+c[1],n+c[2],n+c[3]):a(t,add) for c,t in obj.dihedrals.items()} )
        return
    def merge_system(self,obj,add=''):
        n = self.natoms

        self.update_topology(n,obj,add)

        self.at_ids = np.concatenate((self.at_ids,obj.at_ids+self.at_ids.max()))
        self.at_types = np.concatenate((self.at_types,obj.at_types +add))
        self.mol_ids = np.concatenate((self.mol_ids,obj.mol_ids + self.mol_ids.max()))
        self.mol_names = np.concatenate((self.mol_names,obj.mol_names))
        self.atom_mass = np.concatenate((self.atom_mass,obj.atom_mass))
        self.atom_charge = np.concatenate((self.atom_charge,obj.atom_charge))
        self.atom_code = np.concatenate((self.atom_code,obj.atom_code+add))
        for frame in self.timeframes:
            c1 = self.get_coords(frame)
            c2 = obj.get_coords(frame)
            self.timeframes[frame]['coords'] = np.concatenate((c1,c2))

        self.renumber_ids()

        self.renumber_residues()
        self.find_locGlob()

        self.merge_ff(obj,add)

        self.exclusions_map.update(obj.exclusions_map)
        if hasattr(obj, 'settles_per_resname'):
            if not hasattr(self, 'settles_per_resname'):
                self.settles_per_resname = dict()
            self.settles_per_resname.update(obj.settles_per_resname)

        return

    def renumber_ids(self,start_from=0):
        at_ids = np.arange(0,self.natoms,1,dtype=int)
        at_ids+=start_from
        self.at_ids = at_ids
        return


    def remove_atoms_ids(self,ids,reinit=False,filter_topology=True):
        filt = np.logical_not(np.isin(self.at_ids,ids))
        self.filter_system(filt,reinit,filter_topology)
        return

    def remove_atoms(self,crit,frame=0,reinit=True):
        coords = self.get_coords(frame)
        filt = crit(coords)
        filt = np.logical_not(filt)
        self.filter_system(filt,reinit)
        return

    def remove_molecules(self,criterium_function,fargs=tuple(), fkwargs=dict(), frame=0,reinit=False):
        coords = self.get_coords(frame)
        filt = criterium_function(coords, *fargs, **fkwargs)
        res_cut = self.mol_ids[filt]
        filt = ~np.isin(self.mol_ids,res_cut)
        self.filter_system(filt,reinit)
        return

    def filter_topology(self,removed_ids):

        m = self.old_to_new_ids

        for i in removed_ids:
            try:
                del self.neibs[i]
            except KeyError:
                pass

        for c in ass.numpy_keys(self.connectivity):
            if c[0] in removed_ids or c[1] in removed_ids:
                del self.connectivity[tuple(c)]
        for c in ass.numpy_keys(self.pairs):
            if c[0] in removed_ids or c[1] in removed_ids:
                del self.pairs[tuple(c)]
        for c in ass.numpy_keys(self.exclusions):
            if c[0] in removed_ids or c[1] in removed_ids:
                del self.exclusions[tuple(c)]
        for a in ass.numpy_keys(self.angles):
            if a[0] in removed_ids or a[1] in removed_ids or a[2] in removed_ids:
                del self.angles[tuple(a)]
        for d in ass.numpy_keys(self.dihedrals):
            if d[0] in removed_ids or d[1] in removed_ids or d[2] in removed_ids or d[3] in removed_ids:
                del self.dihedrals[tuple(d)]


        self.connectivity = {(m[i[0]],m[i[1]]):t for i,t in self.connectivity.items() }
        self.pairs = {(m[i[0]],m[i[1]]):t for i,t in self.pairs.items() }
        self.exclusions = {(m[i[0]],m[i[1]]):t for i,t in self.exclusions.items() }
        self.find_neibs()
        self.angles = {(m[i[0]],m[i[1]],m[i[2]]):t for i,t in self.angles.items() }
        self.dihedrals = {(m[i[0]],m[i[1]],m[i[2]],m[i[3]]):t for i,t in self.dihedrals.items()}

        return

    def filter_ff(self):
        at = self.atom_types
        bt  = self.bond_types
        angt = self.angle_types
        diht = self.dihedral_types

        tys = [at,bt,angt,diht]
        names = ['atomtypes','bondtypes','angletypes','dihedraltypes']
        for ty,name in zip(tys,names):
            ffdata = getattr(self.ff,name)
            for t in list(ffdata.keys()):
                if t not in ty:
                    del ffdata[t]

        for t in list(self.ff.nonbond_params.keys()):
            if t[0] not in self.at_types or t[1] not in self.at_types:
                del self.ff.nonbond_params[t]
        return
    def filter_system(self,filt,reinit=False,filter_topology=True):

        otn = dict()
        sub = 0

        for j,f in enumerate(filt):
            if not f:
                sub+=1
                otn[j] = None
            else:
                otn[j] = j-sub

        self.old_to_new_ids = otn


        if filter_topology:
            removed_ids = self.at_ids[~filt]
            self.filter_topology(removed_ids)



        self.at_ids = self.at_ids[filt]
        self.at_types = self.at_types[filt]
        self.mol_ids = self.mol_ids[filt]
        self.mol_names = self.mol_names[filt]
        self.atom_mass = self.atom_mass[filt]
        self.atom_charge = self.atom_charge[filt]
        self.atom_code = self.atom_code[filt]
        for frame in self.timeframes:
            self.timeframes[frame]['coords'] = self.get_coords(frame)[filt]

        self.renumber_ids()
        self.renumber_residues()
        self.find_locGlob()
        self.filter_ff()
        if reinit:
            self.topology_initialization(reinit)
        return

    def write_residues(self,res,fname='selected_residues.gro',
                       frames=(0,0),box=None,boxoff=0.4):
        with open(fname,'w') as ofile:
            fres = np.isin(self.mol_ids, res)

            for frame in self.timeframes:
                if frames[0] <= frame <= frames[1]:

                    coords = self.get_coords(frame) [fres]
                    coords -= coords.min(axis=0)
                    at_ids = self.at_ids[fres]
                    ofile.write('Made by write_residues\n')
                    ofile.write('{:6d}\n'.format(coords.shape[0]))
                    for j in range(coords.shape[0]):
                        i = at_ids[j]
                        c = coords[j]
                        ofile.write('%5d%-5s%5s%5d%8.3f%8.3f%8.3f\n'\
                        % (self.mol_ids[i],self.mol_names[i], self.at_types[i]
                           ,self.at_ids[i%100000] ,c[0],c[1] ,c[2] ))
                    if box is None:
                        box = coords.max(axis=0) - coords.min(axis=0) + boxoff
                    ofile.write('%f  %f  %f\n' % (box[0],box[1],box[2]))

            ofile.closed
        return

    def apply_pbc(self):
        for frame in self.timeframes:
            box = self.get_box(frame)
            coords = self.get_coords(frame)
            self.timeframes[frame]['coords'] = implement_pbc(coords,box)
        return

    @property
    def nmolecules(self):
        return np.unique(self.mol_ids).shape[0]

    def find_args_per_residue(self,filt,attr_name):
        args = dict()
        for j in np.unique(self.mol_ids[filt]):
            x = np.array(np.where(self.mol_ids==j)[0],dtype=int)
            args[j] = x
        setattr(self,attr_name,args)
        setattr(self,'N'+attr_name, len(args))
        return



    def multiply_periodic(self,multiplicity,one_molecule=False):
        if len(multiplicity) !=3:
            raise Exception('give the multyplicity in the form (times x, times y, times z)')
        for d,mult in enumerate(multiplicity):
            if mult ==0: continue

            natoms = self.natoms
            nmols = self.nmolecules
            totm = mult+1

            if totm<2:
                raise Exception('multiplicity {} is not valid'.format(multiplicity))
            #new topology
            shape = natoms*totm
            # allocate array
            at_ids = np.empty(shape,dtype=int)
            mol_ids = np.empty(shape,dtype=int)
            at_types = np.empty(shape,dtype=object)
            mol_names = np.empty(shape,dtype=object)
            atom_code = np.empty(shape,dtype=object)
            atom_mass = np.empty(shape,dtype=float)
            atom_charge = np.empty(shape,dtype=float)
            for m in range(0,mult+1):
                na = m*natoms
                self.update_topology(na,self)
                mm = m*nmols if not one_molecule else 0
                for i in range(natoms):
                    idx = i+na
                    at_ids[idx] = idx
                    at_types[idx] =self.at_types[idx%natoms]
                    mol_ids[idx] = self.mol_ids[idx%natoms]+mm
                    mol_names[idx] = self.mol_names[idx%natoms]
                    atom_code[idx] = self.atom_code[idx%natoms]
                    atom_mass[idx] = self.atom_mass[idx%natoms]
                    atom_charge[idx] = self.atom_charge[idx%natoms]
            self.at_ids = at_ids
            self.at_types = at_types
            self.mol_ids = mol_ids
            self.mol_names = mol_names
            self.atom_code = atom_code
            self.atom_mass = atom_mass
            self.atom_charge = atom_charge


            #allocate coords

            for frame in self.timeframes:
                coords = np.empty((shape,3))
                c = self.get_coords(frame)
                box = self.get_box(frame)

                idx = 0
                coords[idx:idx+natoms] = c.copy()
                for j in range(1,mult+1):
                    L = box[d]*j
                    idx=j*natoms
                    coords[idx:idx+natoms] = c.copy()
                    coords[idx:idx+natoms,d]+=L

                self.timeframes[frame]['coords'] = coords
                self.timeframes[frame]['boxsize'][d]*=mult+1

        self.resort_by_molname()
        self.find_locGlob()
        return

    def resort_by_molname(self):
        #first mol first
        names = []
        for name in self.mol_names:
            if name not in names:
                names.append(name)

        #map_ids old to new
        mapids = dict()
        n = 0
        for name in names:
            argsn = np.where(self.mol_names==name)[0]
            for i,j in enumerate(argsn):
                mapids[j] = i  + n
            n = argsn.shape[0]
        for attrname in ['at_types','mol_names','atom_code','atom_mass','atom_charge','mol_ids']:
            attrold = getattr(self,attrname)
            attrnew = np.empty_like(attrold)
            for j,i in mapids.items():
                attrnew[i] = attrold[j]
            setattr(self,attrname,attrnew)

        self.resorting_mapids = mapids
        self.renumber_residues()

        self.connectivity = {(mapids[c[0]],mapids[c[1]]): val for c,val in self.connectivity.items()}
        self.pairs = {(mapids[c[0]],mapids[c[1]]): val for c,val in self.pairs.items()}
        self.exclusions = {(mapids[c[0]],mapids[c[1]]): val for c,val in self.exclusions.items()}
        self.angles = {(mapids[c[0]],mapids[c[1]],mapids[c[2]]): val for c,val in self.angles.items()}
        self.dihedrals = {(mapids[c[0]],mapids[c[1]],mapids[c[2]],mapids[c[3]]): val for c,val in self.dihedrals.items()}
        #print(self.neibs)
        #for j,s in self.neibs.items():
         #   for neib in s:
          #      print(j,neib)
           #     print(mapids[j],mapids[neib])
        #self.neibs = {mapids[j]:{mapids[neib] for neib in s } for j,s in self.neibs.items()}

        for frame in self.timeframes:

            cold = self.get_coords(frame)
            cnew = np.empty_like(cold)

            for j,i in mapids.items():
                cnew[i] = cold[j]
            self.timeframes[frame]['coords'] = cnew

        return

    def get_coords(self,frame):
        return self.timeframes[frame]['coords']

    def get_reference_point(self, frame, method=None):
        if method is None:
            method = self.reference_point_method

        if method == 'origin':
            return np.array([0.0, 0.0, 0.0])
        if method == 'center':
            return self.get_box(frame)/2.0
        elif (type(method) is list or type(method) is tuple) and len(method) ==3  :
            return np.array (method)

        coords = self.get_coords(frame)
        mass = self.atom_mass

        if method in list(self.mol_ids):
            f = method == self.mol_ids
        elif method in list(self.mol_names):
            f = method == self.mol_names
        elif method in list(self.at_ids):
            return coords[method]
        else:
            raise Exception(f'Cannot find reference point via method "{method}"')

        # PBC-aware center of mass: make the molecule whole around an anchor atom
        # with minimum image displacements, then average. Needs no bonds, so it
        # works for split particles. Exact if the molecule is smaller than half
        # the box. Not wrapped: with nojump coords refp follows the molecule.
        box = self.get_box(frame)
        c = coords[f]
        anchor = c[0]
        rel = c - anchor
        rel -= box*np.round(rel/box)  # removes any number of box lengths
        refp = anchor + CM(rel, mass[f])
        return refp


    def get_velocities(self,frame):
        return self.timeframes[frame]['velocities']

    def get_forces(self,frame):
        return self.timeframes[frame]['forces']

    def get_box(self,frame):
        return self.timeframes[frame]['boxsize']

    def get_time(self,frame):
        return self.timeframes[frame]['time']


    def get_whole_coords(self,frame):
        coords = self.get_coords(frame)
        box = self.get_box(frame)
        coords = self.unwrap_coords(coords, box)
        return coords
    @property
    def dihedrals_per_type(self):

        tys = self.dihedral_types
        d = {t:[] for t in tys}
        for k,t in self.dihedrals.items():
            d[t].append(np.array(k))
        for t in tys:
            d[t] = np.array(d[t])
        return d
    @property
    def connectivity_per_type(self):

        tys = self.bond_types
        d = {t:[] for t in tys}
        for k,t in self.connectivity.items():
            d[t].append(np.array(k))
        for t in tys:
            d[t] = np.array(d[t])
        return d
    @property
    def angles_per_type(self):

        tys = self.angle_types
        d = {t:[] for t in tys}
        for k,t in self.angles.items():
            d[t].append(np.array(k))
        for t in tys:
            d[t] = np.array(d[t])
        return d

    def ids_from_topology(self,topol_vector):
        inter = len(topol_vector)
        if inter == 2:
            ids = self.connectivity_per_type
        elif inter == 3:
            ids = self.angles_per_type
        elif inter == 4:
            ids = self.dihedrals_per_type
        else:
            raise Exception('Large topology vectors with size >= {} are not Implemented'.format(inter))
        topol_vector = tuple(topol_vector)

        if topol_vector in ids: tp = topol_vector
        elif topol_vector[::-1] in ids: tp = topol_vector[::-1]
        else:
            raise Exception('{} not in {}'.format(topol_vector,list(ids)))

        arr0 = ids[tp][:,0] ; arr1 = ids[tp][:,-1]

        return arr0,arr1

    def ids_from_keyword(self,keyword,exclude=[]):
        if keyword == 'dihs':
            ids = self.dihedrals_per_type
        if keyword == 'angles':
            ids = self.angles_per_type
        if keyword =='bonds':
            ids = self.connectivity_per_type
        ids1 = np.empty(0,dtype=int)
        ids2 = np.empty(0,dtype=int)
        for k,i in ids.items():
            if k in exclude:
                continue
            ids1 = np.concatenate( (ids1,i[:,0]) )
            ids2 = np.concatenate( (ids2,i[:,-1]) )
        return ids1,ids2


    def ids_from_backbone(self,bonddist, filt=None):
        logger.info('getting vector ids from backbone')
        # Get the ids
        if filt is None:
            ids = self.at_ids
        else:
            ids = self.at_ids[filt]

        # identify if the SAME bond_dist_matrix was calculated before
        same_before = True
        same_before = hasattr(self,'backbone_dist_matrix')
        same_before = hasattr(self,'prev_ids_bdm')
        if same_before:
            same_before = self.prev_ids_bdm.shape == ids.shape
        if same_before:
            same_before = (self.prev_ids_bdm == ids).all()

        # get the matrix
        if same_before:
            bd = self.backbone_dist_matrix
        else:
            bd = self.find_bond_distance_matrix(ids)
            self.backbone_dist_matrix = bd
        # get the bond dist based on input
        if type(bonddist) is not int:
            if bonddist == 'max': # useful for end to end
                bonddist = int( bd.max() ) # int for safety
            elif bonddist =='mean':
                vals = bd[bd > 0]
                if vals.size == 0:
                    raise Exception('Cannot compute bonddist="mean": no entries > 1 in bond-distance matrix')
                bonddist = int( round( float( vals.mean() ) ) )
            else:
                raise Exception('Unkown option {bonddist} for bonddist variable')

        # get the ones with bonddist number of bonds between them
        b1,b2 = np.nonzero(bd == bonddist)
        ids1 = ids[b1]
        ids2 = ids[b2]

        # Remove duplicated pair entries
        u_ids1, u_ids2 = [], []
        seen = set()

        for i1, i2 in zip(ids1, ids2):
            pair = frozenset((i1, i2))
            if pair in seen:
                continue

            seen.add(pair)
            u_ids1.append(i1)
            u_ids2.append(i2)

        ids1 = np.array(u_ids1)
        ids2 = np.array(u_ids2)


        self.prev_ids_bdm = ids.copy()

        return ids1,ids2

    def ids_from_molname(self, mol_name, bonddist='max' ):
        logger.info(f'getting vector ids via mol_name and backbone bonddist option = {bonddist}')
        filt = self.mol_names == mol_name
        ids1, ids2 = self.ids_from_backbone(bonddist , filt)
        return ids1, ids2

    def ids_between_atom_types(self, t1, t2):
        i1 = self.at_ids[self.at_types == t1]
        i2 = self.at_ids[self.at_types == t2]
        ids1 = list(i1)*len(i2)
        n = len(i1)
        ids2 = []
        for j in i2:
            ids2.extend([j]*n)
        ids1, ids2 = np.array(ids1), np.array(ids2)
        filt_not_same = ids1 != ids2
        ids1 = ids1[filt_not_same]
        ids2 = ids2[filt_not_same]
        return ids1, ids2

    def find_vector_ids(self,topol_vector,exclude=[]):
        '''
        Parameters
        ----------
        topol_vector : list of atom types, or int for e.g. 1-2,1-3,1-4 vectors
            Used to find e.g. the segmental vector ids
        exclude : TYPE, optional
            DESCRIPTION. The default is [].

        Returns
        -------
        ids1 : int array of atom ids
        ids2 : int array of atom ids

        '''

        logger.info(f'Finding vector ids: topol_vector passed {topol_vector}')
        t0 = perf_counter()
        ty = type(topol_vector)
        if ty is list or ty is tuple:
            ids1,ids2 = self.ids_from_topology(topol_vector)
        if ty is int:
            ids1,ids2 = self.ids_from_backbone(int(topol_vector) - 1)
        if ty is str:
            if topol_vector in ['dihs','angles','bonds']:
                ids1,ids2 = self.ids_from_keyword(topol_vector,exclude)
            elif topol_vector in self.mol_names:
                ids1,ids2 = self.ids_from_molname(topol_vector)
            else:
                if '-' in topol_vector or ' ' in topol_vector or '_' in topol_vector:

                    if '-' in topol_vector: k ='-'
                    elif '_' in topol_vector: k='_'
                    elif ' ' in topol_vector: k = ' '

                    t1,t2 = tuple(topol_vector.split(k))

                    if t1 in self.at_types and t2 in self.at_types:
                        ids1, ids2 = self.ids_between_atom_types(t1, t2)
                    elif t1 in self.mol_names:
                        if t2 !='max' and t2 !='mean':
                            ids1, ids2 = self.ids_from_molname(t1, int(t2) - 1)
                        else:
                            ids1, ids2 = self.ids_from_molname(t1, t2)
                        #logger.info(f'ids1 = {ids1[0:5]} , ids2 = {ids2[0:5]}')
                    else:
                        raise Exception(f'topol_vec passed {topol_vec} does not correspond to molecule or atom')
                else:
                    raise Exception('could not understand string identifier find topology ids')



        logger.info(f'time to find vector list (number of vectors = {ids1.shape[0]}) --> {perf_counter()-t0:.3e}')
        return ids1,ids2


    def find_bond_distance_matrix(self,ids):
        '''
        takes an array of atom ids and finds how many bonds
        are between each atom id with the rest on the array

        Parameters
        ----------
        ids : numpy array of int

        Returns
        -------
        distmatrix : numpy array shape = (ids.shape[0],ids.shape[0])

        '''

        t0 = perf_counter()
        size = ids.shape[0]
        distmatrix = np.zeros((size,size),dtype=int)
        for j1,i1 in enumerate(ids):
            nbonds = self.bond_distance_id_to_ids(i1,ids)
            distmatrix[j1,:] = nbonds
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return distmatrix

    def bond_distance_id_to_ids(self,i,ids):
        '''
        takes an atom id and find the number of bonds between it
        and the rest of ids.
        If it is not connected the returns a very
        large number

        Parameters
        ----------
        i : int
        ids : array of int

        Returns
        -------
        nbonds : int array of same shape as ids
            number of bonds of atom i and atoms ids

        '''
        chunk = {i}
        n = ids.shape[0]
        nbonds = np.ones(n)*(-1) # array of bond distance of i  to ids (-1) for not bonded
        incr_bonds = 0
        new_neibs = np.array(list(chunk))
        while new_neibs.shape[0]!=0:

            f = np.zeros(ids.shape[0],dtype=bool)
            numba_isin(ids,new_neibs,f)
            nbonds[f] = incr_bonds

            new_set = set()
            for ii in new_neibs:
                for neib in self.neibs[ii]:
                    if neib not in chunk:
                        new_set.add(neib)
                        chunk.add(neib)

            new_neibs = np.array(list(new_set))
            incr_bonds+=1
        return nbonds


    def nbonds_of_ids_from_other_ids(self,ids,args):
        '''
        This function finds the minimum number of bonds
        that each atom id in ids has from args.
        If an id is not connected in any way with any of the args then
        a very large number is return within the nbonds array

        Parameters
        ----------
        ids : int array
        args : int array

        Returns
        -------
        nbonds : int array of shape as ids

        '''
        n = ids.shape[0]
        nbonds = np.ones(n)*10**10

        #old_chunk = set() ;
        new_neibs = args.copy()
        chunk = set(args)
        incr_bonds=0
        #same_set = False
        fnotin_args = np.logical_not(np.isin(ids,args))

        while  new_neibs.shape[0] !=0:

            #f = np.logical_and(np.isin(ids,new_neibs),fnotin_args)
            f = np.zeros(ids.shape[0],dtype=bool)
            numba_isin(ids,new_neibs,f)
            f = np.logical_and(f,fnotin_args)


            nbonds [ f ] = incr_bonds
            new_set = set()
            for ii in new_neibs:
                for neib in self.neibs[ii]:
                    if neib in chunk: continue
                    new_set.add(neib)
                    chunk.add(neib)

            new_neibs = np.array(list(new_set))
            incr_bonds += 1

        return nbonds

    def append_timeframes(self,object2):
        '''
        Used to append one trajectory to another
        !It assumes that time of the second starts at the end of the first
        Parameters
        ----------
        object2 : A second object of the class Analysis

        Returns
        -------
        None.

        '''
        tlast = self.get_time(self.nframes-1)
        nfr = self.nframes
        for i,frame in enumerate(object2.timeframes):
            self.timeframes[nfr+i] = object2.timeframes[frame]
            self.timeframes[nfr+i]['time']+=tlast
        return
    def unwrap_coords(self,coords,box):
        '''
        Do not trust this function. Works only for linear polymers
        Parameters
        ----------
        coords :
        box :

        Returns
        -------
        unc : Unrwap coordinates.

        '''
        unc = coords.copy()
        b2 =  box/2
        k0 = self.sorted_connectivity_keys[:,0]
        k1 = self.sorted_connectivity_keys[:,1]
        n = np.arange(0,k0.shape[0],1,dtype=int)
        dim = np.array([0,1,2],dtype=int)

        unc = unwrap_coords_kernel(unc, k0, k1, b2, n, dim, box)

        return unc

    def unwrap_all(self):
        for k in self.timeframes:
            coords = self.timeframes[k]['coords']
            box =self.timeframes[k]['boxsize']
            self.timeframes[k]['coords'] = self.unwrap_coords(coords, box)
        return


    def box_mean(self):
        t0 = perf_counter()
        box = np.zeros(3)
        args = (box,)
        nframes = self.loop_trajectory('box_mean', args)
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return box/nframes

    def find_EndGroup_args(self,ty = None,serial=True):
        eargs = []
        if serial:
            for j,args in self.chain_args.items():
                 eargs.append(args[0]) ; eargs.append(args[-1])
            eargs = np.array(eargs)
        elif ty is not None:
            eargs = self.at_ids[self.at_types == ty]
        else:
            raise NotImplementedError('give either the type or serial=True if your atom chains are seriarly stored')
        self.EndGroup_args = eargs
        return

    def get_EndGroup_args(self):
        try:
            args = self.EndGroup_args
        except AttributeError as err:
            raise AttributeError('{}\nCall function "find_EndGroup_args" to set this attribute'.format(err))
        else:
            return args
    @staticmethod
    def element_from_type(ty):
        elements = list(maps.elements_mass.keys())
        n = len(ty)
        while ty[:n] not in elements:
            n-=1
            if n==0:
                raise ValueError('cannot find a corresponding element for type {:s}'.format(ty))
        return ty[:n]

    def match_types(self,types1,types2):

        for ctype1,ctype2 in zip(types1,types2):

            if len(ctype1) == 2:
                dictionary = self.ff.bondtypes
            elif len(ctype1) ==3:
                dictionary = self.ff.angletypes
            elif len(ctype1) == 4:
                dictionary = self.ff.dihedraltypes

            val = list(dictionary[ctype2])
            val[0] = '  '.join(ctype1)
            dictionary[ctype1] = tuple(val)
        return


    def element_based_matching(self,types):

        for ctype1 in types:
            eletype1 = tuple(self.element_from_type(c) for c in ctype1)
            if len(ctype1) == 2:
                dictionary = self.ff.bondtypes
            elif len(ctype1) ==3:
                dictionary = self.ff.angletypes
            elif len(ctype1) == 4:
                dictionary = self.ff.dihedraltypes

            for ctype2 in list(dictionary.keys()):
                eletype2 = tuple(self.element_from_type(c) for c in ctype2)
                if eletype1 == eletype2:
                    val = list(dictionary[ctype2])
                    val[0] = '  '.join(ctype1)
                    print('matching type {} to {}'.format(ctype1,ctype2))
                    dictionary[ctype1] = tuple(val)
                    break
        return



    def get_chem_per_molecule(self,mol_id):
        cad = ['connectivity','angles','dihedrals','pairs','exclusions']
        b = {c:[] for c in cad}
        at_ids = self.at_ids[self.mol_ids==mol_id]
        for c in cad:
            data = getattr(self,c)
            if len(data) ==0:
                b[c] = []
                continue
            c_ids = np.array(list(data.keys()))

            f2 = np.isin(c_ids, at_ids)
            f = np.ones(f2.shape[0],dtype=bool)
            for j in range(f2.shape[1]):
                f = np.logical_and(f,f2[:,j])
            cfi = c_ids [ f ]
            b[c] =  [tuple(j for j in cfi[i])  for i in range(cfi.shape[0])]
        return b
    @property
    def molecules(self):
        mols = dict()
        for nm in np.unique(self.mol_names):
            mols[nm] = np.unique(self.mol_ids[nm == self.mol_names]).shape[0]
        return mols

    def write_itp(self,path,Defaults=True,
                  include_pairs=[],include_exclusions=[],
                  extra_itp_lines=dict()):

        mols = self.molecules
        for k in mols:
            try:
                nexcl = self.exclusions_map[k]
            except KeyError:
                print('Exclusions not found for {:s}'.format(k))
                nexcl = 3
            #num = mols[k]
            if path !='':
                fname = '{:s}/{:s}.itp'.format(path,k)
            else:
                fname ='{:s}.itp'.format(k)

            lines = ['; generated by md_pipeline library', '','']
            lines.extend(['','[ moleculetype ]', '; molname      nrexcl'])
            lines.append('{:5s}    {:1d}'.format(k,nexcl))
            lines.extend(['','[ atoms ]',';id atype resnr  resname atname cgnr'])
            s = 1
            mol_id = self.mol_ids[k==self.mol_names][0]
            chem = self.get_chem_per_molecule(mol_id)
            globloc = self.glob_id_to_loc[mol_id]
            #ids_mol = self.at_ids[mol_id==self.mol_ids]
            for j,a in enumerate(self.at_ids[mol_id == self.mol_ids]):
                code = self.atom_code[a]
                ty = self.at_types[a]
                mid = self.mol_ids[a]
                mn = self.mol_names[a]
                ch = self.atom_charge[a]
                ms = self.atom_mass[a]
                line = '{:5d}  {:5s}  {:5d}  {:5s}  {:5s}  {:5d}  {:8.6f}  {:8.6f}'.format(j+s,code,mid,mn,ty,j+s,ch,ms)
                lines.append(line)


            lines.extend(['','[ bonds ]',';ai   aj  func'])
            for c in chem['connectivity']:
                bc =self.connectivity[c]
                try:
                    if bc not in self.ff.bondtypes:
                        bcc = tuple(list(bc)[::-1])
                        func = self.ff.bondtypes[bcc][1]
                    else:
                        func = self.ff.bondtypes[bc][1]
                except IndexError:
                    if Defaults:
                        func = ''
                    else:
                        raise Exception('could not find func for bondtype {:}'.format( bc))
                except KeyError:
                    if Defaults:
                        func = ''
                    else:
                        raise Exception('could not find bondtype {:}'.format( bc))
                i1,i2 = globloc[c[0]], globloc[c[1]]
                lines.append('{:5d}  {:5d}   {:}'.format(i1+s,i2+s,func))


            lines.extend(['','[ angles ]',';ai   aj   ak func'])
            for c in chem['angles']:
                ac = self.angles[c]
                try:
                    if ac not in self.ff.angletypes:
                        acc = tuple(list(ac)[::-1])
                        func = self.ff.angletypes[acc][1]
                    else:
                        func = self.ff.angletypes[ac][1]
                except IndexError:
                    if Defaults:
                        func = ''
                    else:
                        raise Exception('could not find func for angletype {:}'.format( ac))
                except KeyError:
                    if Defaults:
                        func = ''
                    else:
                        raise Exception('could not find angletype {:}'.format( ac))

                i1,i2,i3 = globloc[c[0]], globloc[c[1]], globloc[c[2]]
                lines.append('{:5d}  {:5d}  {:5d}   {:}'.format(i1+s,i2+s,i3+s,func))


            lines.extend(['','[ dihedrals ]','; ai   aj   ak   al  func'])
            for c in chem['dihedrals']:

                dc = self.dihedrals[c]
                try:
                    if dc not in self.ff.dihedraltypes:
                        key = tuple(list(dc)[::-1])
                    else:
                        key = dc
                    if type(self.ff.dihedraltypes[key]) is list:
                        func = self.ff.dihedraltypes[key][0][1]
                    else:
                        func = self.ff.dihedraltypes[key][1]
                except IndexError:
                    if Defaults:
                        func = ''
                    else:
                        raise Exception('could not find func for dihedraltype {:}'.format( dc))
                except KeyError:
                    if Defaults:
                        func = ''
                    else:
                        raise Exception('could not find dihedraltype {:}'.format( dc))

                i1,i2,i3,i4 = globloc[c[0]], globloc[c[1]], globloc[c[2]], globloc[c[3]]
                lines.append('{:5d}  {:5d}  {:5d}  {:5d}    {:}'.format(i1+s,i2+s,i3+s,i4+s,func))
            lines.append('')

            lines.extend(['','[ pairs ]',';ai   aj  func'])
            for c in chem['pairs']:
                func = ''
                i1,i2 = globloc[c[0]], globloc[c[1]]
                lines.append('{:5d}  {:5d}   {:}'.format(i1+s,i2+s,func))



            lines.extend(['','[ exclusions ]',';ai   aj  '])
            for c in chem['exclusions']:
                func = ''
                i1,i2 = globloc[c[0]], globloc[c[1]]
                lines.append('{:5d}  {:5d}   {:}'.format(i1+s,i2+s,func))

            settles = getattr(self, 'settles_per_resname', dict()).get(k)
            if settles:
                lines.extend(['','[ settles ]','; i  funct  doh  dhh'])
                lines.extend('  '.join(w) for w in settles)

            lines.append('')
            for p in include_pairs:
                pairs1,pairs2 = self.find_vector_ids(p)
                lines.extend(['','[ pairs ]','; i  j '])
                for p1,p2 in zip(pairs1,pairs2):
                    lines.append('{:5d}   {:5d}    1'.format(p1+s,p2+s))
            for e in include_exclusions:
                pairs1,pairs2 = self.find_vector_ids(e)
                lines.extend(['','[ exclusions ]','; i  j '])
                for p1,p2 in zip(pairs1,pairs2):
                    lines.append('{:5d}   {:5d}  '.format(p1+s,p2+s))

            if hasattr(self.ff,'posres'):
                data = getattr(self.ff,'posres')

                for d in data:
                    filt = getattr(self,d['by']) == d['val']
                    fmol = self.mol_names == k
                    f = np.logical_and(filt,fmol)
                    if f.any():
                        lines.extend(['','[ position_restraints ]','; i  j '])
                        for atid in self.at_ids[f]:
                            i = self.glob_id_to_loc[mol_id][atid]
                            #r = d['r']
                            kf = d['k']     # not k: k is the molecule name, used below
                            lines.append('{:d}  {:d}   {:8.5f}  {:8.5f}  {:8.5f}'.format(i+s,1,kf,kf,kf))
            if k in extra_itp_lines:
                lines.extend(extra_itp_lines[k])
            with open(fname,'w') as f:
                for line in lines:
                    f.write('{:s}\n'.format(line))
                f.close()
        return

    @property
    def system_name(self):
        name = []
        for m in self.sorted_mol_names:
            j = self.molecules[m]
            name.append(m+'_'+str(j))

        return '-'.join(name)
    @property
    def sorted_mol_names(self):
        sorted_names = []
        for m in self.mol_names:
            if m not in sorted_names:
                sorted_names.append(m)
        return sorted_names
    def write_topfile(self,fname,nbfunc='1',combrule='2', extra_itp_lines=dict(),
                      genpairs='no',defaults=True,includes = [],
                      opls_convection=None,convection=None,include_pairs=[],include_exclusions=[]):
        """Write a .top (force field + includes + [ system ] + [ molecules ]) and one itp per molecule.

        [ defaults ]: opls_convection=True or convection='opls' -> OPLS (comb-rule 3, gen-pairs yes,
        fudge 0.5/0.5); convection='AMBER' or 'full' -> those fudge factors with nbfunc/combrule/genpairs;
        neither given -> the [ defaults ] read with the force field (fftop), or OPLS if none was read
        (the former default).
        """
        ff_defaults = getattr(self.ff, 'defaults', None)
        if opls_convection is None and convection is None and ff_defaults is not None:
            default_line = list(ff_defaults)                    # as read from the .top
        else:
            if opls_convection or convection in (None, 'opls'):
                fudgeLJ='0.5'
                fudgeQQ='0.5'
                combrule='3'
                genpairs='yes'
            elif convection =='AMBER':
                fudgeLJ='0.5'
                fudgeQQ='0.83333'
            elif convection =='full':
                fudgeLJ, fudgeQQ = '1.0', '1.0'
            else:
                raise ValueError(f'convection={convection}: use opls, AMBER or full')
            default_line = [str(nbfunc),str(combrule),str(genpairs),str(fudgeLJ),str(fudgeQQ)]

        if fname[-4:]!='.top': fname += '.top'
        lines = ['; generated by md_pipeline library','','']


        lines.extend(['','','[ defaults ]',
                      '; nbfunc       comb-rule      gen-pairs      fudgeLJ   fudgeQQ'])
        lines.append('            '.join(default_line))


        lines.extend(['','[ atomtypes ]'])
        lines.append('; type   name    mass    charge  ptype   sig     eps')
        def jt(k):
            return '  '.join([str(i) for i in k])

        for k,v in self.ff.atomtypes.items():
            vv = v[-5:]
            lines.append('{:10s} {:5s}  {:9.6f}  {:9.6f}  {:5s}  {:9.6f} {:9.6f}'.format(
                v[0],k,float(vv[0]),float(vv[1]),vv[2],float(vv[3]),float(vv[4])))

        lines.extend(['','[ nonbond_params ]',';  i     j   func    sigma(c12)    epsilon(c6)'])
        for k,v in self.ff.nonbond_params.items():
            lines.append(f'{v[0]:10s} {int(v[1]):3d} {float(v[2]):9.6f} {float(v[3]):9.6f}')

        pairtypes = getattr(self.ff, 'pairtypes', dict())
        if pairtypes:
            lines.extend(['','[ pairtypes ]',';  i     j   func    sigma1-4    epsilon1-4'])
            for k,v in pairtypes.items():
                lines.append(f'{v[0]:10s} ' + '  '.join(str(x) for x in v[1:]))

        lines.extend(['','[ bondtypes ]',';  i     j   func    b0    kb'])
        for k,v in self.ff.bondtypes.items():
            try:
                v[1]
                v[2]
                v[3]
            except IndexError:
                if not defaults:
                    raise Exception('I dont know the force field parameters of bondtype {}'.format(k))
            else:

                lines.append('{:5s}  {:5s}  {:1d}  {:9.6f}  {:9.6f}'.format(*k,int(v[1]),float(v[2]),float(v[3])))
        lines.extend(['','[ angletypes ]','; i    j    k func       th0         cth'])
        for k,v in self.ff.angletypes.items():
            try:
                v[1]
                v[2]
                v[3]
            except IndexError:
                if not defaults:
                    raise Exception('I dont know the force field parameters of angletype {}'.format(k))
            else:
                lines.append('{:5s}  {:5s} {:5s} {:1d}  {:9.6f}  {:9.6f}'.format(*k,int(v[1]),float(v[2]),float(v[3])))

        lines.extend(['','[ dihedraltypes ]','; i   j  k   l'])
        for k,v in self.ff.dihedraltypes.items():
            if type(v) is not list:
                l = '   '.join(v[1:])
                lines.append('{:5s}  {:5s}  {:5s}  {:5s}  {:s}'.format(*k,l))
            else:
                for vv in v:
                    l = '   '.join(vv[1:])
                    lines.append('{:5s}  {:5s}  {:5s}  {:5s}  {:s}'.format(*k,l))
        lines.extend(['','',''])

        for k in includes:
            k1 = k + '.itp' if k[-4:] !='.itp' else k
            lines.append('#include "{:s}"'.format(k1))

        for k in self.molecules:
            lines.append('#include "{:s}.itp"'.format(k))
        if '/' in fname:
            path = '/'.join(fname.split('/')[:-1])
        else:
            path = ''

        self.write_itp(path,Defaults=defaults,
                       include_pairs=include_pairs,
                       include_exclusions=include_exclusions,
                       extra_itp_lines=extra_itp_lines)

        lines.extend(['','',''])


        lines.extend(['','[ system ]',self.system_name])

        lines.extend(['','[ molecules ]',';molecule name number'])
        for k in self.sorted_mol_names:
            v = self.molecules[k]
            lines.append('   '.join([k,str(v)]) )

        with open(fname,'w') as f:
            for line in lines:
                f.write('{:s}\n'.format(line))
            f.close()
        return

    def clean_dihedrals_from_topol_based_on_ff(self):
        nonex = self.nonexisting_types('dihedral')['inff']
        new_dihs = dict()
        for k,v in self.dihedrals.items():
            if v not in nonex:
                new_dihs[k] = v
        self.dihedrals=new_dihs
        return

    def nonexisting_types(self,which):
        listcheck = ['atom','bond','angle' ,'dihedral']
        if which not in listcheck:
            raise ValueError('give one of the following {}'.format(listcheck))

        attr = getattr(self.ff,which+'types')
        data = getattr(self, which+'_types')
        nonex_inff = [k for k in data if k not in attr]
        nonex = [k for k in attr if k not in data]
        re = {'inff': nonex_inff,'intopol':nonex}
        return re

    def write_potential_inc (self,fname, to_kcal =True, to_Angstrom=True,
                             pair_style='lj/cut/coul/long', rcut=10, sp=0.5,
                             bond_style='harmonic', angle_style='harmonic'):
        types_map, btypes_map, atypes_map, dtypes_map = self.get_lammps_types()

        ce = 1/4.178 if to_kcal else 1
        ca = 10.0 if to_Angstrom else 1


        with open(fname, 'w') as f:
            f.write(f'pair_style {pair_style} {rcut:3.2f}\n')
            for a, x in self.ff.atomtypes.items():
                p1 = str( round( float(x[-1]) *ce, 6) )
                p2 = str( round( float(x[-2]) *ca, 6) )
                f.write(f'pair_coeff {types_map[x[0]]} {types_map[x[1]]} {p1} {p2} # {x[0]} {x[1]} \n')
            f.write('pair_modify mix geometric\n')
            f.write('pair_modify tail yes\n')

            f.write('\n')

            f.write(f'special_bonds lj/coul 0.0 0.0 {sp :3.2f}\n')
            f.write('kspace_style pppm 1e-4\n')

            f.write('\n')

            f.write(f'bond_style {bond_style}\n' )
            for a, x in self.ff.bondtypes.items():
                p1 = str( round( float(x[-1]) *ce/ca**2, 6) )
                p2 = str( round( float(x[-2]) *ca, 6) )
                f.write(f'bond_coeff {btypes_map[a]:2d}  {p1:12s} {p2:12s} # {x[0]} \n')

            f.write('\n')

            f.write(f'angle_style {angle_style}\n' )
            for a, x in self.ff.angletypes.items():
                p1 = str( round( float(x[-1]) *ce, 6) )
                p2 = str( round( float(x[-2]), 6) )
                f.write(f'angle_coeff {atypes_map[a]:2d}  {p1:12s} {p2:12s} # {x[0]} \n')

            dih_funcs = np.unique([v[1] for v in self.ff.dihedraltypes.values() ] )
            dih_func_map = {'5': 'opls', '4':'opls', '3':'multi/harmonic'}
            styles_found = ' '.join( np.unique([dih_func_map[x]  for x in dih_funcs ]) )

            f.write('\n')

            f.write(f'dihedral_style hybrid {styles_found}\n' )

            for a, x in self.ff.dihedraltypes.items():

                func = x[1]
                style = dih_func_map[func]
                coe = np.array([float(c) for c in x[2:]])

                if style =='opls' and func =='5':
                    coe *= ce
                    coeffs = ' '.join( [f'{c:4.5f}' for c in coe ])
                elif style =='multi/harmonic':
                    coe *= ce
                    coeffs = ' '.join( [f'{c:4.5f}' for c in coe[ : 5] ])
                    if coe.shape[0] > 5:
                        for c in coe[5: ]:
                            if c != 0.0:
                                raise Exception(f'Dihedral {a} cannot be translated via multi/harmonic style')
                elif style =='opls' and func=='4':

                    p1 = round(float(x[3])*ce*2, 5)
                    mult = int(x[4])
                    ang =  int(float (x[2]) )
                    sn = 1
                    if mult in [2, 4]:
                        sn*=-1
                    if ang == 180:
                        sn*=-1
                    elif ang == 0:
                        pass
                    else:
                        raise Exception(f'Dihedral {a} cannot be translated to oplsa type')
                    coe = np.zeros(4)
                    coe[mult-1] = sn*p1
                    coeffs = ' '.join( [f'{c:4.5f}' for c in coe ])

                f.write(f'dihedral_coeff  {dtypes_map[a]:4d}  {style:15s}  {coeffs:70s} # {x[0]} \n')


            f.closed
            return
    def get_lammps_types(self):
        unty = np.unique(self.at_types)

        types_map = {t: n+1 for n,t in enumerate(unty)}
        btypes_map = {bt:j+1 for j,bt in enumerate(self.ff.bondtypes)}
        atypes_map = {at:j+1 for j,at in enumerate(self.ff.angletypes)}
        dtypes_map = {at:j+1 for j,at in enumerate(self.ff.dihedraltypes)}

        return types_map, btypes_map, atypes_map, dtypes_map

    def write_Lammps_dat(self, fname, frame=0, to_Angstrom=True):
        if to_Angstrom:
            length_scaling = 10
        box = self.get_box(0) * length_scaling # to Angstrom
        coords = self.get_coords(0) * length_scaling # to Angstrom
        ty = self.at_types
        unty = np.unique(self.at_types)
        natoms = len(ty)
        types_map, btypes_map, atypes_map, dtypes_map = self.get_lammps_types()

        mass_map = {t: self.atom_mass[ np.where(self.at_types == t)[0][0] ] for t in unty}

        if natoms != coords.shape[0]:
            raise ValueError('number of atoms and coordinates do not much')

        with open(fname,'w') as f:
            f.write('# generated by md_pipeline library by Nikolaos Patsalidis, units = real \n\n')

            f.write(f'{natoms} atoms\n')
            f.write(f'{self.ff.natomtypes} atom types\n')
            f.write(f'{self.nbonds} bonds\n')
            f.write(f'{self.ff.nbondtypes} bond types\n')
            f.write(f'{self.nangles} angles\n')
            f.write(f'{self.ff.nangletypes} angle types\n')
            f.write(f'{self.ndihedrals} dihedrals\n')
            f.write(f'{self.ff.ndihedraltypes} dihedral types\n')

            #f.write('\n')
            for b,s in zip(box,['x','y','z']):
                f.write('\n{:4.2f} {:4.2f} {:s}lo {:s}hi'.format(0.0,b,s,s) )

            f.write('\n\n\n\nMasses\n\n')
            for t in unty:
                mt=types_map[t]
                mass = mass_map[t]
                f.write('{} {:4.6f}\n'.format(mt,mass) )

            f.write('\n\nAtoms\n\n')
            ch = self.atom_charge
            mol_ids = self.mol_ids

            for iat,(t,c) in enumerate(zip(ty,coords)):
                tmd =types_map[t]
                charge =ch[iat]
                mol_id = mol_ids[iat]
                f.write('{:d}  {:d}  {:d}  {:4.6f}   {:4.6f}   {:4.6f}   {:4.6f}   \n'.format(iat+1,mol_id,tmd,charge,*c)  )

            f.write('\nBonds\n\n')

            for jb, (bid, ty) in enumerate(self.connectivity.items()):
                t = btypes_map[ty]
                f.write(f'{jb+1:d} {t:d} {bid[0] + 1: d} {bid[1]+1: d}\n')

            f.write('\nAngles\n\n')

            for ja, (aid, ty) in enumerate(self.angles.items()):
                t = atypes_map[ty]
                f.write(f'{ja+1:d} {t:d} {aid[0] + 1: d} {aid[1]+1: d} {aid[2]+1: d}\n')

            f.write('\nDihedrals\n\n')

            for jd, (did, ty) in enumerate(self.dihedrals.items()):
                t = dtypes_map[ty]
                f.write(f'{jd+1:d} {t:d} {did[0] + 1: d} {did[1]+1: d} {did[2]+1: d} {did[3]+1: d}\n')

            f.closed
        return
