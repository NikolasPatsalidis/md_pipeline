"""System builders: analytical geometry, adding atoms, reacting/merging systems, rotations.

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
from .topology import *



@jitclass
class Analytical_Functions():
	'''
	This class is used exclusively to add hydrogens on correct locations
	and compute all atom properties like dipole moment vectors (dielectric data)
	Currently works well for PB. It is NOT tested for anything else.
	It needs attention to geometry calculations and should be used
	with the add_atoms class.
	'''

	def __init__(self):
		pass

	@staticmethod
	def Rz(th):
		'''Rotation matrix around z-axis
		Parameters
		th : float, angle in radians
		Returns
		3x3 np.array, rotation matrix'''
		R = np.array([[1, 0 ,0],
			[0, np.cos(th), -np.sin(th)],
			[0, np.sin(th), np.cos(th)]])
		return R

	@staticmethod
	def Ry(th):
		'''Rotation matrix around y-axis
		Parameters
		th : float, angle in radians
		Returns
		3x3 np.array, rotation matrix'''
		R = np.array([[np.cos(th), 0, np.sin(th)] ,
					   [0, 1, 0],
					   [-np.sin(th), 0, np.cos(th)]])
		return R

	@staticmethod
	def Rx(th):
		'''Rotation matrix around x-axis
		Parameters
		th : float, angle in radians
		Returns
		3x3 np.array, rotation matrix'''
		R = np.array([[np.cos(th), -np.sin(th), 0],
					 [np.sin(th), np.cos(th), 0],
					 [0,0,1]])
		return R

	@staticmethod
	def q_mult(q1,q2):
		'''Multiply two quaternions
		Parameters
		q1 : array-like (4,), first quaternion
		q2 : array-like (4,), second quaternion
		Returns
		np.array (4,), resulting quaternion'''
		w1 = q1[0] ; x1 = q1[1] ; y1 = q1[2] ; z1 = q1[3]
		w2 = q2[0] ; x2 = q2[1] ; y2 = q2[2] ; z2 = q2[3]
		w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
		x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
		y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
		z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2
		return np.array((w, x, y, z))

	@staticmethod
	def quaternionConjugate(q):
		'''Compute conjugate of a quaternion
		Parameters
		q : array-like (4,), quaternion
		Returns
		np.array (4,), conjugated quaternion'''
		w = q[0] ; x = q[1] ; y = q[2] ; z = q[3]
		return np.array((w, -x, -y, -z))

	@staticmethod
	def rotate_around_an_axis(axis,r,theta):
		'''Rotate a vector around arbitrary axis using quaternions
		Parameters
		axis : array-like (3,), rotation axis
		r : array-like (3,), vector to rotate
		theta : float, rotation angle in radians
		Returns
		np.array (3,), rotated vector'''
		q1 = (0,r[0],r[1],r[2])
		th2 = 0.5*theta
		c = np.cos(th2)
		s = np.sin(th2)
		q2 = np.array((c,s*axis[0],s*axis[1],s*axis[2]))
		q2c = Analytical_Functions().quaternionConjugate(q2)
		q = Analytical_Functions().q_mult(q1,q2c)
		q3 = Analytical_Functions().q_mult(q2,q)
		return np.array((q3[1],q3[2],q3[3]))

	@staticmethod
	def rotate_to_theta_target(rp,r0,rrel,theta_target):
		'''Rotate rrel to achieve target angle between rp-r0 and r0+rrel
		Parameters
		rp : array-like (3,), reference point
		r0 : array-like (3,), center point
		rrel : array-like (3,), vector to rotate
		theta_target : float, target angle in radians
		Returns
		rrot : array-like (3,), rotated vector
		newth : float, resulting angle'''
		th0 = calc_angle(rp,r0,r0+rrel)
		theta = theta_target - th0
		naxis = np.cross((rp-r0)/norm2(rp-r0),rrel/norm2(rrel))
		rrot = Analytical_Functions().rotate_around_an_axis(naxis, rrel, theta)
		newth = calc_angle(rp,r0,r0+rrot)
		return rrot,newth

	@staticmethod
	def position_hydrogen_analytically_endgroup(bondl,theta,r1,r0,nh=1):
		'''Place hydrogen analytically for endgroup
		Parameters
		bondl : float, bond length
		theta : float, bond angle in radians
		r1 : array-like (3,), coordinate of neighbor atom
		r0 : array-like (3,), coordinate of central atom
		nh : int, number of hydrogens to place (1 or more)
		Returns
		np.array (3,) or array-like, coordinates of added hydrogen(s)'''
		r01 = r1-r0
		ru01 = r01/norm2(r01)
		rp = r0 + bondl*ru01
		dhalf = bondl/np.sqrt(3)
		s = -np.sign(r01)
		rrel = np.array([s[0]*dhalf,s[1]*dhalf,-s[2]*dhalf])
		newth = theta +1
		af = Analytical_Functions()
		while np.abs(newth - theta)>1.e-4:
			rrel,newth = af.rotate_to_theta_target(rp, r0, rrel, theta)
		r2 = r0 + rrel
		if nh == 1:
			return r2
		rn = af.position_hydrogen_analytically(bondl,theta,rp,r0,r2,nh-1)
		return rn

	@staticmethod
	def position_hydrogen_analytically_cis(bondl,theta,r1,r0,r2,nh=1):
		'''Place hydrogen analytically for cis geometry
		Parameters
		bondl : float, bond length
		theta : float, bond angle in radians
		r1 : array-like (3,), left atom
		r0 : array-like (3,), central atom
		r2 : array-like (3,), right atom
		nh : int, number of hydrogens
		Returns
		np.array (3,), coordinates of added hydrogen'''
		r01 = r1-r0
		r02 = r2-r0
		r1 = r0 + bondl*(r01)/norm2(r01)
		r2 = r0 + bondl*(r02)/norm2(r02)
		rm = 0.5*(r1+r2)
		ru2 = r0 - rm ; u2 = ru2/norm2(ru2)
		rn = r0 + bondl*u2
		return rn

	@staticmethod
	def position_hydrogen_analytically(bondl_h,theta,r1,r0,r2,nh=1):
		'''Analytical hydrogen placement for CH2 or CH3
		Parameters
		bondl_h : float, bond length
		theta : float, bond angle in radians
		r1 : array-like (3,), left atom
		r0 : array-like (3,), central atom
		r2 : array-like (3,), right atom
		nh : int, which hydrogen (1 or 2)
		Returns
		rh : array-like (3,), coordinates of added hydrogen'''
		r01 = r1-r0
		r02 = r2-r0
		r1 = r0 + bondl_h*(r01)/norm2(r01)
		r2 = r0 + bondl_h*(r02)/norm2(r02)
		rm = 0.5*(r1+r2)
		ru1 = r2 - r1 ; u1 = ru1/norm2(ru1)
		ru2 = r0 - rm ; u2 = ru2/norm2(ru2)
		u3 = np.cross(u1,u2)
		a = theta/2
		if nh ==1:
			rh = r0 + bondl_h*(np.cos(a)*u2 + np.sin(a)*u3)
		elif nh ==2:
			rh = r0 + bondl_h*(np.cos(a)*u2 - np.sin(a)*u3)
		return rh


class add_atoms():
    '''
    This class is used to add atoms to the system.
    Currently works well to add hydrogens to PB.
    It needs modification to achieve generality.
    '''

    def __init__(self):
        pass

    # Predefined hydrogen mapping for different atom types: [number, bond_length, bond_angle, attachment_indices, type]
    hydrogen_map = {'CD':[1,0.11,116,(1,),'_cis'],
                    'C':[2,0.11,109.47,(1,2),''],
                    'CE':[3,0.109,109.47,(1,2,3),'_endgroup']}

    @staticmethod
    def add_ghost_atoms(self, system2, gconnectivity=dict()):
        '''Add ghost atoms from another system
        Parameters
        self : add_atoms instance
        system2 : system object, source of ghost atoms
        gconnectivity : dict, optional, connectivity for ghost atoms
        Returns
        None'''

        # Copy atom metadata from system2
        for s in ['at_ids','at_types','mol_names','mol_ids']:
            a1 = getattr(system2, s)
            setattr(self, '_'.join(('ghost', s)), a1)

        # Copy coordinates for each timeframe
        for frame in system2.timeframes:
            c1 = system2.timeframes[frame]['coords']
            self.timeframes[frame]['_'.join(('ghost', 'coords'))] = c1

        # Set ghost connectivity and update mass map
        self.ghost_connectivity = gconnectivity
        self.mass_map.update(system2.mass_map)
        return

    @staticmethod
    def append_atoms(self, k='ghost'):
        '''Append ghost atoms to real atoms
        Parameters
        self : add_atoms instance
        k : str, prefix for ghost atoms
        Returns
        None'''

        t0 = perf_counter()  # track total initialization time

        # Concatenate metadata arrays
        for s in ['at_ids','at_types','mol_names','mol_ids']:
            a1 = getattr(self, s)
            a2 = getattr(self, '_'.join([k, s]))
            n12 = np.concatenate((a1, a2))
            setattr(self, s, n12)

        # Concatenate coordinates per frame
        for frame in self.timeframes:
            c1 = self.timeframes[frame]['coords']
            c2 = self.timeframes[frame]['_'.join((k,'coords'))]
            c12 = np.concatenate((c1, c2))
            self.timeframes[frame]['coords'] = c12

        # Update connectivity and reinitialize topology
        self.connectivity.update(self.ghost_connectivity)
        self.topology_initialization()

        # Special initialization for confined systems
        if self.__class__.__name__ == 'Analysis_Confined':
            self.confined_system_initialization()

        # Log elapsed time
        ass.print_time(perf_counter() - t0,
                       inspect.currentframe().f_code.co_name, frame + 1)
        return

    @staticmethod
    def add_ghost_hydrogens(self, types, noise=None, pickleframes=False):
        '''Add ghost hydrogens to system
        Parameters
        self : add_atoms instance
        types : list of atom types for H addition
        noise : optional, coordinate noise
        pickleframes : bool, whether to save frames to pickle
        Returns
        None'''

        t0 = perf_counter()  # full cluster-detection and statistics pass

        # Compute new atom information
        new_finfo = add_atoms.get_new_atoms_info(self, 'h', types)
        self.ghost_atoms_info = new_atoms_info

        # Set connectivity and topology for ghost atoms
        add_atoms.set_ghost_connectivity(self, new_atoms_info)
        add_atoms.assign_ghost_topol(self, new_atoms_info)

        # Set coordinates for all ghost atoms
        add_atoms.set_all_ghost_coords(self, new_atoms_info, noise, pickleframes=pickleframes)

        # Log elapsed time
        tf = perf_counter() - t0
        ass.print_time(tf, inspect.currentframe().f_code.co_name)
        return

    @staticmethod
    def set_ghost_connectivity(self, info):
        '''Set connectivity for ghost atoms
        Parameters
        self : add_atoms instance
        info : dict, atom information
        Returns
        None'''

        gc = dict()
        for j, v in info.items():
            # Store connectivity as (atom_type_index, hydrogen_type)
            gc[(v['bw'], j)] = (self.at_types[v['bw']], v['ty'])
        self.ghost_connectivity = gc
        return


    @staticmethod
    def set_all_ghost_coords(self, info, noise=None, pickleframes=False):
        '''Compute and set coordinates for all ghost atoms
        Parameters
        self : add_atoms instance
        info : dict, atom information
        noise : optional, random noise
        pickleframes : bool, save coordinates to pickle
        Returns
        None'''

        # Serialize atom info for parallel processing
        f, l, th, s, ir1, ir0, ir2 = add_atoms.serialize_info(info)
        run = False

        # Pickle file path for caching
        fpickle = '{:s}_N{:d}_.pickle'.format(self.trajectory_file, self.nframes)
        try:
            with open(fpickle, 'rb') as handle:
                timeframes = pickle.load(handle)
                logger.info('Done: Read from {} '.format(fpickle))
                self.timeframes = timeframes
        except:
            run = True

        if run or pickleframes == False:
            # Loop over frames to calculate ghost coordinates
            for frame in self.timeframes:
                ghost_coords = np.empty((len(info), 3), dtype=float)
                coords = self.get_coords(frame)
                add_atoms.set_ghost_coords_parallel(f, l, th, s, ir1, ir0, ir2,
                                                    coords, ghost_coords)
                self.timeframes[frame]['ghost_coords'] = ghost_coords
                if frame % 1000 == 0:
                    logger.info('Done: setting ghost coords frame {}'.format(frame))

            # Pickle results if required
            if pickleframes:
                logger.info('Done: pickling to {} '.format(fpickle))
                with open(fpickle, 'wb') as handle:
                    try:
                        pickle.dump(self.timeframes, handle, protocol=pickle.HIGHEST_PROTOCOL)
                    except:
                        os.system('rm {}'.format(fpickle))

        return


    @staticmethod
    def serialize_info(info):
        '''Serialize atom info for parallel processing
        Parameters
        info : dict
            Dictionary containing atom information
        Returns
        f : int array, frame type
        l : float array, bond lengths
        th : float array, bond angles
        s : int array, additional sign info
        ir1 : int array, first reference atom index
        ir0 : int array, central atom index
        ir2 : int array, second reference atom index (0 if not present)'''

        n = len(info)
        f = np.empty(n,dtype=int)
        l = np.empty(n,dtype=float)
        th = np.empty(n,dtype=float)
        s = np.empty(n,dtype=int)
        ir1 = np.empty(n,dtype=int)
        ir0 = np.empty(n,dtype=int)
        ir2 = np.zeros(n,dtype=int)  # default 0 for missing third reference

        # Populate arrays from info dict
        for j,(k,v) in enumerate(info.items()):
            f[j] = v['f']
            l[j] = v['l']
            th[j] = v['th']
            s[j] = v['s']
            ir1[j] = v['ir'][0]
            ir0[j] = v['ir'][1]
            if len(v['ir'])==3:
                ir2[j] = v['ir'][2]

        return f,l,th,s,ir1,ir0,ir2

    @staticmethod
    @jit(nopython=True,fastmath=True,parallel=True)
    def set_ghost_coords_parallel(f,l,th,s,ir1,ir0,ir2,
                                  coords,ghost_coords):
        '''Compute ghost atom coordinates in parallel
        Parameters
        f : int array, frame type
        l : float array, bond lengths
        th : float array, angles
        s : int array, sign information
        ir1 : int array, first reference atom index
        ir0 : int array, central atom index
        ir2 : int array, second reference atom index
        coords : float array, coordinates of all atoms in frame
        ghost_coords : float array, output coordinates of ghost atoms
        Returns
        None'''

        N = f.shape[0]
        af = Analytical_Functions()  # instance of analytical functions

        # Loop over each ghost atom in parallel
        for j in prange(N):
            cr1 = coords[ir1[j]]
            cr0 = coords[ir0[j]]
            cr2 = coords[ir2[j]]

            # Determine placement method based on type
            if   f[j] == 1:  # cis placement
                rn = af.position_hydrogen_analytically_cis(l[j],th[j],cr1,cr0,cr2,s[j])
            elif f[j] == 2:  # general CH2 placement
                rn = af.position_hydrogen_analytically(l[j],th[j],cr1,cr0,cr2,s[j])
            elif f[j] == 3:  # endgroup placement
                rn = af.position_hydrogen_analytically_endgroup(l[j],th[j],cr1,cr0,s[j])

            ghost_coords[j] = rn
        return

    @staticmethod
    def set_ghost_coords(self,info):
        '''Compute ghost coordinates for a single frame
        Parameters
        self : add_atoms instance
        info : dict, ghost atom info
        Returns
        None'''

        N = len(info)
        frame = self.current_frame
        ghost_coords = np.empty((N,3),dtype=float)
        coords = self.get_whole_coords(frame)  # get full frame coordinates

        # Loop over all ghost atoms and compute positions
        for j,(k,v) in enumerate(info.items()):
            cr = coords[v['ir']]
            rn = v['func'](v['l'],v['th'],*cr,v['s'])
            ghost_coords[j] = rn

        self.timeframes[frame]['ghost_coords'] = ghost_coords
        return

    @staticmethod
    def assign_ghost_topol(self,info):
        '''Assign topology information for ghost atoms
        Parameters
        self : add_atoms instance
        info : dict, ghost atom information
        Returns
        None'''

        n = len(info)
        gtypes = np.empty(n,dtype=object)
        gmol_names = np.empty(n,dtype=object)
        gat_ids = np.empty(n,dtype=int)
        gmol_ids = np.empty(n,dtype=int)

        # Fill arrays from info dict
        for i,(k,v) in enumerate(info.items()):
            gtypes[i] = v['ty']         # atom type
            gmol_names[i] = v['res_nm'] # residue name
            gmol_ids[i] = v['res']      # residue ID
            gat_ids[i] = k              # atom ID

        # Assign to class variables
        self.ghost_at_types = gtypes
        self.ghost_mol_names = gmol_names
        self.ghost_at_ids = gat_ids
        self.ghost_mol_ids = gmol_ids
        return

    @staticmethod
    def get_new_atoms_info(self,m,types):
        '''Compute information for new atoms to be added
        Parameters
        self : add_atoms instance
        m : str, atom symbol (only 'h' supported)
        types : list of types to add
        Returns
        new_atoms_info : dict
            Contains ir, bond length, angle, sign, type, residue info, placement function, and frame type'''

        if m =='h':
            type_map = add_atoms.hydrogen_map
            self.mass_map.update({m+ty:maps.elements_mass['H'] for ty in types})
        else:
            raise NotImplementedError('Currently the only option is to add hydrogens')

        # Retrieve bond and angle connectivity
        bond_ids = np.array(list(self.connectivity.keys()))
        ang_ids = np.array(list(self.angles.keys()))

        at_types = self.at_types
        residues = self.mol_ids
        res_nms = self.mol_names

        jstart = self.at_types.shape[0]  # starting index for new atoms
        new_atoms_info = dict()
        fu = 'position_hydrogen_analytically'

        # Loop over existing atoms to determine where to add new hydrogens
        for t,ty in enumerate(at_types):
            if ty not in types:
                continue
            tm = type_map[ty]
            i = self.at_ids[t]

            # Determine reference atoms
            try:
                ir = ang_ids[np.where(ang_ids[:,1] == i)][0]
            except IndexError:
                try:
                    ir = bond_ids[np.where(bond_ids[:,0]==i)][0]
                    ir = np.array([ir[1],ir[0]])
                except IndexError:
                    try:
                        ir = bond_ids[np.where(bond_ids[:,1]==i)][0]
                    except IndexError as exc:
                        raise Exception('{}: Could not find bonds for atom {:d}, type = {:s}'.format(exc,i,ty))
            finally:
                func = getattr(Analytical_Functions(),fu+tm[4])

            # Determine frame type based on hydrogen placement
            if tm[4] == '_cis': f = 1
            elif tm[4] =='' : f = 2
            elif tm[4] =='_endgroup': f = 3

            # Add entries for all hydrogens for this atom
            for j in range(tm[0]):
                new_atoms_info[jstart] = {'ir':ir,'l':tm[1],'th':tm[2]*np.pi/180.0,'s':tm[3][j], 'bw': i,
                                         'ty':m+ty,'res':residues[i],'res_nm':res_nms[i],
                                         'func':func,'f':f}
                jstart+=1

        return new_atoms_info


class Distance_Functions():
    '''
    Depending on the confinemnt type one of these functions
    will be called.
    These class functions are used to calculate
    the Distance between coords and a center position (usually particle center of mass is passed)
    '''
    @staticmethod
    def zdir(coords,cref):
        return np.abs(coords[:,2] - cref[2])
    @staticmethod
    def ydir(coords,cref):
        return np.abs(coords[:,1] - cref[1])
    @staticmethod
    def xdir(coords,cref):
        return np.abs(coords[:,0] - cref[0])

    @staticmethod
    def spherical(coords,cref):
        d = np.zeros(coords.shape[0],dtype=float)
        distance_kernel(d,coords,cref)
        #r = coords -cref
        #d = np.sqrt(np.sum(r*r,axis=1))
        return d

    @staticmethod
    def minimum_distance(coords1,coords2,box=None):
        """Distance from every point of coords1 to its nearest point of coords2;
        with box: minimum image (orthorhombic). Without box, coordinates are used as given
        (e.g. when periodic images are already appended)."""
        d1 = np.empty(coords1.shape[0])
        if box is not None:
            smaller_distance_pbc_kernel(d1, np.ascontiguousarray(coords1, dtype=float),
                                        np.ascontiguousarray(coords2, dtype=float), np.asarray(box, dtype=float))
            return d1
        d2 = np.empty(coords2.shape[0])
        smaller_distance_kernel(d1,d2,coords1,coords2)
        return d1

    @staticmethod
    def zcylindrical(coords,cref): #NF removed (self,)#
         r = coords[:,0:2]-cref[0:2] #NF changed c -> cref#
         d = np.sqrt(np.sum(r*r,axis=1))
         return d

class Box_Additions():
    '''
    Depending on the confinement type one of these functions
    will be called. These class functions are used to calculate
    the minimum image distance or box-related vectors.
    '''

    @staticmethod
    def zdir(box):
        '''
        Returns the displacement along z-axis considering box boundaries
        box : array-like
            Box dimensions [Lx,Ly,Lz]

        Returns
        -------
        list of float
            [positive_z, 0, negative_z] displacements along z
        '''
        return [box[2],0,-box[2]]  # +Lz, 0, -Lz

    @staticmethod
    def ydir(box):
        '''
        Returns the displacement along y-axis considering box boundaries
        box : array-like
            Box dimensions [Lx,Ly,Lz]

        Returns
        -------
        list of float
            [positive_y, 0, negative_y] displacements along y
        '''
        return [box[1],0,-box[1]]  # +Ly, 0, -Ly

    @staticmethod
    def xdir(box):
        '''
        Returns the displacement along x-axis considering box boundaries
        box : array-like
            Box dimensions [Lx,Ly,Lz]

        Returns
        -------
        list of float
            [positive_x, 0, negative_x] displacements along x
        '''
        return [box[0],0,-box[0]]  # +Lx, 0, -Lx

    @staticmethod
    def minimum_distance(box):
        '''
        Computes all 27 combinations of box translations for minimum image convention
        box : array-like
            Box dimensions [Lx,Ly,Lz]

        Returns
        -------
        list of ndarray
            List of 27 vectors representing shifts along x,y,z
        '''
        zd = Box_Additions.zdir(box)
        yd = Box_Additions.ydir(box)
        xd = Box_Additions.xdir(box)
        # Cartesian product of shifts along x, y, z
        lst_L = [np.array([x,y,z]) for x in xd for y in yd for z in zd]
        return lst_L

    @staticmethod
    def spherical(box):
        '''
        Computes box displacement vectors for a spherical particle
        box : array-like
            Box dimensions [Lx,Ly,Lz]

        Returns
        -------
        ndarray
            Array of 27 vectors representing shifts along x,y,z
        '''
        zd = Box_Additions.zdir(box)
        yd = Box_Additions.ydir(box)
        xd = Box_Additions.xdir(box)
        # Cartesian product of shifts along x, y, z as numpy array
        lst_L = np.array([np.array([x,y,z]) for x in xd for y in yd for z in zd])
        return lst_L

    @staticmethod
    def zcylindrical(box):
        '''
        Returns displacement along z for cylindrical confinement
        box : array-like
            Box dimensions [Lx,Ly,Lz]

        Returns
        -------
        list of float
            [0] as only z shift is relevant
        '''
        return [0]  # Only z is relevant in cylindrical confinement



class bin_Volume_Functions():
    '''
    Depending on the confinement type one of these functions
    will be called. These class functions are used to calculate
    the volume of each bin when needed (e.g., for density profile calculations).
    '''

    @staticmethod
    def zdir(self,bin_low,bin_up):
        '''
        Compute bin volume for slab along z-axis.
        bin_low : float
            Lower boundary of the bin
        bin_up : float
            Upper boundary of the bin

        Returns
        -------
        float
            Volume of the bin
        '''
        box = self.get_box(self.current_frame)  # Get current simulation box dimensions
        binl = bin_up - bin_low  # Bin width along z
        return  box[0] * box[1] * binl  # Volume = area * height

    @staticmethod
    def ydir(self,bin_low,bin_up):
        '''
        Compute bin volume for slab along y-axis.
        '''
        box = self.get_box(self.current_frame)
        binl = bin_up - bin_low
        return  box[0] * box[2] * binl  # Volume = area * height

    @staticmethod
    def xdir(self,bin_low,bin_up):
        '''
        Compute bin volume for slab along x-axis.
        '''
        box = self.get_box(self.current_frame)
        binl = bin_up - bin_low
        return box[1] * box[2] * binl  # Volume = area * height

    @staticmethod
    def zcylindrical(self,bin_low,bin_up):
        '''
        Compute bin volume for a cylinder along z-axis.
        '''
        box = self.get_box(self.current_frame)
        # Volume of cylindrical shell: π*(R_outer^2 - R_inner^2)*height
        return np.pi * (bin_up**2 - bin_low**2) * box[2]

    @staticmethod
    def spherical(self,bin_low,bin_up):
        '''
        Compute bin volume for spherical shells.
        '''
        # Volume of spherical shell: 4/3 * π * (R_outer^3 - R_inner^3)
        v = 4 * np.pi * (bin_up**3 - bin_low**3) / 3
        return v

class unit_vector_Functions():
    '''
    Depending on the confinement type one of these functions
    will be called. A unit vector for computing bond order is defined.
    '''

    @staticmethod
    def zdir(self, r, c):
        '''
        Unit vectors along z-direction.
        r : ndarray (N,3)
            Atomic positions
        c : ndarray (3,)
            Reference center (unused here)

        Returns
        -------
        uv : ndarray (N,3)
            Unit vectors along z
        '''
        uv = np.zeros((r.shape[0], 3))
        uv[:, 2] = 1  # Set z-component to 1
        return uv

    @staticmethod
    def ydir(self, r, c):
        '''
        Unit vectors along y-direction.
        '''
        uv = np.zeros((r.shape[0], 3))
        uv[:, 1] = 1  # Set y-component to 1
        return uv

    @staticmethod
    def xdir(self, r, c):
        '''
        Unit vectors along x-direction.
        '''
        uv = np.zeros((r.shape[0], 3))
        uv[:, 0] = 1  # Set x-component to 1
        return uv

    @staticmethod
    @jit(nopython=True, fastmath=True, parallel=True)
    def spherical_inner(cperiodic, r, c, box_add):
        '''
        Finds the closest periodic image of a particle for a spherical confinement.
        cperiodic : ndarray (N,3)
            Array to store adjusted particle positions
        r : ndarray (N,3)
            Original particle positions
        c : ndarray (3,)
            Reference center
        box_add : list of ndarray
            List of box translations for minimum image convention
        '''
        for i in prange(cperiodic.shape[0]):
            dist_min = 1e16
            for j, L in enumerate(box_add):
                rr = r[i] - (c + L)
                dist = np.sum(rr * rr)  # Squared distance
                if dist < dist_min:
                    jmin = j
                    dist_min = dist
            cperiodic[i] = c + box_add[jmin]
        return

    @staticmethod
    def spherical(self, r, c):
        '''
        Unit vectors for spherical particle confinement.
        r : ndarray (N,3)
            Atomic positions
        c : ndarray (3,)
            Particle center
        '''
        box = self.get_box(self.current_frame)  # Get box dimensions
        box_add = Box_Additions.spherical(box)  # List of periodic translations
        cperiodic = np.empty(r.shape)
        # Adjust particle positions for minimum image
        unit_vector_Functions.spherical_inner(cperiodic, r, c, box_add)
        uv = r - cperiodic  # Vector from adjusted center
        return uv

    @staticmethod
    def zcylindrical(self, r, c):
        '''
        Unit vectors for cylindrical confinement along z-axis.
        '''
        uv = np.ones((r.shape[0], 3))
        uv[:, 2] = 0  # Remove z-component for cylindrical symmetry
        return uv


class add_sudo_atoms:
    '''
    Adds "sudo" atoms to a system object in 3D space.
    Can place them randomly, uniformly, or with separation constraints.
    '''
    def __init__(self, obj1, num, sigma, frame=0, sep_dist=3.0, decrease_rate=0.9, positions=None,
                 r='no', rd='z', rl=0, rh=0):
        self.obj1 = obj1  # System object to add atoms to
        self.nsudos = num  # Number of sudo atoms
        self.sigma = sigma  # Sigma parameter (unused for placement here)
        self.frame = frame  # Frame index
        self.r = r  # Restriction type for placement
        self.rd = rd  # Restriction direction
        self.rl = rl  # Restriction lower bound
        self.rh = rh  # Restriction upper bound
        self.sep_dist = sep_dist  # Minimum separation distance
        self.decrease_rate = decrease_rate  # Rate to reduce separation if placement fails
        self.grid = self.d3grid()  # Grid for uniform placement

        if positions is None:
            self.find_positions()  # Generate positions automatically
        else:
            self.positions = positions  # Use provided positions
        self.update_topology()  # Merge sudo atoms into system topology
        return

    def d3grid(self):
        '''
        Generate a 3D grid based on the system box and number of atoms.
        Returns
        -------
        grid : ndarray (3,)
            Number of divisions along each box axis
        '''
        boxsort = self.obj1.get_box(self.frame).argsort()[::-1]  # Sort box dimensions descending
        grid = np.array([0, 0, 0])
        i = 0
        while grid.prod() < self.nsudos:  # Ensure grid can fit all atoms
            j = i % 3
            grid[j] += 1
            i += 1
        grid[(j + 1) % 3] += 1
        return grid[boxsort]

    @property
    def position_distances_nonperiodic(self):
        '''
        Compute distances between sudo atoms ignoring periodic boundaries.
        Returns
        -------
        dists : ndarray
            Pairwise distances
        '''
        dists = []
        for i, c1 in enumerate(self.positions):
            c2 = self.positions[i + 1:]
            r = c2 - c1
            d = np.sum(r * r, axis=1) * 0.5  # Squared distance scaled
            dists.extend(d)
        return np.array(dists)

    @property
    def position_distances(self):
        '''
        Compute distances between sudo atoms using minimum image convention.
        Returns
        -------
        dists : ndarray
            Pairwise distances considering periodicity
        '''
        dists = []
        box = self.obj1.get_box(self.frame)
        for i, c1 in enumerate(self.positions):
            c2 = self.positions[i + 1:]
            d = React_two_systems.minimum_image_distance(c2, c1, box)
            dists.extend(d)
        return np.array(dists)

    def find_positions(self):
        '''
        Wrapper function to generate positions with separation constraints.
        '''
        self.separation_positions()
        return

    def random_positions(self):
        '''
        Place sudo atoms randomly within the box.
        '''
        box = self.obj1.get_box(self.frame)
        self.positions = np.random.uniform([0, 0, 0], box, (self.nsudos, 3))
        return

    def separation_positions(self):
        '''
        Place sudo atoms with minimum separation distance and optional restrictions.
        '''
        box = self.obj1.get_box(self.frame)
        sudo_coords = []
        sep_dist = self.sep_dist
        r, rd, rl, rh = self.r, self.rd, self.rl, self.rh
        restricted = True

        if r == 'no':
            restricted = False
        elif r == 'center':
            cr = box / 2
        elif r in self.obj1.at_types or r in self.obj1.mol_names:
            if r in self.obj1.at_types:
                fc = self.obj1.at_types == r
            elif r in self.obj1.mol_names:
                fc = self.obj1.mol_names == r
            c = self.obj1.get_coords(self.frame)[fc]
            am = self.obj1.atom_mass[fc]
            cr = CM(c, am)  # Center of mass
        else:
            raise Exception('r = {:s} is not valid; use center, atom type, or molecule name'.format(r))

        for jadd in range(self.nsudos):
            accepted = False
            jfailed = 0
            while not accepted:
                pos = np.random.uniform([0, 0, 0], box)
                if restricted:
                    rc = pos - cr
                    if rd == 'x' and rl <= rc[0] <= rh: continue
                    if rd == 'y' and rl <= rc[1] <= rh: continue
                    if rd == 'z' and rl <= rc[2] <= rh: continue
                    if rd == 'd':
                        d = np.sum(rc * rc) ** 0.5
                        if rl <= d <= rh: continue
                if len(sudo_coords) == 0:
                    accepted = True
                else:
                    c_comp = np.array(sudo_coords)
                    dists = React_two_systems.minimum_image_distance(c_comp, pos, box)
                    if not (dists > sep_dist).all():
                        jfailed += 1
                    else:
                        accepted = True
                if jfailed >= 30:
                    jfailed = 0
                    print('Separation {:4.3f} too big for sudo atom {:d}. Reducing to {:4.3f}'.format(
                        sep_dist, jadd, sep_dist * self.decrease_rate))
                    sep_dist *= self.decrease_rate

            sudo_coords.append(pos)

        print(sudo_coords)
        self.positions = np.array(sudo_coords)
        return

    def uniform_positions(self):
        '''
        Place sudo atoms uniformly on a grid inside the box.
        '''
        box = self.obj1.get_box(self.frame)
        dx, dy, dz = box / self.grid
        gx, gy, gz = int(self.grid[0]), int(self.grid[1]), int(self.grid[2])
        positions = []
        num = 0
        for i in range(gx):
            x = (i + 1) * dx / 2
            for j in range(gy):
                y = (j + 1) * dy / 2
                for k in range(gz):
                    if num >= self.nsudos:
                        break
                    z = (k + 1) * dz / 2
                    positions.append(np.array([x, y, z]))
                    num += 1
        self.positions = np.array(positions)
        return

    def update_topology(self):
        '''
        Merge sudo atoms into the system topology as a new Topology object.
        '''
        box = self.obj1.get_box(self.frame)
        timeframes = {0: {'coords': self.positions, 'boxsize': box, 'time': 0, 'step': 0}}
        natoms = self.positions.shape[0]
        ty = 'SUDO'
        tyff = {ty: (ty, '10000.000', '0.0', 'A', '0.01', '1E-06')}  # Force field info
        obj2 = Topology(natoms, at_types=ty, atom_code=ty, timeframes=timeframes, atomtypes=tyff)
        self.obj2 = obj2
        self.obj1.merge_system(self.obj2)  # Merge into original system
        return




class React_two_systems:
    """Reactive merging workflow for two molecular systems.

    This class encapsulates the full protocol used to:

    1. Select and break one bond in each input topology.
    2. Remove the trailing fragments to create reactive radicals.
    3. Optimally place the second system relative to the first via
       a global optimization on a pseudo–energy surface that
       penalizes both bond stretching and steric overlaps.
    4. Merge the two systems, create the new reactive bond and
       reconstruct the resulting angle and dihedral topology.
    5. Refine atomic charges on the reactive atoms so that the
       final merged system remains charge neutral.

    The constructor runs the whole workflow for the currently
    supported method ``"breakBondsMerge"`` and updates ``obj1`` in
    place so that it contains the final merged topology and
    coordinates.

    Parameters
    ----------
    obj1, obj2
        ``Topology`` instances representing the two reacting systems.
        ``obj1`` is used as the reference / primary system and is
        modified in place.
    bb1, bb2
        Bond specifications for the bonds to be broken in ``obj1``
        and ``obj2``. Each can either be a pair of atom indices or a
        pair of atom *types*; in the latter case a random matching
        bond of that type is selected.
    react1, react2 : int, optional
        Orientation flags (0 or 1) that indicate which side of the
        selected bond is kept as the product. ``1`` corresponds to a
        reversed (swapped) bond direction.
    rcut : float, optional
        Cutoff radius used to define the neighbourhood around the
        reaction site during placement of ``obj2``.
    method : {"breakBondsMerge"}, optional
        High–level protocol to execute. Currently only
        ``"breakBondsMerge"`` is implemented.
    frame : int, optional
        Index of the coordinate frame used for the operation.
    seed1, seed2 : int or None, optional
        Random seeds used when sampling candidate bonds in ``obj1``
        and ``obj2`` respectively.
    shape : str, optional
        Geometric selection mode for reactive sites when sampling
        bonds (e.g. ``"flat"`` surface selection).
    morse_bond, morse_overlaps : tuple, optional
        Parameters for the Morse–like attractive term for the
        reaction bond and the repulsive term for overlaps used in the
        placement cost function.
    use_bounds : bool, optional
        Whether to iteratively refine the placement if the resulting
        ``z``–extent stays within the user–defined ``bounds_z``.
    bounds_z : (float, float), optional
        Lower and upper bounds on the mean ``z`` position of the
        placed object used to trigger a secondary refinement.
    maptypes : dict, optional
        Optional mapping from original atom types to new reactive
        atom types that should be used at the reaction centres.
    updown_method : str or None, optional
        Strategy used to alternate between placing reactive sites
        above / below the reference surface when ``shape == "flat"``.
    cite_method : str, optional
        Site–selection method name used when choosing a bond in
        ``obj1`` based on the provided bond type ``bb1``.
    cite_method_kwargs : dict, optional
        Extra keyword arguments passed to the site–selection method.
    iapp : str or None, optional
        Optional suffix used to distinguish newly created reactive
        atom types when updating force–field parameters.
    """

    def __init__(self,obj1,obj2,bb1,bb2,react1=0,react2=0,
                 rcut=3.5,method='breakBondsMerge',
                 frame=0,seed1=None,seed2=None,shape='flat',
                 morse_bond=(100,0.16,2),morse_overlaps=(0.2,5),use_bounds=True,bounds_z=(-1.5,1.5),
                 maptypes=dict(),updown_method=None,cite_method='random',cite_method_kwargs=dict(),
                 iapp=None):
        self.cite_method = cite_method
        for k,v in cite_method_kwargs.items():
            setattr(self,k,v)
        self.obj1 = obj1
        self.obj2 = obj2
        self.seed1 = seed1
        self.seed2 = seed2
        self.react1 = react1
        self.react2 = react2
        self.shape=shape
        self.updown_method = updown_method
        self.bb1 = bb1
        self.bb2 = bb2
        self.set_break_bond_id('1')
        self.set_break_bond_id('2')
        self.rcut = rcut
        self.frame = frame
        self.bond_to_create = (self.break_bondid1[react1],self.break_bondid2[react1])
        self.maptypes = maptypes
        self.morse_bond = morse_bond
        self.morse_overlaps = morse_overlaps
        self.bounds_z = bounds_z
        self.use_bounds = use_bounds
        if method == 'breakBondsMerge':
            # 1) Break the selected bonds and remove the trailing
            #    fragments to form reactive radicals on each system.
            self.break_bonds()

            # Map the original atom ids to the new ids that are
            # consistent with the potentially pruned topologies.
            self.react_id1 = self.obj1.old_to_new_ids[self.bond_to_create[0]]
            self.react_id2 = self.obj2.old_to_new_ids[self.bond_to_create[1]]



            # 2) Optimally place obj2 around the reactive site of
            #    obj1 using a global optimization on the pseudo
            #    energy surface defined in ``cost_overlaps``.
            self.place_obj2()

            natoms1 = self.obj1.natoms
            self.obj2.mol_names[:] = self.obj1.mol_names[0]
            if iapp is None:
                self.obj1.merge_system(self.obj2)
            else:
                self.obj1.merge_system(self.obj2,add=str(iapp))

            # 3) Create the new bond between the two reactive atoms
            #    and reconstruct the resulting angle / dihedral
            #    topology.
            self.reacted_id2 = natoms1 +self.react_id2 #renweing the id
            self.reacted_id1 = self.react_id1
            self.change_type(self.reacted_id1)
            self.change_type(self.reacted_id2)
            conn_id,c_type = self.obj1.sorted_id_and_type((self.reacted_id1,self.reacted_id2))
            self.obj1.connectivity[conn_id] = c_type

            new_angles = self.obj1.find_new_angdihs(conn_id)

            self.obj1.angles.update(new_angles)
            for newa in new_angles:
                new_dihs = self.obj1.find_new_angdihs(newa)
                self.obj1.dihedrals.update(new_dihs)
            # 4) Adjust charges on the reactive atoms and update
            #    force–field parameters to maintain charge neutrality.
            self.refine_charge()


        else:
            raise NotImplementedError('There is no such method as "{:s}"'.format(method))
        return

    def break_bonds(self):
        """Break the selected bonds and remove trailing fragments.

        The method determines the orientation of each bond based on
        ``react1`` and ``react2`` and then calls ``remove_trails`` to
        identify and remove the atoms that belong to the product side
        of the bond. The resulting information about the removed
        fragments (free radicals) is stored in ``radicals1`` and
        ``radicals2``.
        """
        # Remove the product side of each chosen bond and keep the
        # reactive atom that will later form the new bond.
        if self.react1 ==1:
            rbb1 = (self.break_bondid1[1],self.break_bondid1[0])
        else:
            rbb1 = self.break_bondid1
        if self.react2 ==1:

            rbb2 = (self.break_bondid2[1],self.break_bondid2[0])
        else:
            rbb2 = self.break_bondid2
        self.radicals1 = self.remove_trails(self.obj1,*rbb1)
        self.radicals2 = self.remove_trails(self.obj2,*rbb2)
        return
    def refine_charge(self):
        """Redistribute charge on the reactive atoms and update FF.

        The total charge of the merged system is computed and half of
        this value (``tch``) is subtracted from each of the two
        reactive atoms. The corresponding atom type parameters in the
        force field are updated to be consistent with the new atomic
        charges. A small tolerance is enforced on the final total
        charge; if violated an exception is raised.
        """
        id1 = self.reacted_id1
        id2 = self.reacted_id2
        tch = 0.5*self.obj1.total_charge
        ty1 = self.obj1.at_types[id1]
        ty2 = self.obj1.at_types[id2]
        for t,i in zip([ty1,ty2],[id1,id2]):
            newc = self.obj1.atom_charge[i] - tch
            self.obj1.atom_charge[i] = newc
            val = np.array(self.obj1.ff.atomtypes[t])
            val[2] = str(newc)
            self.obj1.ff.atomtypes[t] = tuple(val)
        totc = self.obj1.total_charge
        if abs(totc)>1e-10:
            raise Exception('Total charge is not newtral, total charge = {:.8e}'.format(totc))

        return
    def change_type(self,at_id,iapp=''):
        """Change the atom type of a reactive atom and sync FF terms.

        The atom type and atom code of the selected atom are changed
        either according to the user supplied ``maptypes`` or by
        appending ``'R'`` (and the optional ``iapp`` suffix) to the
        original type. All occurrences of the old atom type in local
        topology dictionaries (bonds, angles, dihedrals) and in the
        force–field parameter tables (bondtypes, angletypes,
        dihedraltypes, atomtypes) are updated accordingly so that
        the new reactive type reuses the same parameters.
        """
        #from copy import copy

        ty = self.obj1.at_types[at_id]
        if ty in self.maptypes:
            newty = self.maptypes[ty]
        else:
            newty = self.obj1.at_types[at_id] +'R' +iapp
        self.obj1.at_types[at_id] = newty
        self.obj1.atom_code[at_id] = newty

        for attr_name in ['connectivity','angles','dihedrals']:
            attr = getattr(self.obj1,attr_name)
            for c in list(attr.keys()):

                if at_id in c:
                    t = [i for i in attr[c]]
                    i = np.where(np.array(t)==ty)[0][0]
                    t[i] = newty
                    logger.debug('changed {} to {}'.format(attr[c],tuple(t)))
                    attr[c] = tuple(t)


        for attr_name in ['bondtypes','angletypes','dihedraltypes']:
            attr = getattr(self.obj1.ff,attr_name)
            for k in list(attr.keys()):
                if ty in k:
                    arr = [i for i in k]
                    i = np.where(np.array(arr)==ty)[0][0]
                    arr[i] = newty
                    ty_new  = tuple(arr)
                    logger.debug('made type {} same as  {}'.format(k,newty))
                    val = list(attr[k])

                    code = '  '.join(ty_new)
                    val[0] = code
                    attr[ty_new] = tuple(val)
                    #del attr[k]
            #setattr(self.obj1.ff,attr_name,attr)
        val = list(self.obj1.ff.atomtypes[ty])
        val[0] = newty
        self.obj1.ff.atomtypes[newty] = tuple(val)
        #self.obj1.filter_ff()
        return

    def set_break_bond_id(self,prefix):
        """Resolve bond specification for ``obj1`` or ``obj2``.

        Depending on ``prefix`` being ``'1'`` or ``'2'`` this method
        interprets ``bb1`` / ``bb2`` as either:

        * a pair of atom types (strings) – a random bond of that type
          is selected via :meth:`find_random_bond_of_type`, or
        * a pair of atom indices (ints) – used directly as the bond
          to break.

        The resolved bond id is stored on the instance as
        ``break_bondid1`` or ``break_bondid2`` respectively.
        """
        obj = getattr(self,'obj'+prefix)
        bb = getattr(self,'bb'+prefix)
        seed = getattr(self,'seed'+prefix)
        react = getattr(self,'react'+prefix)

        if not ( react == 0 or react == 1):
            raise ValueError('react'+prefix +' must be zero or one')

        name = 'break_bondid' + prefix

        if type(bb[0]) is str and type(bb[1]) is str:
            if prefix =='1':
                pm = self.cite_method
            else:
                pm = 'random'
            self.prefix_break_id =prefix
            bond_id  = self.find_random_bond_of_type(obj,bb,seed,react,pm)
            assert bb == obj.connectivity[bond_id],'the bond id {} does not give the specified type {}'.format(bond_id,bb)
            #if react == 1:
                #bond_id = (bond_id[1],bond_id[0])

        elif type(bb[0]) is int and type(bb[1]) is int:
            bond_id = bb
        else:
            raise NotImplementedError('value {} is not understood for {:s}'.format(bb,'bb'+prefix) )
        setattr(self,name,bond_id)
        return

    @staticmethod
    def numb_of_neibs(c,ctot):
        n = [np.sum(np.exp(-(1/0.265)*Distance_Functions.spherical(ctot,c[i]))) for i in range(c.shape[0])]
        return np.array(n)


    def find_random_bond_of_type(self,obj,bb,seed,idr,propmethod=None):
        """Sample a random bond matching the requested bond type.

        Parameters
        ----------
        obj : Topology
            Topology instance to search for candidate bonds.
        bb : tuple
            Pair of atom *types* that identifies the desired bond
            type (e.g. ("C", "H")).
        seed : int or None
            Random seed used to make the selection reproducible.
        idr : int
            Index (0 or 1) used when scoring candidate sites; it
            specifies which atom in the bond is treated as the
            reference.
        propmethod : str or None
            Name of the site–selection strategy ("random",
            "height", "neibs", "height_neibs", "separation_distance",
            "uniform", ...). Each method defines a different
            probability distribution over candidate sites.

        Returns
        -------
        tuple
            A pair of atom indices representing the chosen bond.
        """

        def height(zf):
            za = np.abs(zf)
            zrel = za - za.min()
            m = zrel.max()
            prop = 1-np.exp(-5*m*zrel)
            return prop
        def neibs(cf,c):
            prop = np.exp(-self.numb_of_neibs(cf,c))
            return prop
        def separation(nums):
            sids = self.obj1.at_ids [self.obj1.at_types ==self.separation_type]
            sep = False
            jmax = self.obj1.natoms
            j=0
            set_nums = set(nums)
            box = self.obj1.get_box(0)
            ncites =0
            while (sep==False):
                if len(set_nums) ==0:
                    self.separation_distance*=0.8
                    set_nums = set(nums)
                num = np.random.choice(list(set_nums))

                cre = c[ids[num]]
                c_comp = c[sids]

                dists = self.minimum_image_distance(c_comp,cre,box)

                if (dists< self.separation_distance).any():
                    #print('cite {:d} to close'.format(ids[num]))
                    ncites+=1
                    sep = False
                else:
                    print('# of Failed cites = {:d},  cite {:d} ok'.format(ncites,ids[num]))
                    sep = True
                set_nums.remove(num)
                j+=1
                if j>jmax:
                    raise Exception('infinite while loop')
            return num

        np.random.seed(seed)

        bbids = ass.numpy_keys(obj.connectivity)
        bbts = ass.numpy_values(obj.connectivity)

        f = bbts == np.array(bb)
        f = np.logical_and(f[:,0],f[:,1])
        bids = bbids[f]
        nums = np.arange(0,bids.shape[0],1,dtype=int)
        ids = bids[:,idr]
        c = obj.get_coords(0).copy()
        z = c[:,2]
        if self.shape=='flat' and self.prefix_break_id=='1':
            z = z[ids]
            zm = np.sum(z)/z.shape[0]
            z -= zm
            if self.updown_method =='random':

                updown = np.random.choice([True,False])
            else:
                if not hasattr(self.obj1,'updown'):
                    self.obj1.updown = False
                self.obj1.updown = not self.obj1.updown
                updown = self.obj1.updown
            if updown:
                fz = z>0
            else:
                fz = z<0

            nums = nums[fz]
            zf = z[fz]
        else:
            num = np.random.choice(nums)
            return tuple(bids[num])
        print(propmethod)

        if propmethod=='random':
            num =  np.random.choice(nums)
        elif propmethod =='height':
            prop = height(zf)
        elif propmethod=='neibs':
            prop = neibs(c[ids][fz],z)
        elif propmethod =='height_neibs':
            prop = neibs(c[ids][fz],z)*height(zf)
        elif propmethod =='separation_distance':
            if f.any():
                num = separation(nums)
            else:
                num = np.random.choice(nums)
            return tuple(bids[num])
        elif propmethod =='uniform':
            self.initial_separation_distance = self.separation_distance
            grid_x,grid_y = self.grid
            box = self.obj1.get_box(0)
            Lx = box[0]
            Ly = box[1]
            dLx = Lx/grid_x
            dLy = Ly/grid_y
            areas = [(i,j,u) for i in range(grid_x) for j in range(grid_y) for u in [0,1]]
            if not hasattr(self.obj1,'filled_areas'):
                self.obj1.filled_areas = {k:0 for k in areas}
            if updown:
                kselect=(0,0,1)
                areas = {k:v for k,v in self.obj1.filled_areas.items() if k[2] == 1}
            else:
                kselect=(0,0,0)
                areas = {k:v for k,v in self.obj1.filled_areas.items() if k[2] == 0}
            for k,v in areas.items():
                if v < areas[kselect]:
                    kselect = k
            same = []
            for k,v in areas.items():
                if v == areas[kselect]:
                    same.append(k)
            kselect = same[ np.random.choice(np.arange(0,len(same),1,dtype=int)) ]
            #print(kselect)
            cids = c[ids,:][fz]
            cx = cids[:,0]
            cy = cids[:,1]
            kx = kselect[0]
            ky = kselect[1]
            fx = np.logical_and(kx*dLx < cx, cx <= (kx+1)*dLx)
            fy = np.logical_and(ky*dLy < cy, cy <= (ky+1)*dLy)
            f = np.logical_and(fx,fy)

            self.obj1.filled_areas[kselect]+=1
            #print(self.obj1.filled_areas)
            if f.any():
                num = separation(nums[f])
            else:
                num = np.random.choice(nums[f])
            #print(self.obj1.at_types[bids[num]])
            self.separation_distance = self.initial_separation_distance
            return tuple(bids[num])

        else:
           raise ValueError('There is no method name  as {:s}'.format(propmethod))

        prop/=prop.sum()
        num = np.random.choice(nums,p=prop)
        bond_id = tuple(bids[num])
        return bond_id
    @staticmethod
    @jit(nopython=True,fastmath=True,parallel=True)
    def minimum_image_distance(coords,cref,box):
            """Compute minimum–image distances to a reference point.

            The calculation assumes periodic boundary conditions and
            folds all coordinates back into the central simulation box
            relative to ``cref`` before computing Euclidean distances.

            Parameters
            ----------
            coords : array, shape (N, 3)
                Atom coordinates.
            cref : array, shape (3,)
                Reference coordinate.
            box : array-like, shape (3,)
                Box lengths along ``x``, ``y`` and ``z``.

            Returns
            -------
            ndarray, shape (N,)
                Minimum–image distances of each coordinate to
                ``cref``.
            """
            r = coords - cref

            for j in range(3):
                b = box[j]
                b2 = b/2
                fm = r[:,j] < - b2
                fp = r[:,j] >   b2
                r[:,j][fm] += b
                r[:,j][fp] -= b
            d = np.zeros((r.shape[0],),dtype=np.float64)
            for i in prange(r.shape[0]):
                for j in range(3):
                    x = r[i,j]
                    d[i] += x*x
                d[i] = np.sqrt(d[i])

            return d
    @staticmethod
    @jit(nopython=True,fastmath=True,parallel=True)
    def minimum_image_distance_coords(coords,cref,box):
            """Return minimum–image distances and wrapped coordinates.

            Similar to :meth:`minimum_image_distance` but also returns
            the coordinates after applying the minimum–image
            convention, which is useful for extracting local
            neighbourhoods around ``cref``.
            """
            r = coords - cref
            imag_coords = coords.copy()
            for j in range(3):
                b = box[j]
                b2 = b/2
                fm = r[:,j] < - b2
                fp = r[:,j] >   b2

                r[:,j][fm] += b
                imag_coords[:,j][fm] +=b

                r[:,j][fp] -= b
                imag_coords[:,j][fp] -= b
            d = np.zeros((r.shape[0],),dtype=np.float64)
            for i in prange(r.shape[0]):
                for j in range(3):
                    x = r[i,j]
                    d[i] += x*x
                d[i] = np.sqrt(d[i])

            return d,imag_coords

    @staticmethod
    def find_reaction_neibhour_coords(coords,cref,box,rcut):
        """Select atoms in the neighbourhood of the reaction site.

        Parameters
        ----------
        coords : array, shape (N, 3)
            Coordinates of all atoms in the reference system.
        cref : array, shape (3,)
            Coordinate of the reactive atom in ``obj1``.
        box : array-like, shape (3,)
            Simulation box lengths.
        rcut : float
            Cutoff radius that defines the local reaction
            neighbourhood.

        Returns
        -------
        ndarray, shape (M, 3)
            Coordinates of the atoms within ``rcut`` of the reaction
            site using minimum–image distances.
        """

        d,imag_coords =  React_two_systems.minimum_image_distance_coords(coords,cref,box)
        reaction_neibs = imag_coords[d<rcut]
        return reaction_neibs

    @staticmethod
    def identify_trail(obj,trail_from,trail_to):
        """Identify atoms that belong to the product side of a bond.

        Starting from ``trail_to`` the connectivity graph is followed
        recursively (excluding ``trail_from``) until no new atoms are
        discovered. The resulting set corresponds to the trailing
        fragment that will be removed when breaking the bond.
        """
        trailing_set_old = set()
        trailing_set = {trail_to}
        while len(trailing_set) != len(trailing_set_old):
            trailing_set_old = trailing_set.copy()
            for j in trailing_set_old:
                for neib in obj.neibs[j]:
                    if neib !=trail_from:
                        trailing_set.add(neib)

        return trailing_set

    @staticmethod
    def remove_trails(obj,trail_from,trail_to):
        """Remove trailing fragment and return a summary dataframe.

        The atoms that belong to the product side of the bond are
        identified via :meth:`identify_trail`, their coordinates are
        collected and the atoms are removed from the topology. A
        ``pandas.DataFrame`` with the removed atom ids, types,
        charges, masses and coordinates is returned for bookkeeping.
        """
        trailing_ids = set()
        trailing_ids = React_two_systems.identify_trail(obj,trail_from,trail_to)
        trailing_ids = np.array(list(trailing_ids))

        cf = obj.get_coords(0)[trailing_ids]

        free_radicals = pd.DataFrame({'at_ids':trailing_ids,
                                      'at_tys':obj.at_types[trailing_ids],
                                      'mol_ids':obj.mol_ids[trailing_ids],
                                      'mol_names':obj.mol_names[trailing_ids],
                                      'atom_charge':obj.atom_charge[trailing_ids],
                                      'atom_mass':obj.atom_mass[trailing_ids],
                                      'x':cf[:,0],
                                      'y':cf[:,1],
                                      'z':cf[:,2],
                                      })
        obj.remove_atoms_ids(trailing_ids)

        return free_radicals

    @staticmethod
    @jit(nopython=True,fastmath=True)
    def morse(r,De,re,alpha):
        """Morse potential used for the attractive reaction bond."""
        return De*(np.exp(-2*alpha*(r-re))-2*np.exp(-alpha*(r-re)))

    @staticmethod
    @jit(nopython=True,fastmath=True)
    def morse_rep(r,re,alpha):
        """Purely repulsive Morse–like term for steric overlaps."""
        return np.exp(-alpha*(r-re))
    @staticmethod
    def cost_overlaps(vector_n_angles,creact1,id2,coords_neib_obj1,coords_obj2,
                      morse_bond,morse_overlaps):
        """Pseudo–energy used to place ``obj2`` around ``obj1``.

        The cost consists of an attractive Morse term evaluated at the
        distance between the reactive atoms (the putative new bond)
        and a repulsive contribution that penalizes close contacts
        between ``obj2`` and the neighbourhood of the reaction site in
        ``obj1``. The optimizer searches over three translations and
        three Euler angles provided as ``vector_n_angles``.
        """
        ctr = RotTrans.trans_n_rot(vector_n_angles, coords_obj2)
        # distance of reaction bond
        refdist = RotTrans.distance(creact1,ctr[id2])

        f1 = React_two_systems.morse
        f2 = React_two_systems.morse_rep
        d = [Distance_Functions.spherical(coords_neib_obj1, c)
             for i,c in enumerate(ctr) if i!=id2]
        d =np.array(d)# shape ctr.shape[0]
        return  f1(refdist,*morse_bond) + np.sum(f2(d,*morse_overlaps))

    def place_obj2(self):
        """Optimize the position and orientation of ``obj2``.

        The second system is first translated to the centre of the
        simulation box and then a global optimization (currently
        ``scipy.optimize.differential_evolution``) is performed on the
        six–dimensional space of translations and rotations. The
        objective is the pseudo–energy defined in
        :meth:`cost_overlaps`, which balances forming a reasonable
        reaction bond distance with avoiding steric clashes.
        """
        #t0 = perf_counter()
        frame = self.frame
        coords_obj2 = self.obj2.get_coords(frame)
        coords_obj1 = self.obj1.get_coords(frame)

        creact1 = coords_obj1[self.react_id1]


        box = self.obj1.get_box(frame)
        bm = box/2
        cm2 = np.mean(coords_obj2,axis=0)
        coords_obj2 += bm-cm2

        coords_neibs_obj1 = self.find_reaction_neibhour_coords(coords_obj1,creact1,box,self.rcut)

        bounds= [(-m/2,m/2) for m in box] + [(-np.pi,np.pi)]*3

        arguments = (creact1,self.react_id2,
                     coords_neibs_obj1,coords_obj2,
                     self.morse_bond,self.morse_overlaps)

        if False:
            opt_res = dual_annealing(self.cost_overlaps, bounds,
                    args =  arguments,
                    maxiter = 1000,
                    restart_temp_ratio=1e-5,
                    minimizer_kwargs={'method':'SLSQP',#
                                     'bounds':bounds,

                    'options':{'maxiter':300,
                        'disp':False,
                        'ftol':1e-3},
                                },
                              )

        else:
            opt_res = differential_evolution(self.cost_overlaps, bounds,
                    args = arguments ,
                    maxiter = 60,disp=False,polish=True)
        print('Pseudo Energy = {:4.6f}'.format(opt_res.fun))

        if not hasattr(self.obj1,'se'):
            self.obj1.se =[]
        self.obj1.se.append(opt_res.fun)

        self.opt_res = opt_res
        self.p = opt_res.x

        new_coords = RotTrans.trans_n_rot(self.p,coords_obj2)

        miz = new_coords[:,2].min()
        mxz = new_coords[:,2].max()
        bz = self.bounds_z
        between_bounds = bz[0] <= 0.5*(miz+mxz) <= bz[1]
        if self.use_bounds and  between_bounds:
            # If the object lies comfortably within the requested
            # bounds, tighten / soften the overlap potential and
            # perform a second refinement to improve placement.
            self.morse_overlaps = (self.morse_overlaps[0]*2,self.morse_overlaps[1]/2)
            print('Min z surf = {:4.3f} Max z surf = {:4.3f}\n Min placement {:4.3f} Max placement {:4.3f}'.format(*bz,miz,mxz))
            print('refining placement')
            self.place_obj2()
            return
        else:
            self.obj2.timeframes[frame]['coords'] = new_coords
        #tf = perf_counter()-t0
        #print('time of placing object = {:.3e} sec'.format(tf))
        return

class RotTrans:
    """Rotation and translation utilities for 3D coordinates.

    The static methods in this class provide simple building blocks for
    composing rigid-body transformations of coordinate arrays. They are
    used by :class:`React_two_systems` when optimising the placement of
    the second reacting object relative to the first.
    """

    def __init__(self):
        # This class is used purely as a namespace for static methods.
        return

    @staticmethod
    def Rx(theta):
        """Return rotation matrix for a rotation around the *x* axis."""
        c = np.cos(theta)
        s = np.sin(theta)
        r = np.zeros((3,3))
        r[0,0] = 1
        r[1,1] = c
        r[2,2] = c
        r[1,2] = -s
        r[2,1] = s
        return r
    @staticmethod
    def Ry(theta):
        """Return rotation matrix for a rotation around the *y* axis."""
        c = np.cos(theta)
        s = np.sin(theta)
        r = np.zeros((3,3))
        r[1,1] = 1
        r[0,0] = c
        r[2,2] = c
        r[0,2] = -s
        r[2,0] = s
        return r
    @staticmethod
    def Rz(theta):
        """Return rotation matrix for a rotation around the *z* axis."""
        c = np.cos(theta)
        s = np.sin(theta)
        r = np.zeros((3,3))
        r[2,2] = 1
        r[0,0] = c
        r[1,1] = c
        r[0,1] = -s
        r[1,0] = s
        return r

    @staticmethod
    def rotate(c,yaw,pitch,roll):
        """Apply successive rotations to coordinates.

        Parameters
        ----------
        c : ndarray, shape (N, 3)
            Input coordinates relative to the origin.
        yaw, pitch, roll : float
            Rotation angles (in radians) around the *x*, *y* and *z*
            axes respectively.

        Returns
        -------
        ndarray, shape (N, 3)
            Rotated coordinates.
        """
        Rx = RotTrans.Rx(yaw)
        Ry = RotTrans.Ry(pitch)
        Rz = RotTrans.Rz(roll)
        cn = c.copy()
        for r in [Rx,Ry,Rz]:
            for i in range(cn.shape[0]):
                cn[i] = np.dot(r,cn[i])
        return cn

    @staticmethod
    def distance(r1,r2):
        """Return Euclidean distance between two 3D points."""
        r = r2-r1
        return np.sum(r*r)**0.5

    @staticmethod
    def rhat(r1,r2):
        """Return unit vector from ``r1`` to ``r2``."""
        d = RotTrans.distance(r1,r2)
        return (r2-r1)/d

    @staticmethod
    def translate(r1,rx):
        """Translate coordinate ``r1`` by displacement vector ``rx``."""
        return r1+rx
    @staticmethod
    def trans_n_rot(vector_n_angles,coords):
        """Translate and then rotate a set of coordinates.

        Parameters
        ----------
        vector_n_angles : array-like, shape (6,)
            First three elements are translation components, last three
            are rotation angles (yaw, pitch, roll) in radians.
        coords : ndarray, shape (N, 3)
            Input coordinates.

        Returns
        -------
        ndarray, shape (N, 3)
            Transformed coordinates after translation and rotation
            around their centre of mass.
        """
        vector = vector_n_angles[:3]
        angles = vector_n_angles[3:]
        translated_coords = coords + vector
        rotref = np.mean(translated_coords,axis=0)
        relc = translated_coords - rotref
        cr = RotTrans.rotate(relc, *angles)
        return cr+rotref
