"""Filters, Filter_Operations and the per-frame coreFunctions.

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
from .builders import *



class Filter_Operations():
    def __init__(self):
        pass

    @staticmethod
    def calc_filters(filters, additional_info):
        """Evaluate a set of named filters.

        Parameters
        ----------
        filters : dict
            Mapping from filter name (string matching a ``Filters``
            static method) to filter parameters passed as the first
            argument of that method.
        additional_info: dict
            Additional keyword arguments required by the specific filter
            methods (e.g. vector ids, segmental_ids, coordinates).

        Returns
        -------
        dict
            Dictionary obtained by merging the results of all
            individual filter calls.
        """
        bool_data = dict()
        available_filters = ['x', 'y', 'z', 'space',
        'x_pbc', 'y_pbc', 'z_pbc', 'space_pbc', 'conformations','system',
        'adsorption', 'bonds_to_non_train','bonds_to_train']

        for k in filters:
            if k not in available_filters:
                raise ValueError(f'"{k}" is not in the available filter options.\n Available filters: {available_filters}')

        for func, filt_values in filters.items():
            bool_data.update(  getattr(Filters, func)(filt_values, additional_info)  )

        return bool_data

    @staticmethod
    def filtLayers(layers,d, pref=''):
        """Convert a set of layer intervals into boolean masks.

        Parameters
        ----------
        layers : sequence
            Either a single ``(d_min, d_max)`` tuple or a sequence of
            such tuples.
        d : ndarray
            Distance values for each object to be filtered.
        pref : str,
            prefix on the name (key) of the filter
        Returns
        -------
        dict
            Mapping from each interval (tuple) to a boolean mask over
            ``d`` that is ``True`` for elements inside the interval.
        """

        if ass.iterable(layers):
            if ass.iterable(layers[0]):
                return {f'{pref} layer {j}' : filt_uplow(d , dl[0], dl[1]) for j,dl in enumerate(layers)}
            else:
                return {f'{pref} layer 0': filt_uplow(d , layers[0], layers[1])}
        return dict()
    @staticmethod
    def filt_bothEndsIn(ids1,ids2,args):
        """Return mask where both bond ends lie in a given set of ids."""
        f1 = np.isin(ids1, args)
        f2 = np.isin(ids2, args)
        return np.logical_and(f1,f2)


    @staticmethod
    def combine_filts(filts,filtc):
        """Combine two sets of filters in a Cartesian product.

        Parameters
        ----------
        filts, filtc : dict
            Dictionaries of boolean masks with identical key sets.

        Returns
        -------
        dict
            Nested filters ``filt_sc[(s, c)]`` combining spatial and
            conformational selections.
        """
        filt_sc = dict()
        for s,fs in filts.items():
            for c,fc in filtc.items():
                filt_sc[(s,c)] = {k:np.logical_and(fs[k],fc[k]) for k in fs.keys()}
        return filt_sc


    @staticmethod
    def get_ads_degree(obj_an, segmental_ids):
        """Return adsorption degree and adsorption flags for each segment.

        Parameters
        ----------
        obj_an: analysis object providing ``get_filt_train()``.
        segmental_ids: (Nsegments, seg_size) int array


        Returns
        -------
        degree : ndarray of float, shape (Nsegments,)
            Fraction of adsorbed atoms per segment.
        ads : ndarray of bool, shape (Nsegments,)
            ``True`` for segments with at least one adsorbed atom.
        """

        ftrain, _image_trains = obj_an.get_filt_train()

        nseg = segmental_ids.shape[0]
        ads = np.empty(nseg, dtype=bool)
        degree = np.empty(nseg, dtype=float)

        for i, seg_ids in enumerate(segmental_ids):
            f = ftrain[seg_ids]
            ads[i] = f.any()
            degree[i] = np.count_nonzero(f) / f.shape[0]

        return degree, ads


class Filters():
    """Collection of helper functions that build boolean filters.

    The static methods in this class are used together with
    :class:`Analysis_Confined` or `Analysis to generate boolean masks ("filters")
    that classify atoms, segments or chains according to spatial
    position, conformation, or distance from special reference sets
    (trains, end groups, free segments, etc.).
    """
    def __init__(self):
        pass

    @staticmethod
    def x(layers, additional_info):
        """Filter bonds based on their :math:`x`-distance.
        Parameters
        ----------
        layers : sequence
            One or more ``(d_min, d_max)`` intervals.
        additional_info : dict
            Additional information required for this filter.
            Expected keys are:
            - "relative_coords": (N,3) float array
        Returns
        -------
        dict
            Mapping from each layer interval to a boolean array over
            vectors indicating membership.
        """
        d = np.abs(additional_info['relative_coords'][:,0])
        f1 = Filter_Operations.filtLayers(layers, d, pref='x')
        return f1

    @staticmethod
    def y(layers, additional_info):
        """Filter bonds based on their :math:`y`-distance.
        Parameters
        ----------
        layers : sequence
            One or more ``(d_min, d_max)`` intervals.
        additional_info : dict
            Additional information required for this filter.
            Expected keys are:
            - "relative_coords": (N,3) float array
        Returns
        -------
        dict
            Mapping from each layer interval to a boolean array over
            vectors indicating membership.
        """
        d = np.abs(additional_info['relative_coords'][:,1])
        f1 = Filter_Operations.filtLayers(layers, d, pref='y')
        return f1

    @staticmethod
    def z(layers,  additional_info):
        """Filter bonds based on their :math:`z`-distance.
        Parameters
        ----------
        layers : sequence
            One or more ``(d_min, d_max)`` intervals.
        additional_info : dict
            Additional information required for this filter.
            Expected keys are:
            - "relative_coords": (N,3) float array
        Returns
        -------
        dict
            Mapping from each layer interval to a boolean array over
            vectors indicating membership.
        """
        d = np.abs(additional_info['relative_coords'][:,2])
        f1 = Filter_Operations.filtLayers(layers, d, pref='z')
        return f1

    @staticmethod
    def space(layers, additional_info):
        """Filter bonds based on their :math:`3d`-distance.
        Parameters
        ----------
        layers : sequence
            One or more ``(d_min, d_max)`` intervals.
        additional_info : dict
            Additional information required for this filter.
            Expected keys are:
            - "relative_coords": (N,3) float array
        Returns
        -------
        dict
            Mapping from each layer interval to a boolean array over
            vectors indicating membership.
        """
        r = additional_info['relative_coords']
        d = np.sqrt(np.sum(r*r, axis=1))
        f1 = Filter_Operations.filtLayers(layers, d, pref='space')
        return f1

    # ---- the same layers with periodic boundaries ---------------------------------------------
    # 'x', 'y', 'z', 'space' use the coordinates exactly as given (position - reference, no
    # wrapping, no minimum image): with no-jump coordinates an entity keeps the layer of its
    # continuous trajectory, as wanted when following diffusion (MSD, TSD, conductivity, Fs).
    # The *_pbc filters place every entity where it is in the box: wrapped into the box for
    # reference 'origin', nearest periodic image of the reference otherwise (e.g. a segment next to
    # the periodic image of a surface counts as close to it).
    @staticmethod
    def x_pbc(layers, additional_info):
        """Layers in |x - x_ref| with periodic boundaries (position in the box)."""
        d = np.abs(additional_info['relative_coords_pbc'][:,0])
        return Filter_Operations.filtLayers(layers, d, pref='x_pbc')

    @staticmethod
    def y_pbc(layers, additional_info):
        """Layers in |y - y_ref| with periodic boundaries (position in the box)."""
        d = np.abs(additional_info['relative_coords_pbc'][:,1])
        return Filter_Operations.filtLayers(layers, d, pref='y_pbc')

    @staticmethod
    def z_pbc(layers, additional_info):
        """Layers in |z - z_ref| with periodic boundaries (position in the box)."""
        d = np.abs(additional_info['relative_coords_pbc'][:,2])
        return Filter_Operations.filtLayers(layers, d, pref='z_pbc')

    @staticmethod
    def space_pbc(layers, additional_info):
        """Layers in the 3D distance from the reference with periodic boundaries (nearest image)."""
        r = additional_info['relative_coords_pbc']
        d = np.sqrt(np.sum(r*r, axis=1))
        return Filter_Operations.filtLayers(layers, d, pref='space_pbc')


    @staticmethod
    def bonds_to_non_train(bondlayers, additional_info):
        """Filter train segments by bond distance from non-train segments.

        Train Segments whose end points are closer (in terms of number of
        bonds) to non-train segments than the specified intervals are
        selected.

        Parameters
        ----------
        bondlayers : sequence of tuple
            Intervals in bond-count space.
        additional_info : dict
            Additional information required for this filter.
            Expected keys are:

            - ``"ids1"``: (N,) int array
            - ``"ids2"``: (N,) int array
            - ``"obj"``: analysis object providing ``conformations()`` and
              ``nbonds_of_ids_from_other_ids(ids, other_ids)``.

        Returns
        -------
        dict
            Mapping from each interval to a boolean mask over bonds.
        """

        ids1 = additional_info['ids1']
        ids2 = additional_info['ids2']
        obj_an = additional_info['obj']
        ds_chains, args_train, args_tail,\
        args_loop, args_bridge = obj_an.conformations()

        args_rest_train = np.concatenate( (args_tail,args_loop,args_bridge ) )
        nbonds1 = obj_an.nbonds_of_ids_from_other_ids(ids1,args_rest_train)
        nbonds2 = obj_an.nbonds_of_ids_from_other_ids(ids2,args_rest_train)
        nbonds = np.minimum(nbonds1,nbonds2)

        return Filter_Operations.filtLayers(bondlayers,nbonds, pref= 'btnt')

    @staticmethod
    def bonds_to_train(bondlayers, additional_info):
        """Filter vectors by bond-distance from train segments.

        Parameters
        ----------
        bondlayers : sequence of tuple
            Intervals in bond-count space.
        additional_info : dict
            Additional information required for this filter.

            Expected keys are:

            - ``"ids1"``: (N,) int array
            - ``"ids2"``: (N,) int array
            - ``"obj"``: analysis object providing ``conformations()`` and
              ``nbonds_of_ids_from_other_ids(ids, other_ids)``.

        Returns
        -------
        dict
            Mapping from each interval to a boolean mask over vectors.
        """

        ids1 = additional_info['ids1']
        ids2 = additional_info['ids2']
        obj_an = additional_info['obj']

        ds_chains, args_train, args_tail,\
        args_loop, args_bridge = obj_an.conformations()

        nbonds1 = obj_an.nbonds_of_ids_from_other_ids(ids1, args_train)
        nbonds2 = obj_an.nbonds_of_ids_from_other_ids(ids2, args_train)
        nbonds = np.minimum(nbonds1, nbonds2)

        return Filter_Operations.filtLayers(bondlayers, nbonds, pref= 'btt')

    @staticmethod
    def conformations(fconfs, additional_info):
        """Build simple filters selecting vectors inside conformational sets.

        Parameters
        ----------
        fconfs : sequence of str
            Conformation labels (e.g. ``"train"``, ``"tail"``, ``"loop"``,
            ``"bridge"``, ``"free"``).
        additional_info : dict
            Additional information required for this filter.

            Expected keys are:

            - ``"ids1"``: (N,) int array
            - ``"ids2"``: (N,) int array
            - ``"obj"``: analysis object providing ``conformations()`` and
              the atom id population via ``all_args``.

        Returns
        -------
        dict
            Mapping from conformation label to a boolean mask over vectors where
            both ends lie in the corresponding atom set.
        """

        ids1 = additional_info['ids1']
        ids2 = additional_info['ids2']
        obj_an = additional_info['obj']

        ds_chains, args_train, args_tail,\
        args_loop, args_bridge = obj_an.conformations()

        all_not_free = np.concatenate((args_train, args_tail, args_loop, args_bridge))
        all_args = np.array( list( set(ids1) | set(ids2) ) )
        args_free = all_args[np.logical_not(np.isin(all_args, all_not_free))]

        conf_map = {
            'train': args_train,
            'tail': args_tail,
            'loop': args_loop,
            'bridge': args_bridge,
            'free': args_free,
        }

        filt = dict()
        for conf in fconfs:
            if conf not in conf_map:
                raise ValueError(f'Unknown conformation "{conf}" in filter values. Available: {list(conf_map.keys())}')
            filt[conf] = Filter_Operations.filt_bothEndsIn(ids1, ids2, conf_map[conf])
        return filt

    @staticmethod
    def conformationDistribution(fconfs, additional_info):
        """Compute size distributions for connected conformational chunks.

        Parameters
        ----------
        fconfs : dict
            Mapping from conformation name (``"train"``, ``"loop"``,
            ``"tail"``, ``"bridge"``, ``"free"``) to lists of size
            intervals.
        additional_info : dict
            Additional information required for this filter.
            Expected keys are:

            - ``"ids1"``: (N,) int array
            - ``"ids2"``: (N,) int array
            - ``"obj"``: analysis object providing ``conformations()`` and
              ``connected_chunks(args)``.

        Returns
        -------
        dict
            Contains distribution arrays (``"<conf>:distr"``) and
            per-interval boolean vector masks (``"<conf>:chunk interval <k>"``).
        """

        ids1 = additional_info['ids1']
        ids2 = additional_info['ids2']
        obj_an = additional_info['obj']

        ds_chains, args_train, args_tail,\
        args_loop, args_bridge = obj_an.conformations()

        all_not_free = np.concatenate((args_train, args_tail, args_loop, args_bridge))
        all_args = np.array(list(set(ids1) | set(ids2)))
        args_free = all_args[np.logical_not(np.isin(all_args, all_not_free))]

        conf_map = {
            'train': args_train,
            'tail': args_tail,
            'loop': args_loop,
            'bridge': args_bridge,
            'free': args_free,
        }

        filt = dict()
        for conf, intervals in fconfs.items():
            if conf not in conf_map:
                raise ValueError(f'Unknown conformation "{conf}" in filter values. Available: {list(conf_map.keys())}')

            args = conf_map[conf]
            connected_chunks = obj_an.connected_chunks(args)
            sizes = np.array([len(chunk) for chunk in connected_chunks])

            filt[f'{conf}:distr'] = sizes

            for jk, inter in enumerate(intervals):
                chunk_int = set()
                for chunk, size in zip(connected_chunks, sizes):
                    if inter[0] <= size < inter[1]:
                        chunk_int = chunk_int | chunk

                args_chunk = np.array(list(chunk_int), dtype=int)
                filt[f'{conf}:chunk interval {jk}'] = Filter_Operations.filt_bothEndsIn(ids1, ids2, args_chunk)

        return filt



    @staticmethod
    def adsorption(ads_degrees, additional_info):
        """Build filters based on adsorption degree for any segment set.

        Parameters
        ----------
        ads_degree : sequence of tuple
            Intervals in adsorption degree used to group segments.
        additional_info : dict
            Expected keys are:

            - ``"segmental_ids"``: (Nsegments, seg_size) int array
            - ``"obj"``: analysis object providing ``get_filt_train()``.

        Returns
        -------
        dict
            Per-interval boolean masks over segments together with:
            - ``"ads"``: segments with at least one adsorbed atom
            - ``"free"``: segments with no adsorbed atoms
            - ``"degree"``: adsorption degree per segment
        """

        degree, ads = Filter_Operations.get_ads_degree(
            additional_info['obj'] ,additional_info['segmental_ids'])
        filt_ads = dict()
        filt_ads.update(Filter_Operations.filtLayers(ads_degrees, degree, pref='adsorption'))
        filt_ads.update({'ads': ads, 'free': np.logical_not(ads), 'degree': degree})
        return filt_ads

class coreFunctions():
    """Low-level kernels used inside trajectory loops.

    Methods in this class are thin wrappers around inner kernels that
    populate preallocated arrays or dictionaries while looping over
    frames. High-level analysis methods (typically starting with
    ``calc_``) allocate the data structures and then delegate the
    per-frame work to these helpers via :meth:`Analysis.loop_trajectory`.
    """
    def __init__():
        pass

    @staticmethod
    def stress_per_atom_t(self,filters,atomstress,filt_per_t):
        """Accumulate per-atom stress tensors for the current frame.

        The stress tensor combines kinetic (velocity) and virial
        (force-position) contributions and is stored in ``atomstress``
        indexed by the current time key.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Object providing coordinates, velocities, forces and box.
        filters : dict
            Filter specification passed to :class:`Filters` to generate
            ``filt_per_t``.
        atomstress : dict
            Dictionary that will be filled with stress arrays of shape
            ``(Natoms, 3, 3)`` per frame.
        filt_per_t : dict
            Dictionary that will receive the boolean filters per frame.
        """

        frame = self.current_frame

        coords = self.get_coords(frame)
        ids = np.arange(0,coords.shape[0],1,dtype=int)

        v = self.get_velocities(frame)
        f = self.get_forces(frame)
        m = self.atom_mass

        # Build per-atom 3x3 stress tensor from kinetic (vv/m) and virial (r·f) contributions
        vel_contr = np.array( [v[:,i]*v[:,j]/m for i in range(3) for j in range(3)] )
        virial = np.array([coords[:,i]*f[:,j] for i in range(3) for j in range(3)])
        stress = vel_contr + virial
        stress = stress.reshape(stress.shape[-1::-1])

        key = self.get_key()
        atomstress[key] = stress

        filters_info = self.get_filters_info(filters, ids1=ids, ids2=ids)

        filt_per_t[key] = Filter_Operations.calc_filters(filters, filters_info)
        return
    @staticmethod
    def minmax_size(self,size):
        """Update running box-extents estimate for the system.

        Adds the per-axis span of the coordinates in the current frame
        to ``size``. Typically used to estimate overall system
        dimensions over a trajectory.
        """
        frame = self.current_frame
        coords = self.get_coords(frame)
        size+=coords.max(axis=0) - coords.min(axis=0)
        return
    @staticmethod
    def Sq(self,q,Sq,ids=None):
        """Accumulate the static structure factor :math:`S(q)`.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates and box.
        q : ndarray
            Magnitudes of the scattering vectors.
        Sq : ndarray
            Output array that is updated in place with ``S(q)``.
        ids : array_like of int, optional
            Optional subset of atom indices; if given only those atoms
            contribute.
        """
        frame = self.current_frame
        coords =self.get_coords(frame)

        box = self.get_box(frame)

        if ids is not None:
            coords = coords[ids]
        n = coords.shape[0]
        npairs = int(n*(n-1)/2)  # number of unique atom pairs
        v = np.empty((npairs,3),dtype=float)
        pair_vects(coords,box,v)  # all pair displacement vectors with minimum-image convention
        self.v = v
        numba_Sq2(n,v,q,Sq)
        return

    @staticmethod
    def atomic_coordination(self,maxdist,args1,args2,coordination):
        """Compute atomic coordination numbers for a pair of atom sets.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates and box.
        maxdist : float
            Cutoff distance for neighbours.
        args1, args2 : array_like of int
            Atom indices defining central and neighbour atoms.
        coordination : ndarray
            Output array updated in place with coordination numbers.
        """

        frame = self.current_frame
        coords = self.get_coords(frame)
        box = self.get_box(frame)
        coords1 = coords[args1]
        coords2 = coords[args2]
        numba_coordination(coords1,coords2,box,maxdist,coordination)
        return

    @staticmethod
    def adsorbed_mass(self,ids_s,ids_o,dads,names,adsorbed):
        """Adsorbed mass per molecule name in the current frame.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates, box, masses and molecule ids/names.
        ids_s : ndarray of int
            Atoms of the adsorbing surface.
        ids_o : ndarray of int
            All other atoms.
        dads : float
            Atom-atom adsorption cutoff.
        names : ndarray of str
            Molecule names of ``ids_o`` to report.
        adsorbed : dict
            Filled in place: ``adsorbed['atoms'|'molecules'][name][key] = mass``.
        """
        frame = self.current_frame
        coords = self.get_coords(frame)
        box = self.get_box(frame)
        key = self.get_key()

        cs = coords[ids_s]
        co = coords[ids_o]

        # prefilter: only atoms closer than R + dads to the surface centre can be adsorbed
        # (PBC-aware centre: anchor atom + minimum-image relative coordinates)
        rel = cs - cs[0]
        rel -= box*np.round(rel/box)
        centre = cs[0] + rel.mean(axis=0)
        rel = cs - centre
        rel -= box*np.round(rel/box)
        R = np.sqrt(np.sum(rel*rel,axis=1)).max()

        rel = co - centre
        rel -= box*np.round(rel/box)
        cand = np.where(np.sum(rel*rel,axis=1) < (R + dads)**2)[0]

        # exact minimum-image atom-atom contact test for the candidates
        contact = np.zeros(cand.shape[0],dtype=np.bool_)
        numba_in_contact(co[cand],cs,np.asarray(box,dtype=float),dads,contact)
        ads_atoms = ids_o[cand[contact]]

        mass = self.atom_mass
        ads_names = self.mol_names[ads_atoms]
        for nm in names:
            a = ads_atoms[ads_names == nm]
            adsorbed['atoms'][nm][key] = mass[a].sum()
            fmol = np.logical_and(self.mol_names == nm, np.isin(self.mol_ids, np.unique(self.mol_ids[a])))
            adsorbed['molecules'][nm][key] = mass[fmol].sum()
        return

    @staticmethod
    def particle_size(self,part_size):
        """Accumulate bounding-box size of the confining particle.

        The confining particle is first translated to the box centre;
        the difference between max and min coordinates along each axis
        is added to ``part_size``.
        """
        frame = self.current_frame
        coords = self.get_coords(frame)
        box = self.get_box(frame)
        coords = self.translate_particle_in_box_middle(coords,box)
        part_coords = coords[self.particle_filt]
        part_s = part_coords.max(axis = 0 ) - part_coords.min(axis = 0 )
        #logger.debug('frame = {:d} --> part size = {} '.format(frame,part_s))
        part_size += part_s
        return


    @staticmethod
    def box_mean(self,box):
        """Accumulate the sum of box vectors over frames."""
        frame = self.current_frame
        box+=self.get_box(frame)
        return

    @staticmethod
    def box_var(self,box_var,box_mean_squared):
        """Accumulate variance contribution for box fluctuations."""
        frame = self.current_frame
        box_var += self.get_box(frame)**2 - box_mean_squared
        return

    @staticmethod
    def vector_correlations(self,vec_t,filt_t,bk0,bk1,correlation):
        """Collect instantaneous vector–vector correlations.

        Uses precomputed vectors and filters to build angle
        distributions for selected sub-populations.
        """


        timekey = self.get_key()
        vec = vec_t[timekey]  # precomputed vectors for this frame
        for kf in correlation:
            f = filt_t[kf][timekey]
            for k in correlation[kf]:
              #  t0 = perf_counter()
                b0 = bk0[k]
                b1 = bk1[k]
                f01 = np.logical_and(f[b0],f[b1])
                v0 = vec[b0][f01]
                v1 = vec[b1][f01]

                try:
                    costh = costh__parallelkernel(v0,v1)  # cos(theta) for all selected vector pairs
                    correlation[kf][k].append( costh )
                except ZeroDivisionError:
                    pass
        return
    @staticmethod
    def total_dipole_moment(self,dipoles_t,q=None):
        """Accumulate the total dipole moment of the system.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates and partial charges.
        dipoles_t : dict
            Dictionary updated with the total dipole vector per frame.
        q : ndarray or None, optional
            Optional projection/scaling vector for the dipole.
        """

        frame = self.current_frame
        coords = self.get_coords(frame)

        key = self.get_key()

        pc = self.partial_charge

        dipoles = np.sum(pc*coords,axis=0).reshape((1,3))  # sum q*r over all atoms
        if q is not None:
            dipoles = np.sum(q*dipoles)*q
        dipoles_t[key] = dipoles

        return

    @staticmethod
    def segmental_dipole_moment(self,filters,ids1,ids2,
                                segmental_ids,dipoles_t,filt_per_t):
        """Compute dipole moments for user-defined segments.

        Segmental dipoles are accumulated in ``dipoles_t`` and
        corresponding filters are stored in ``filt_per_t``.
        """

        frame = self.current_frame
        coords = self.get_coords(frame)

        key = self.get_key()

        n = segmental_ids.shape[0]

        pc = self.atom_charge.reshape(self.natoms,1)

        relc = coords[segmental_ids] - self.segs_CM(coords, segmental_ids)

        if isinstance(segmental_ids, np.ndarray) and segmental_ids.ndim == 2:
            dipoles = np.sum(pc[segmental_ids] * relc, axis=1)
        else:
            dipoles = np.empty((n,3),dtype=float)
            for i,sa in enumerate(segmental_ids):
                dipoles[i] = np.sum(pc[sa]*relc[i],axis=0)

        dipoles_t[key] = dipoles


        filters_info = self.get_filters_info(filters, segmental_ids = segmental_ids)

        filt_per_t[key] = Filter_Operations.calc_filters(filters, filters_info)

        return

    @staticmethod
    def mass_density_profile(self,nbins,bins,
                                  rho,mass):
        """Kernel for mass density profiles relative to the confining object.

        Parameters
        ----------
        self : Analysis_Confined
            Provides frame coordinates, box and ``volfun``.
        nbins : int
            Number of distance bins.
        bins : ndarray
            Bin edges of length ``nbins + 1``.
        rho : ndarray
            Output array of length ``nbins`` incremented in place with
            mass density contributions.
        mass : ndarray
            Per-atom masses used to weight the density.
        """
        frame = self.current_frame

        coords,box,d = self.get_frame_basics_minimum_image_included(frame)

        # Loop over distance bins: compute shell volume and add mass/volume contribution
        for i in range(nbins):
            vol_bin = self.volfun(self,bins[i],bins[i+1])
            fin_bin = filt_uplow(d,bins[i],bins[i+1])
            rho[i] += np.sum(mass[fin_bin])/vol_bin
        return

    @staticmethod
    def mass_density_profile__bymol(self,nbins,bins,
                                  rho,rho_per_mol,ftt,mass):
        """Kernel for mass density decomposed by molecule type.

        Parameters
        ----------
        self : Analysis_Confined
            Provides geometry and volume information.
        nbins : int
            Number of distance bins.
        bins : ndarray
            Bin edges of length ``nbins + 1``.
        rho : ndarray
            Total mass density profile, updated in place.
        rho_per_mol : dict
            Mapping from molecule label to density array of length
            ``nbins`` updated in place.
        ftt : dict
            Boolean masks selecting atoms belonging to each molecule
            type.
        mass : ndarray
            Per-atom masses.
        """

        frame = self.current_frame
        coords,box,d = self.get_frame_basics_minimum_image_included(frame)

        # Loop over distance bins and molecule types: accumulate per-molecule mass/volume
        for i in range(nbins):
            vol_bin = self.volfun(self,bins[i],bins[i+1])
            fin_bin = filt_uplow(d, bins[i], bins[i+1])
            rho[i] += numba_sum(mass[fin_bin])/vol_bin

            for t in rho_per_mol.keys():
                ft = np.logical_and( fin_bin,ftt[t])
                rho_per_mol[t][i] += numba_sum(mass[ft])/vol_bin
        return

    @staticmethod
    def mass_density_profile__pertype(self,nbins,bins,
                                  rho,rho_per_atom_type,ftt,mass):
        """Kernel for mass density decomposed by atom type.

        Parameters
        ----------
        self : Analysis_Confined
            Provides geometry and volume information.
        nbins : int
            Number of distance bins.
        bins : ndarray
            Bin edges of length ``nbins + 1``.
        rho : ndarray
            Total mass density profile, updated in place.
        rho_per_atom_type : dict
            Mapping from atom type label to density array of length
            ``nbins`` updated in place.
        ftt : dict
            Boolean masks per type, typically indexed as ``ftt[type]``.
        mass : ndarray
            Per-atom masses.
        """

        frame = self.current_frame
        coords,box,d = self.get_frame_basics_minimum_image_included(frame)

        # Loop over bins and atom types: reuse mass_bin and slice per-type masks in that bin
        for i in range(nbins):
            vol_bin = self.volfun(self,bins[i],bins[i+1])
            fin_bin = filt_uplow(d, bins[i], bins[i+1])
            mass_bin = mass[fin_bin]
            rho[i] += numba_sum(mass_bin)/vol_bin

            for t in rho_per_atom_type.keys():
                #ft = np.logical_and( fin_bin,ftt[t])
                ft = ftt[t][fin_bin]
                rho_per_atom_type[t][i] += numba_sum(mass_bin[ft])/vol_bin
        return



    @staticmethod
    def mass_density_profile_flux(self,nbins,bins,
                                  rho,mass,rho_mean_sq):
        """Kernel for mass-density fluctuations (variance) profiles.

        Parameters
        ----------
        self : Analysis_Confined
            Provides geometry and volume information.
        nbins : int
            Number of distance bins.
        bins : ndarray
            Bin edges of length ``nbins + 1``.
        rho : ndarray
            Output array of length ``nbins`` storing variance-like
            contributions ``\langle \rho^2 \rangle - (\rho_\text{mean})^2``.
        mass : ndarray
            Per-atom masses.
        rho_mean_sq : ndarray
            Pre-computed square of the mean density per bin.
        """
        frame = self.current_frame
        coords,box,d = self.get_frame_basics_minimum_image_included(frame)

        # For each bin, accumulate <rho^2> - rho_mean_sq from instantaneous mass/volume
        for i in range(nbins):
            vol_bin = self.volfun(self,bins[i],bins[i+1])
            fin_bin = filt_uplow(d,bins[i],bins[i+1])
            rho[i] += (np.sum(mass[fin_bin])/vol_bin)**2-rho_mean_sq[i]
        return

    @staticmethod
    def number_density_profile__2side(self,nbins,bins,
                                  rho_up,rho_down):
        """Kernel for number density on both sides of a symmetric interface.

        Parameters
        ----------
        self : Analysis_Confined
            Provides translated coordinates, confinement type and
            ``volfun``.
        nbins : int
            Number of distance bins per side.
        bins : ndarray
            Bin edges (positive distances) of length ``nbins + 1``.
        rho_up, rho_down : ndarray
            Arrays of length ``nbins`` updated in place with number
            densities on the ``+`` and ``-`` sides respectively.
        """
        frame = self.current_frame
        coords = self.translated_coords(frame)

        cs = self.get_particle_cm(coords)

        dfun = getattr(Distance_Functions,self.conftype +'__2side')
        d = dfun(self,coords,cs)
         # needed because in volfun the volume of each bin is multiplied by 2
        # For each |z| layer accumulate number density separately above and below the interface

        for i in range(nbins):
            vol_bin = self.volfun(self,bins[i],bins[i+1])*0.5
            fin_bin_up =   filt_uplow(d,bins[i],bins[i+1])
            fin_bin_down = filt_uplow(d,-bins[i+1],-bins[i])
            rho_up[i] += np.count_nonzero(fin_bin_up)/vol_bin
            rho_down[i] += np.count_nonzero(fin_bin_down)/vol_bin

        return


    @staticmethod
    def mass_density_profile__2side(self,nbins,bins,
                                  rho_up,rho_down,mass):
        """Kernel for mass density on both sides of a symmetric interface.

        Parameters
        ----------
        self : Analysis_Confined
            Provides translated coordinates, confinement type and
            ``volfun``.
        nbins : int
            Number of distance bins per side.
        bins : ndarray
            Bin edges (positive distances) of length ``nbins + 1``.
        rho_up, rho_down : ndarray
            Arrays of length ``nbins`` updated in place with mass
            densities on the ``+`` and ``-`` sides respectively.
        mass : ndarray
            Per-atom masses.
        """
        frame = self.current_frame
        coords = self.translated_coords(frame)

        cs = self.get_particle_cm(coords)

        dfun = getattr(Distance_Functions,self.conftype +'__2side')
        d = dfun(self,coords,cs)
         # needed because in volfun the volume of each bin is multiplied by 2
        # As above, but with mass/volume instead of counts

        for i in range(nbins):
            vol_bin = self.volfun(self,bins[i],bins[i+1])*0.5
            fin_bin_up =   filt_uplow(d,bins[i],bins[i+1])
            fin_bin_down = filt_uplow(d,-bins[i+1],-bins[i])
            rho_up[i] += np.sum(mass[fin_bin_up])/vol_bin
            rho_down[i] += np.sum(mass[fin_bin_down])/vol_bin

        return

    @staticmethod
    def number_density_profile__pertype(self,nbins,bins,
                                  rho,rho_per_atom_type,ftt):
        """Kernel for number density decomposed by atom type.

        Parameters
        ----------
        self : Analysis_Confined
            Provides geometry and volume information.
        nbins : int
            Number of distance bins.
        bins : ndarray
            Bin edges of length ``nbins + 1``.
        rho : ndarray
            Total number density profile, updated in place.
        rho_per_atom_type : dict
            Mapping from atom type label to number-density arrays of
            length ``nbins`` updated in place.
        ftt : dict
            Boolean masks per atom type.
        """
        frame = self.current_frame
        coords,box,d = self.get_frame_basics_minimum_image_included(frame)

        # Loop over bins and atom types: counts per bin and per type
        for i in range(nbins):
            vol_bin = self.volfun(self,bins[i],bins[i+1])
            fin_bin = filt_uplow(d, bins[i], bins[i+1])
            rho[i] += np.count_nonzero(fin_bin)/vol_bin

            for t in rho_per_atom_type.keys():
                ft = np.logical_and( fin_bin,ftt[t])
                rho_per_atom_type[t][i] += np.count_nonzero(ft)/vol_bin

    @staticmethod
    def number_density_profile(self,nbins,bins,rho):
        """Kernel for total number density profiles.

        Parameters
        ----------
        self : Analysis_Confined
            Provides geometry and volume information.
        nbins : int
            Number of distance bins.
        bins : ndarray
            Bin edges of length ``nbins + 1``.
        rho : ndarray
            Output array of length ``nbins`` incremented in place with
            number density contributions.
        """
        frame = self.current_frame
        coords,box,d = self.get_frame_basics_minimum_image_included(frame)

        # Standard 1D number-density histogram over distance from the confining object
        for i in range(nbins):
            vol_bin = self.volfun(self,bins[i],bins[i+1])
            fin_bin = filt_uplow(d,bins[i],bins[i+1])
            rho[i] += np.count_nonzero(fin_bin)/vol_bin
        return

    @staticmethod
    def massnumber_density_profile__conformations(self,dlayers,dens,stats):
        """Update mass/number density split by conformational state.

        Parameters
        ----------
        self : Analysis_Confined
            Provides conformational classification and volume function.
        dlayers : sequence of tuple
            Distance intervals ``(d_min, d_max)`` over which densities
            are accumulated.
        dens : dict
            Dictionary of arrays (per layer) for mass and number
            densities of trains, tails, loops, bridges and free
            segments (e.g. ``"ntrain"``, ``"mtrain"`` etc.). Updated
            in place.
        stats : dict
            Global counters for conformational populations, updated in
            place by :func:`conformation_stats`.
        """

        #1) ads_chains, trains,tails,loops,bridges
        ads_chains, args_train, args_tail, args_loop, args_bridge = self.conformations()

        #check_occurances(np.concatenate((args_train,args_tail,args_bridge,args_loop)))

        # Accumulate layer-resolved densities and global statistics for each conformation class
        coreFunctions.conformation_dens(self, dlayers, dens,ads_chains,
                                           args_train, args_tail,
                                           args_loop, args_bridge)

        coreFunctions.conformation_stats(stats,ads_chains, args_train, args_tail,
                             args_loop, args_bridge)
        return

    @staticmethod
    def get_args_free(self,ads_chains):
        """Return indices of polymer atoms that are not adsorbed.

        Parameters
        ----------
        self : Analysis_Confined
            Provides ``polymer_filt`` and ``mol_ids``.
        ads_chains : ndarray of int
            Indices of adsorbed chains.

        Returns
        -------
        ndarray of int
            Atom indices belonging to polymer chains that are not part
            of ``ads_chains``.
        """
        fp = self.polymer_filt
        fnotin = np.logical_not(np.isin(self.mol_ids,ads_chains))
        f = np.logical_and(fp,fnotin)
        args_free = np.where(f)[0]
        return args_free

    @staticmethod
    def conformation_dens(self, dlayers,dens,ads_chains,
                             args_train, args_tail,
                             args_loop, args_bridge):
        """Accumulate conformational densities (number and mass).

        Parameters
        ----------
        self : Analysis_Confined
            Provides geometry, masses and confining volume function.
        dlayers : sequence of tuple
            Distance intervals ``(d_min, d_max)`` over which densities
            are accumulated.
        dens : dict
            Dictionary of arrays for number/mass densities per
            conformation, updated in place.
        ads_chains : ndarray of int
            Indices of adsorbed chains.
        args_train, args_tail, args_loop, args_bridge : ndarray of int
            Atom indices for each conformational category.
        """

        coords,box,d = self.get_frame_basics(self.current_frame)

        args_free = coreFunctions.get_args_free(self,ads_chains)

        d_tail = d[args_tail]
        d_loop = d[args_loop]
        d_bridge = d[args_bridge]
        d_free = d[args_free]
        d_train = d[args_train]
        for l,dl in enumerate(dlayers):  # per-layer selection and accumulation
            args_tl = args_tail[filt_uplow(d_tail, dl[0], dl[1])]
            args_lp = args_loop[filt_uplow(d_loop, dl[0], dl[1])]
            args_br =  args_bridge[filt_uplow(d_bridge, dl[0], dl[1])]
            args_fr = args_free[filt_uplow(d_free,dl[0],dl[1])]
            args_tr = args_train[filt_uplow(d_train,dl[0],dl[1])]

            vol_bin = self.volfun(self,dl[0],dl[1])

            dens['ntrain'][l] += args_tr.shape[0]/vol_bin
            dens['ntail'][l] += args_tl.shape[0]/vol_bin
            dens['nloop'][l] += args_lp.shape[0]/vol_bin
            dens['nbridge'][l] += args_br.shape[0]/vol_bin
            dens['nfree'][l] += args_fr.shape[0]/vol_bin

            dens['mtrain'][l] += np.sum(self.atom_mass[args_tr])/vol_bin
            dens['mtail'][l] += np.sum(self.atom_mass[args_tl])/vol_bin
            dens['mloop'][l] += np.sum(self.atom_mass[args_lp])/vol_bin
            dens['mbridge'][l] += np.sum(self.atom_mass[args_br])/vol_bin
            dens['mfree'][l] += np.sum(self.atom_mass[args_fr])/vol_bin
        return

    @staticmethod
    def conformation_stats(stats,ads_chains, args_train, args_tail,
                             args_loop, args_bridge):
        """Update global statistics for conformational populations.

        Parameters
        ----------
        stats : dict
            Dictionary of scalar counters (e.g. ``"train"``,
            ``"adschains"``, ``"looptailbridge"``) that is updated in
            place.
        ads_chains : ndarray of int
            Indices of adsorbed chains.
        args_train, args_tail, args_loop, args_bridge : ndarray of int
            Atom indices for each conformational category.
        """
        stats['train'] += args_train.shape[0]
        stats['adschains'] += ads_chains.shape[0]
        stats['looptailbridge'] += (args_loop.shape[0]+args_tail.shape[0]+args_bridge.shape[0])
        stats['tail'] += args_tail.shape[0]
        stats['loop'] += args_loop.shape[0]
        stats['bridge'] += args_bridge.shape[0]
        return



    @staticmethod
    def P2(self,ids1,ids2,dlayers,costh,costh_unv):
        """Kernel for computing :math:`P_2` vs distance for all bonds.

        Parameters
        ----------
        self : Analysis_Confined
            Provides distances to the confining object and unit
            vectors.
        ids1, ids2 : ndarray of int
            Atom indices defining bond vectors.
        dlayers : sequence of tuple
            Distance intervals ``(d_min, d_max)``.
        costh : ndarray
            Preallocated array for :math:`\cos(\theta)` values.
        costh_unv : list of list
            Container per distance layer into which :math:`\cos^2` values
            are appended.
        """
        frame = self.current_frame
        #1) coords
        coords = self.get_coords(frame)

        #2) calc_particle_cm
        cs = self.get_particle_cm(coords)

        r1 = coords[ids1]; r2 = coords[ids2]

        rm = 0.5*(r1+r2)

        d = self.get_distance_from_particle(rm)
        uv = self.unit_vectorFun(self,rm,cs)

        costhsquare__kernel(costh,r2-r1,uv)

        for i,dl in enumerate(dlayers):  # bin P2 contributions by distance layer
            filt = filt_uplow(d, dl[0], dl[1])
            costh_unv[i].extend(costh[filt])

        return
    @staticmethod
    def P2_conformation(self,ids1,ids2,dlayers,
                        nvectors,costh_unv):
        """Kernel for :math:`P_2` resolved by polymer conformation.

        Parameters
        ----------
        self : Analysis_Confined
            Provides conformations, geometry and unit vectors.
        ids1, ids2 : ndarray of int
            Atom indices defining bond vectors.
        dlayers : sequence of tuple
            Distance intervals ``(d_min, d_max)``.
        nvectors : int
            Total number of bond vectors.
        costh_unv : dict
            Mapping from conformation label (e.g. ``"train"``) to
            lists-of-lists that receive :math:`\cos^2` values per
            distance layer.
        """
        frame = self.current_frame
        #1) coords
        coords = self.get_coords(frame)
        box =self.get_box(frame)

        #2) calc_particle_cm
        cs = self.get_particle_cm(coords)
        ads_chains, args_train, args_tail,\
        args_loop, args_bridge = self.conformations()

        args_free = coreFunctions.get_args_free(self,ads_chains)

        for j in costh_unv:  # loop over conformation classes (train/tail/loop/bridge/free)
            args = locals()['args_'+j]
            filt_ids = Filters.filt_bothEndsIn(ids1,ids2,args)
            r1 = coords[ids1[filt_ids]]; r2 = coords[ids2[filt_ids]]


            rm = 0.5*(r1+r2)

            d = self.get_distance_from_particle(rm)
            uv = self.unit_vectorFun(self,rm,cs)

            costh = np.empty(d.shape[0],dtype=float)
            costhsquare__kernel(costh,r2-r1,uv)

            for i,dl in enumerate(dlayers):  # bin contributions per distance layer for this class
                filt = filt_uplow(d, dl[0], dl[1])
                costh_unv[j][i].extend(costh[filt])
        return
    @staticmethod
    def Rg__permol(self,rgdict):
        """Accumulate radius of gyration per molecule type for one frame.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates, masses and molecule labels.
        rgdict : dict
            Dictionary with keys ``"<mol>_Rg"`` and ``"<mol>_Rgstd"``
            updated in place with running sums over frames.
        """
        # Rg per molecule name: loop over molecule labels and aggregate chain-based Rg values
        coords = self.get_coords(self.current_frame)
        for m in self.molecules:
            rgframe = []
            for a in self.chain_args.values():
                if m != self.mol_names[a[0]]:
                    if (m == self.mol_names[a]).any():
                        raise Exception('Something is wrong with the arguments. The names do not correspond to the right ids.')
                    continue
                c = coords[a]
                mass = self.atom_mass[a]
                cm = CM(c,mass)
                r = c - cm
                dsq = np.sum(r*r,axis=1)
                rgframe.append( np.average(dsq,weights=mass))

            rgdict[m+'_Rg'] += np.mean(rgframe)
            rgdict[m+'_Rgstd'] += np.std(rgframe)
        return
    @staticmethod
    def Rg(self,rgdict):
        """Accumulate system-averaged radius of gyration for one frame.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates, chain definitions and masses.
        rgdict : dict
            Dictionary with keys ``"Rg"`` and ``"Rgstd"`` updated in
            place with running sums over frames.
        """
        coords = self.get_coords(self.current_frame)
        rgframe = []  # per-chain Rg values in this frame
        for a in self.chain_args.values():
            c = coords[a]
            mass = self.atom_mass[a]
            cm = CM(c,mass)
            r = c - cm
            dsq = np.sum(r*r,axis=1)
            rgframe.append( np.average(dsq,weights=mass))

        rgdict['Rg'] += np.mean(rgframe)
        rgdict['Rgstd'] += np.std(rgframe)
        return

    @staticmethod
    def chain_characteristics(self,chain_args,dlayers,chars):
        """Accumulate chain-shape characteristics binned by distance.

        Used as the per-frame kernel for
        :meth:`Analysis_Confined.calc_chain_characteristics`.

        Parameters
        ----------
        self : Analysis_Confined
            Provides geometry, masses and confinement helpers.
        chain_args : dict
            Mapping from chain id to atom index array.
        dlayers : sequence of tuple
            Distance intervals ``(d_min, d_max)``.
        chars : dict
            Mapping from characteristic name (e.g. ``"Rg2"``, ``"k2"``)
            to lists-of-lists that will be filled with per-layer
            values.
        """
        #1) translate the system
        frame = self.current_frame
        coords = self.get_coords(frame)
        box = self.get_box(frame)
        cs = self.get_particle_cm(coords)


        for j in chain_args:
            #find chain  center of mass
            c_ch = coords[chain_args[j]]
            at_mass_ch = self.atom_mass[chain_args[j]]
            ch_cm = CM(c_ch,at_mass_ch)

            #compute gyration tensor,rg,asphericity,acylindricity,end-to-end-distance
            Sm = np.zeros((3,3),dtype=float)
            Ree2, Rg2, k2, asph, acyl, Rgxx_plus_yy, Rgxx_plus_zz, Rgyy_plus_zz \
            = chain_characteristics_kernel(c_ch, at_mass_ch,ch_cm,Sm)

            Rg = Rg2**0.5
            local_dict = locals()
            #Assign values
            d =1e16
            for L in self.box_add(box):
                d = np.minimum(d,self.dfun(self,ch_cm.reshape(1,3),cs+L))
            for i,dl in enumerate(dlayers):
                if dl[0]< d[0] <=dl[1]:
                    for char in chars:
                        chars[char][i].append(local_dict[char])
                    break
        return

    @staticmethod
    def dihedrals_t(self,
                dih_ids, ids1, ids2, filters,  dihedrals_t, filt_per_t):
        """Evaluate dihedral angles for the current frame.

        Stores raw dihedral values under ``dihedrals_t`` and updates
        corresponding filters in ``filt_per_t``.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates and filter evaluation.
        dih_ids : ndarray of int
            Dihedral index quadruplets.
        ids1, ids2 : ndarray of int
            Atom indices used by the filters.
        filters : dict
            Filter specifications passed to :class:`Filters`.
        dihedrals_t : dict
            Dictionary updated with one array of dihedral values per
            time key.
        filt_per_t : dict
            Dictionary updated with filter masks per time key.
        """

        t0 = perf_counter()
        frame = self.current_frame
        coords = self.get_coords(frame)

        dih_val = np.empty(dih_ids.shape[0],dtype=float) # alloc
        dihedral_values_kernel(dih_ids,coords,dih_val)

        key = self.get_key()
        dihedrals_t[key] = dih_val.copy()

        del dih_val #deallocating for safety
        tm = perf_counter()


        filters_info = self.get_filters_info(filters, ids1 = ids1, ids2 = ids2,
        segmental_ids = dih_ids)

        filt_per_t[key] = Filter_Operations.calc_filters(filters, filters_info)

        tf = perf_counter()
        if frame ==1:
            logger.info('Dihedrals_as_t: Estimate time consuption --> Main: {:2.1f} %, Filters: {:2.1f} %'.format((tm-t0)*100/(tf-t0),(tf-tm)*100/(tf-t0)))
        return

    @staticmethod
    def coords_t(self,filters, ids, c_t,filt_per_t):
        """Store selected coordinates and associated filters for a frame.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates and filter evaluation.
        filters : dict
            Filter specifications passed to :class:`Filters`.
        ids : ndarray of int
            Atom indices whose coordinates are stored.
        c_t : dict
            Dictionary updated with coordinate arrays per time key.
        filt_per_t : dict
            Dictionary updated with filter masks per time key.
        """
        frame = self.current_frame
        coords = self.get_coords(frame)


        key = self.get_key()
        c_t[key] = coords[ids]

        filters_info = self.get_filters_info(filters, ids1=ids, ids2=ids)

        filt_per_t[key] = Filter_Operations.calc_filters(filters, filters_info)
        return


    @staticmethod
    def vects_t(self,ids1,ids2,filters,vec_t,filt_per_t):
        """Store bond/segment vectors and associated filters for a frame.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates and filter evaluation.
        ids1, ids2 : ndarray of int
            Indices of the two endpoints of each vector.
        filters : dict
            Filter specifications passed to :class:`Filters`.
        vec_t : dict
            Dictionary updated with vector arrays per time key.
        filt_per_t : dict
            Dictionary updated with filter masks per time key.
        """
        frame = self.current_frame
        coords = self.get_coords(frame)

        vec = coords[ids2,:] - coords[ids1,:]

        key = self.get_key()
        vec_t[key] = vec

        filters_info = self.get_filters_info(filters, ids1=ids1, ids2=ids2)
        filt_per_t[key] = Filter_Operations.calc_filters(filters, filters_info )
        return

    @staticmethod
    def confs_t(self,confs_t):
        """Collect instantaneous fractions and counts of conformations.

        Parameters
        ----------
        confs_t : dict
            Dictionary updated with per-frame statistics such as
            fractions (``"x_*"``) and counts (``"n_*"``) for trains,
            tails, loops, bridges and adsorbed chains.
        """
        frame = self.current_frame
        coords = self.get_coords(frame)
        box = self.get_box(frame)

        ads_chains, args_train, args_tail, args_loop, args_bridge =\
                                self.conformations()
        x = dict()
        ntot = args_train.shape[0] + args_tail.shape[0] +\
               args_loop.shape[0] + args_bridge.shape[0]
        for k in ['train','tail','loop','bridge']:
            args = locals()['args_'+k]
            x['x_'+k] = args.shape[0]/ntot
            x['n_'+k] = args.shape[0]
        x['x_ads_chains'] = ads_chains.shape[0]/len(self.chain_args)
        x['n_ads_chains'] = ads_chains.shape[0]


        key = self.get_key()
        confs_t[key] = x

        return

    @staticmethod
    def confs_t__length(self,confs_t):
        """Collect average contour lengths of conformational chunks.

        Parameters
        ----------
        confs_t : dict
            Dictionary updated with mean and standard deviation of
            contour lengths for each conformation.
        """
        frame = self.current_frame
        coords = self.get_coords(frame)

        ads_chains, args_train, args_tail, args_loop, args_bridge =\
                                self.conformations()
        x = dict()
        for args,lab in zip([args_train, args_tail, args_loop, args_bridge],
                        ['l_train','l_tail','l_loop','l_bridge']):
            connected_chunks = self.connected_chunks(args)
            lengths = [self.length_of_connected_chunks(list(ch),coords)
                       for ch in connected_chunks ]

            m = np.mean(lengths)
            std = np.std(lengths)
            x[lab] = m
            x[lab+'(std)'] = std
           #x[lab+'_lenghts'] = lengths

        key = self.get_key()

        confs_t[key] = x

        return

    @staticmethod
    def confs_t__size(self,confs_t):
        """Collect average sizes (in atoms) of conformational chunks.

        Parameters
        ----------
        confs_t : dict
            Dictionary updated with mean and standard deviation of
            sizes (in atoms) for each conformation.
        """

        ads_chains, args_train, args_tail, args_loop, args_bridge =\
                                self.conformations()
        x = dict()
        for args,lab in zip([args_train, args_tail, args_loop, args_bridge],
                        ['s_train','s_tail','s_loop','s_bridge']):
            connected_chunks = self.connected_chunks(args)
            sizes = [s.__len__() for s in connected_chunks]
            size_m = np.mean(sizes)
            size_std = np.std(sizes)
            x[lab] = size_m
            x[lab+'(std)'] = size_std
            #x[lab+'_sizes'] = sizes

        key = self.get_key()
        confs_t[key] = x

        return


    @staticmethod
    def confs_t__perchain(self,confs_t):
        """Collect per-chain fractions of atoms in each conformation.

        Parameters
        ----------
        confs_t : dict
            Dictionary updated with per-chain fractions of atoms in
            each conformational state.
        """
        frame = self.current_frame
        coords,box,d,cs = self.get_whole_frame_basics(frame)

        ads_chains, args_train, args_tail, args_loop, args_bridge =\
                                self.conformations()
        x = dict()
        for k in ['train','tail','loop','bridge']:
            args = locals()['args_'+k]
            x[k] =  [ np.count_nonzero( np.isin(a, args ) )/a.shape[0]
                                      for a in self.chain_args.values() ]


        key = self.get_key()
        confs_t[key] = x

        return

    @staticmethod
    def segCM_t(self,filters,segment_ids,ids1, ids2, vec_t,filt_per_t):
        """Store segment centres-of-mass relative to a reference point.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates, segment definitions and reference CM.
        filters : dict
            Filter specifications passed to :class:`Filters`.
        segment_ids : ndarray
            Segment definitions passed to :meth:`segs_CM`.
        vec_t : dict
            Dictionary updated with CM vectors per time key.
        filt_per_t : dict
            Dictionary updated with filter masks per time key.
        """

        frame = self.current_frame
        coords = self.get_coords(frame)

        seg_cm = self.segs_CM(coords,segment_ids)

        key = self.get_key()

        vec_t[key] =  seg_cm

        filters_info = self.get_filters_info(filters, relative_coords = seg_cm,
                                             ids1=ids1, ids2=ids2 )

        filt_per_t[key] = Filter_Operations.calc_filters(filters, filters_info)

        return

    @staticmethod
    def find_clusters_given_pair_distances(n,pd,dcut):
        """Identify clusters from pairwise distances and a cutoff.

        Parameters
        ----------
        n : int
            Number of objects (e.g. segments or centres of mass).
        pd : ndarray, shape (n*(n-1)/2,)
            Flattened upper-triangular array of pairwise distances.
        dcut : float
            Distance cutoff below which two objects are considered
            connected.

        Returns
        -------
        sizes : list of int
            Sizes of all identified clusters.
        sets : list of set of int
            Each set contains the indices belonging to one cluster.
        """
        k=0
        neibs = {i:set() for i in range(n)}
        for i in range(n):
            for j in range(i+1,n):
                if pd[k]<=dcut:
                    neibs[i].add(j)
                    neibs[j].add(i)
                k+=1

        args = set()

        all_args = set([i for i in range(n)])

        sci = {0,}
        sizes = []

        sets = []
        while len(args) != n:

            old_set = set()
            while (len(sci) != len(old_set)):
                old_set = sci.copy()
                for i in old_set:
                    sci = sci | neibs[i]

            sizes.append(len(sci))
            sets.append(sci)

            args = args | sci
            jfind = list(all_args - args)
            if len(jfind) ==0:
                continue

            sci = {jfind[0],}

        return sizes, sets

    @staticmethod
    def cluster_size_min(self,segmental_ids,dcut,distribution,clusters):
        """Compute cluster-size distribution using minimal segment distance.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates and box.
        segmental_ids : ndarray
            Segment index array passed to distance calculations.
        dcut : float
            Distance cutoff defining cluster connectivity.
        distribution : dict
            Dictionary updated per time key with a list of cluster
            sizes.
        clusters : dict
            Dictionary updated per time key with the cluster membership
            sets.
        """
        key = self.get_key()
        distribution[key] = dict()

        frame = self.current_frame
        coords = self.get_coords(frame)
        box = self.get_box(frame)

        n = len(segmental_ids)

        pd = np.empty(int(n*(n-1)/2),dtype=float)

        k=0
        for i in range(n):
            ci = coords[segmental_ids[i]]
            for j in range(i+1,n):
                cj = coords[segmental_ids[j]]
                mic = minimum_image_relative_coords(ci-cj,box)
                d = np.sum(mic*mic,axis=1)**0.5
                pd[k] = d.min()
                k+=1

        sizes,sets = coreFunctions.find_clusters_given_pair_distances(n,pd,dcut)

        distribution[key] = sizes
        clusters[key] = sets
        return

    @staticmethod
    def cluster_size_com(self,segmental_ids,dcut,distribution):
        """Compute cluster-size distribution using segment centres-of-mass.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates, box and :meth:`segs_CM`.
        segmental_ids : ndarray
            Segment index array passed to :meth:`segs_CM`.
        dcut : float
            Distance cutoff defining cluster connectivity.
        distribution : dict
            Dictionary updated per time key with a list of cluster
            sizes.
        """
        key = self.get_key()
        distribution[key] = dict()

        frame = self.current_frame
        coords = self.get_coords(frame)
        box = self.get_box(frame)
        seg_cm = self.segs_CM(coords,segmental_ids)
        n = len(segmental_ids)

        pd = np.empty(int(n*(n-1)/2),dtype=float)

        pair_dists(seg_cm,box,pd)

        sizes,sets = coreFunctions.find_clusters_given_pair_distances(n,pd,dcut)

        distribution[key] = sizes
        return

    @staticmethod
    def gofr_segments(self,bins,segment_ids,gofr):
        """Accumulate segment–segment pair distances into a :math:`g(r)` histogram.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates, box and :meth:`segs_CM`.
        bins : ndarray
            Radial bin edges.
        segment_ids : ndarray
            Segment definitions.
        gofr : ndarray
            Histogram array updated in place with pair counts per bin.
        """
        frame = self.current_frame
        coords = self.get_coords(frame)
        box = self.get_box(frame)
        seg_cm = self.segs_CM(coords,segment_ids)
        n = len(seg_cm)

        pd = np.empty(int(n*(n-1)/2),dtype=float)

        pair_dists(seg_cm,box,pd)

        pd = pd[pd<=bins.max()]

        numba_bin_count(pd,bins,gofr)

        return

    @staticmethod
    def gofr_pairs(self, ids1, ids2, bins, gofr):
        """Accumulate pair distances between two atom sets into g(r) using chunking to save memory."""
        """Accumulate pair distances between two atom sets into :math:`g(r)`.

        Parameters
        ----------
        self : Analysis or Analysis_Confined
            Provides coordinates and box.
        ids1, ids2 : ndarray of int
            Atom indices defining the two sets whose pair distances are
            considered.
        bins : ndarray
            Radial bin edges.
        gofr : ndarray
            Histogram array updated in place with pair counts per bin.
        """
        frame = self.current_frame
        coords = self.get_coords(frame)
        box = self.get_box(frame)

        # We will process 10 million pairs at a time. 
        # This uses ~250 MB of RAM instead of 160+ GB!
        chunk_size = 10_000_000 
        total_pairs = len(ids1)
        
        for start in range(0, total_pairs, chunk_size):
            end = min(start + chunk_size, total_pairs)
            
            # 1. Grab just a small chunk of coordinates
            c1_chunk = coords[ids1[start:end]]
            c2_chunk = coords[ids2[start:end]]
            
            # 2. Calculate relative coordinates and distances for ONLY this chunk
            relc = minimum_image_relative_coords(c2_chunk - c1_chunk, box)
            pd = np.sum(relc * relc, axis=1)**0.5
            
            # 3. Filter by dmax
            pd = pd[pd <= bins.max()]
            
            # 4. Add this chunk's distances to the main histogram
            numba_bin_count(pd, bins, gofr)
            
            # (Optional) Print progress for the first frame to reassure you it's working
            #if frame == 0 and end % 500_000_000 == 0:
            #   print(f"DEBUG: Frame 0 - Processed {end}/{total_pairs} pairs...", flush=True)

        return        
