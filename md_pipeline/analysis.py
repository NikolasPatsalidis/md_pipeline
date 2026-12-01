"""Analysis, Analysis_Confined and Analysis_Crystals.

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
from .filters import *


class Analysis(Topology):
    """Base analysis class for unconfined polymer / molecular systems.

    This class extends :class:`Topology` with routines for reading
    trajectories, initialising connectivity/angle/dihedral information
    from topology files, and looping over frames to compute structural
    and dynamical properties.

    Parameters
    ----------
    topol_file : str
        Path to the topology / coordinate file (e.g. GROMACS .gro
        or custom .dat) used to initialise atom-level information.
    connectivity_info : str or list
        Connectivity description, typically one or more GROMACS
        .itp files or an equivalent .dat file (for LAMMPS). Bonds from
        these files are used to infer angles and dihedrals.
    memory_demanding : bool, optional
        If ``True``, frames are not stored in memory during
        analysis but read from disk on demand.
    **kwargs
        Additional options controlling how the topology and
        trajectories are interpreted. Common keys include:

        * ``types_from_itp`` (bool): if ``True`` and atom types
          differ between ``topol_file`` and ``connectivity_info``,
          the types from the ``.itp`` files are kept.
        * ``fftop`` (str): optional path to a force-field topology
          file used to supplement parameters.
        * ``key_method`` (str): name of the method (without the
          ``"get_"`` / ``"key"`` suffix) used to generate frame
          keys, e.g. ``"time"`` for :meth:`get_timekey`.
        * ``round_dec`` (int): number of decimal digits used when
          rounding time/extension keys.

    Notes
    -----
    The analysis object is initialized with a topology file and
    connectivity information. The topology file defines the initial
    configuration, while the connectivity information is used to
    infer angles and dihedrals. Additional options can be passed to
    control the interpretation of the topology and trajectories.
    """

    def __init__(self,
                 topol_file, # gro/trr/dat for now
                 connectivity_info, #itp #dat,
                 reference_point_method= 'origin',
                 memory_demanding=False,
                 **kwargs):
        """Construct an analysis object from topology and connectivity.

        Parameters
        ----------
        topol_file : str
            Coordinate / topology file that defines the initial
            configuration (e.g. .gro (GROMACS), or .dat (LAMMPS)).
        connectivity_info : str or list
            Connectivity description, typically one or more GROMACS
            .itp files or an equivalent .dat file. Bonds from
            these files are used to infer angles and dihedrals.
        reference_point_method,
            Sets the reference_point for relative distance calculations used to identify different populations.
                Options:
                - 'origin' (str): gets the origin 0, 0 , 0
                - 'center' (str): sets the box center as reference
                -  'molecule name' (str): sets the molecule(s)' center of mass as the reference point
                - molecule id (int): sets the molecule's with that id center of mass as the reference
                - atom id (int): sets the atom with that id as the reference
        memory_demanding : bool, optional
            If ``True``, frames are not stored in memory during
            analysis but read from disk on demand.
        **kwargs
            Additional options controlling how the topology and
            trajectories are interpreted. Common keys include:

            * ``types_from_itp`` (bool): if ``True`` and atom types
              differ between ``topol_file`` and ``connectivity_info``,
              the types from the ``.itp`` files are kept.
            * ``fftop`` (str): optional path to a force-field topology
              file used to supplement parameters.
            * ``key_method`` (str): name of the method (without the
              ``"get_"`` / ``"key"`` suffix) used to generate frame
              keys, e.g. ``"time"`` for :meth:`get_timekey`.
            * ``round_dec`` (int): number of decimal digits used when
              rounding time/extension keys.
        """
        #t0 = perf_counter()
        self.topol_file = topol_file
        self.connectivity_info = connectivity_info
        self.connectivity_file = connectivity_info
        self.kwargs = kwargs
        self.memory_demanding = memory_demanding
        self.reference_point_method = reference_point_method

        self.timeframes = dict()

        if 'types_from_itp' in kwargs:
            self.types_from_itp = kwargs['types_from_itp']
        else:
            self.types_from_itp = True

        if 'fftop' in kwargs:
            self.fftop = kwargs['fftop']

        if 'key_method' not in kwargs:
            self.key_method = 'get_timekey'
        else:
            self.key_method = 'get_' + kwargs['key_method'] + 'key'

        if 'round_dec' not in kwargs:
            self.round_dec = 7
        else:
            self.round_dec = kwargs['round_dec']
        False_defaults = ['refine_dihedrals','refine_angles','bytype']
        for nm in False_defaults:
            if nm not in kwargs:
                setattr(self,nm,False)
            else:
                if type(kwargs[nm]) is not bool:
                    raise ValueError('{:s} must be either True or False (Default)'.format(nm))
                setattr(self,nm,kwargs[nm])

        self.read_topology()
        self.topology_initialization()

        if self.types_from_itp and hasattr(self,'molecule_map') and self.topol_file[-4:] =='.gro':
            self.correct_types_from_itp()

        self.timeframes = dict() # we will store the coordinates,box,step and time here

        #tf = perf_counter()-t0
        #ass.print_time(tf,inspect.currentframe().f_code.co_name)

        return



    def topology_initialization(self,reinit=False):
        """Derive connectivity, angles and dihedrals and cache helpers.

        When called for the first time this method:

        * builds neighbour lists,
        * finds all angles and dihedrals implied by the connectivity,
        * constructs sorted connectivity arrays for efficient lookups,
        * identifies per-residue and per-chain atom index ranges.

        If ``reinit`` is ``True`` the connectivity-related attributes
        are reset first before recomputing.
        """
        t0 = perf_counter()
        ## We want masses into numpy array
        if reinit:
            self.connectivity = dict()
            self.neibs = dict()
            self.angles = dict()
            self.dihedrals = dict()
            self.find_locGlob()

            # Build connectivity graph and derived angle/dihedral lists
        if reinit:
            self.find_neibs()
            self.find_angles()
            self.find_dihedrals()
        #Find the ids (numpy compatible) of each type and store them
        else:
            self.find_neibs()


        self.dict_to_sorted_numpy('connectivity') # sort connectivity for vectorized coreFunctions

        self.find_args_per_residue(np.ones(self.mol_ids.shape[0],dtype=bool),'molecule_args')
        self.find_args_per_residue(np.ones(self.mol_ids.shape[0],dtype=bool),'chain_args')
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)

        return


    def box_variance(self):
        """Estimate variance of the simulation box dimensions.

        The mean box lengths are first obtained from :meth:`box_mean`
        and then the per-frame squared deviations are accumulated via
        the ``"box_var"`` core function.

        Returns
        -------
        ndarray, shape (3,)
            Variances of the box lengths along ``x``, ``y`` and ``z``.
        """
        t0 = perf_counter()
        box_var = np.zeros(3)
        box_mean = self.box_mean()
        args = (box_var,box_mean**2)
        nframes = self.loop_trajectory('box_var', args)  # accumulate squared deviations over all frames
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return box_var/nframes

    def frame_closer_tobox(self,target_box):
        """Find the frame whose box is closest to ``target_box``.

        Parameters
        ----------
        target_box : array_like, shape (3,)
            Target box lengths used as reference.

        Returns
        -------
        int
            Index of the frame whose box has the smallest Euclidean
            distance to ``target_box``.
        """
        mind = 10**9  # running minimum distance to target_box
        with self.traj_opener(*self.traj_opener_args) as ofile:
            t0 = perf_counter()
            nframes=0
            while(self.read_from_disk_or_mem(ofile, nframes)):  # sequentially stream frames
                box=self.timeframes[nframes]['boxsize']
                d = np.dot(target_box-box,target_box -box)**0.5
                if d < mind:
                    mind = d
                    frame_min = nframes
                if self.memory_demanding:
                    del self.timeframes[nframes]
                nframes+=1
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return frame_min
    def loop_trajectory(self,fun,args):
        """Loop over all frames and call a core function on each.

        This is a generic wrapper around the time-integration logic.
        A function from :class:`coreFunctions` is looked up by name and
        called for each frame with ``self`` and ``args`` as arguments.

        Depending on ``memory_demanding`` the frames are either read
        from disk on the fly or taken from ``self.timeframes``.

        Parameters
        ----------
        fun : str
            Name of the function in :class:`coreFunctions` to call.
        args : tuple
            Positional arguments forwarded to the core function.

        Returns
        -------
        int
            Number of frames processed.
        """

        funtocall = getattr(coreFunctions,fun)  # resolve core kernel once by name

        if len(self.timeframes) == 0 or self.memory_demanding:
            # streaming: frames outside stream_window (start, end) are read but not used
            start, end = getattr(self, 'stream_window', (None, None))
            start = 0 if start is None else start
            with self.traj_opener(*self.traj_opener_args) as ofile:
                frame = 0
                nframes = 0
                while end is None or frame < end:
                    if not self.read_from_disk_or_mem(ofile, frame):  # stream from disk frame by frame
                        break
                    if frame >= start:
                        self.current_frame = frame
                        funtocall(self,*args)
                        nframes += 1
                    if self.memory_demanding:
                        del self.timeframes[frame]
                    frame += 1
        else:
            nframes = self.loop_timeframes(funtocall,args)  # operate on in-memory cache
        del self.current_frame
        return nframes

    def loop_timeframes(self,funtocall,args):
        """Apply a function to all frames stored in memory.

        Parameters
        ----------
        funtocall : callable
            Function taking ``(self, *args)``.
        args : tuple
            Arguments forwarded to ``funtocall``.
        """
        for frame in self.timeframes:
            self.current_frame = frame
            funtocall(self,*args)
        nframes = len(self.timeframes)
        return nframes

    @property
    def first_frame(self):
        """Index of the first frame available for analysis."""
        if not self.memory_demanding:
            return list(self.timeframes.keys())[0]
        else:
            start = getattr(self, 'stream_window', (None, None))[0]
            return 0 if start is None else start

    def cut_timeframes(self,num_start=None,num_end=None):
        """Restrict the in-memory trajectory to a frame window.

        Parameters
        ----------
        num_start : int or None, optional
            First frame index to keep. If ``None`` the beginning of the
            trajectory is used.
        num_end : int or None, optional
            Last frame index to keep (exclusive). If ``None`` all
            remaining frames are kept.
        """
        if num_start is None and num_end is None:
            raise Exception('Give either a number to cut from the start or from the end for the timeframes dictionary')
        if num_start is not None:
            i1 = num_start
        else:
            i1 =0
        if num_end is not None:
            i2 = num_end
        else:
            i2 = len(self.timeframes)
        new_dict = ass.dict_slice(self.timeframes,i1,i2)
        if len(new_dict) ==0:
            raise Exception('Oh dear you have cut all your timeframes from memory')

        self.timeframes = new_dict
        return

    def reference_displacement(self, coords, rf, box):
        """Positions relative to the reference point, independent of how the coordinates
        are given (wrapped, whole or no-jump):
          reference 'origin'  -> wrapped into the box, 0 <= r < L (distances from the box corner)
          any other reference -> minimum image, -L/2 <= r < L/2 (the nearest image of the
                                 reference: particle, molecule, box centre, point)
        """
        r = coords - rf
        m = self.reference_point_method
        if isinstance(m, str) and m == 'origin':
            return r % box
        return r - box*np.round(r/box)

    def get_filters_info(self,filters,relative_coords=None,
        ids1= None, ids2=None, segmental_ids=None, mol_name=None):

        """Build the ``additional_info`` dictionary consumed by :class:`Filters`.

        This helper centralizes all per-frame quantities needed by the filter
        functions (e.g. relative coordinates, segment definitions).

        Parameters
        ----------
        filters : dict
            Filter specification dict passed to :func:`Filter_Operations.calc_filters`.
            Only the keys present in this dict are used to decide what information
            to compute and include.
        relative_coords : ndarray, optional
            Precomputed relative coordinates to use for spatial filters.
            Shape must be ``(N, 3)``.
        ids1, ids2 : array_like of int, optional
            Vector end-point atom indices.
            If provided and spatial filters are requested, the mid-points are used
            to build ``relative_coords``.
        segmental_ids : array_like, optional
            Segment definitions, typically shape ``(n_segments, seg_size)``.
            If needed and not provided, they are resolved via:

            - cached ``self.stored_segmental_ids`` (if available), else
            - ``self.find_segmental_ids(ids1, ids2)`` when ``ids1``/``ids2`` are given, else
            - ``self.find_general_ids(mol_name)`` when ``mol_name`` is given.
        mol_name : str, optional
            Molecule name used as a fallback to define segments when needed.

        Returns
        -------
        dict
            Dictionary passed as ``additional_info`` into filter functions.

            Possible keys:

            - ``"relative_coords"``: (N, 3) float array
            - ``"ids1"``, ``"ids2"``: (N,) int arrays
            - ``"segmental_ids"``: segment definitions
            - ``"obj"``: ``self`` (analysis object)
        """

        def get_segmental_ids():
            nonlocal segmental_ids
            if segmental_ids is None:
                if hasattr(self, 'stored_segmental_ids'):
                    segmental_ids = self.stored_segmental_ids
                else:
                    if ids1 is not None and ids2 is not None:
                        segmental_ids = self.find_segmental_ids(ids1, ids2)
                    elif mol_name is not None:
                        segmental_ids = self.find_general_ids(mol_name)
                    else:
                        raise Exception('filters cannot be computed:\n Segments are not provided and cannot be defined, neither found stored\n--> Check Code Implementation')
                    self.stored_segmental_ids = segmental_ids
            return segmental_ids

        filters_info = dict()

        spatial = ('x', 'y', 'z', 'space', 'x_pbc', 'y_pbc', 'z_pbc', 'space_pbc')
        if any(f in filters for f in spatial):

            coords = self.get_coords(self.current_frame)
            rf = self.get_reference_point(self.current_frame)
            box = self.get_box(self.current_frame)

            # relative_coords: coordinates as given minus the reference, no periodic boundaries
            # ('x', 'y', 'z', 'space'); with no-jump coordinates this follows the continuous
            # trajectory, as needed for diffusion (MSD, TSD, conductivity, Fs).
            # relative_coords_pbc: periodic boundaries applied ('x_pbc', ...): where the entity
            # is in the box (wrapped for reference 'origin', nearest image of the reference otherwise).
            # Only the population membership depends on this; the correlated data
            # (vectors, coordinates, centres of mass) are never modified.
            if relative_coords is not None:
                relc = relative_coords
                relc_pbc = relative_coords
            elif ids1 is not None and ids2 is not None:
                relc = 0.5*(coords[ids1] + coords[ids2]) - rf
                # mid-point of each vector, from its first atom along the minimum-image vector
                r12 = coords[ids2] - coords[ids1]
                mid = coords[ids1] + 0.5*(r12 - box*np.round(r12/box))
                relc_pbc = self.reference_displacement(mid, rf, box)
            else:
                segmental_ids = get_segmental_ids()
                cm = self.segs_CM(coords, segmental_ids)
                relc = cm - rf
                relc_pbc = self.reference_displacement(cm, rf, box)
            filters_info['relative_coords'] = relc
            filters_info['relative_coords_pbc'] = relc_pbc

        if ('conformations' in filters) or ('bonds_to_train' in filters) or ('bonds_to_non_train' in filters):
            filters_info['ids1'] = ids1
            filters_info['ids2'] = ids2
            filters_info['obj'] = self

        if 'adsorption' in filters:

            segmental_ids = get_segmental_ids()

            filters_info['segmental_ids'] = segmental_ids
            filters_info['obj'] = self

        return filters_info

    def calc_atomic_coordination(self,maxdist,type1,type2):
        """Compute atomic coordination numbers between two atom types.

        For each atom of ``type1`` the number of neighbours of
        ``type2`` within ``maxdist`` is counted for every frame and
        then averaged over the trajectory.

        Parameters
        ----------
        maxdist : float
            Cutoff distance defining a neighbour.
        type1, type2 : str or iterable of str
            Atom types that define the central atoms (``type1``) and
            neighbours (``type2``).

        Returns
        -------
        dict
            Single-key dictionary mapping ``"type1-type2"`` to a
            1D NumPy array of average coordination numbers for each
            ``type1`` atom.
        """
        t0 = perf_counter()
        def find_args_of_type(types):  # resolve atom indices for one or more types
            if not ass.iterable(types):
                types = [types]
            ids = np.array([],dtype=int)
            for ty in types:
                a1 = np.where([self.at_types==ty])[1]
                ids = np.concatenate((ids,a1))
            ids = np.unique(ids)
            return ids

        args1 = find_args_of_type(type1)
        args2 = find_args_of_type(type2)


        coordination = np.zeros(args1.shape[0])
        args = (maxdist,args1,args2,coordination)

        nframes = self.loop_trajectory('atomic_coordination',args)  # accumulate neighbours per frame

        coordination/=nframes  # time-average coordination per central atom
        def tkey(ty):
            if ass.iterable(ty):
                k = '_'.join(ty)
            else:
                k = ty
            return k

        key ='-'.join([tkey(type1),tkey(type2)])

        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return {key:coordination}

    def find_q(self,dmin,dq,dmax,direction):
        """Generate a set of :math:`q` vectors for structure-factor calculations.

        Parameters
        ----------
        dmin, dmax : float
            Minimum and maximum magnitude of :math:`q`.
        dq : float
            Increment in :math:`|q|`.
        direction : array_like or None
            If ``None`` an isotropic distribution of directions is
            approximated; otherwise a 3D vector that defines a single
            preferred direction for :math:`q`.

        Returns
        -------
        ndarray
            Array of shape ``(n_q, 3)`` containing the :math:`q`
            vectors used in :meth:`calc_Sq`.
        """
        qmag = np.arange(dmin,dmax+dq,dq)  # magnitudes of q

        if direction is None:
            # Approximate isotropic sampling by distributing magnitude equally on all axes
            q = np.array([np.ones(3)*qm**(1/3) for qm in qmag] )
        else:
            if len(direction)!=3:
                raise Exception('Wrong direction vector')
            d = np.array([di for di in direction],dtype=float)
            dm = np.sum(d*d)**0.5
            d/=dm  # normalise direction to unit vector
            q = np.array([d*qm for qm in qmag])  # scale unit direction by each |q|

        return q

    def calc_Sq(self,qmin,dq,qmax,direction=None,ids=None):
        """Compute the static structure factor :math:`S(q)` from coordinates.

        Parameters
        ----------
        qmin, qmax : float
            Minimum and maximum magnitude of the scattering vector.
        dq : float
            Increment in :math:`|q|`.
        direction : array-like or None, optional
            If ``None`` an isotropic distribution of :math:`q`
            vectors is used; otherwise a 3D direction vector defining
            the orientation of :math:`q`.
        ids : ndarray or None, optional
            Optional subset of atom indices to include. For
            :class:`Analysis_Confined` the default is the polymer atoms.

        Returns
        -------
        dict
            Dictionary with keys ``"q"`` (array of q-vectors) and
            ``"Sq"`` (ctsponding structure factor values).
        """
        t0 = perf_counter()
        if isinstance(self,Analysis_Confined):
            ids = self.polymer_ids
        q = self.find_q(qmin,dq,qmax,direction)  # construct q-vectors grid
        Sq = np.zeros(q.shape[0],dtype=float)  # accumulator over frames
        args =(q,Sq,ids)
        nframes = self.loop_trajectory('Sq',args)  # call core kernel for each frame
        Sq/=nframes  # normalize by number of frames
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return {'q':q,'Sq':1+Sq}

    def calc_Sq_byInverseGr(self,dr,dmax,dq,qmax,
                            qmin=0,
                            ids=None,direction=None,intra=False,inter=False):
        """Compute :math:`S(q)` via Fourier transform of :math:`g(r)`.

        The pair distribution :math:`g(r)` is first obtained from
        :meth:`calc_pair_distribution` and then transformed to
        :math:`S(q)` using the appropriate 1D/2D/3D Fourier kernel
        depending on ``direction``.

        Parameters
        ----------
        dr : float
            Bin width in real space.
        dmax : float
            Maximum real-space distance.
        dq : float
            Increment in :math:`|q|`.
        qmax : float
            Maximum :math:`|q|` value.
        qmin : float, optional
            Minimum :math:`|q|` value, default is 0.
        ids : unused
            Present for API consistency; selection is handled via
            ``type1``, ``type2`` and ``intra``/``inter`` in
            :meth:`calc_pair_distribution`.
        direction : {None, 'xy', 'z'}, optional
            When ``None`` a full 3D transformation is used. ``'xy'``
            uses a 2D kernel appropriate for planar averaging and
            ``'z'`` performs a 1D transform.
        intra, inter : bool, optional
            Passed through to :meth:`calc_pair_distribution` to select
            intra- or inter-molecular pairs.

        Returns
        -------
        dict
            The dictionary returned by :meth:`calc_pair_distribution`
            extended with keys ``"Sq"`` and ``"q"``.
        """
        def Fourier3D(q,r,gr,rho):  # isotropic 3D transform of g(r)

            Sq = np.zeros(q.shape[0])
            for i in range(q.shape[0]):
                Sq[i] = simpson((gr-1)*r*np.sin(q[i]*r)/q[i],r)
            return 1+4*np.pi*rho*Sq
        def Fourier2D(q,r,gr,rho):

            Sq = np.zeros(q.shape[0])
            for i in range(q.shape[0]):
                Sq[i] = simpson((gr-1)*np.sin(q[i]*r)/q[i],r)
            return 1+np.pi*rho*Sq
        def Fourier1D(q,r,gr,rho):

            Sq = np.zeros(q.shape[0])
            for i in range(q.shape[0]):
                Sq[i] = simpson((gr-1)*np.sin(q[i]*r)/(q[i]*r),r)
            return 1+rho*Sq

        # Step 1: obtain g(r) and density from the pair-distribution routine
        res = self.calc_pair_distribution(dr,dmax,None,None,intra,inter)

        q =np.arange(qmin+dq,qmax+dq,dq)
        d = res['d']
        g = res['gr']
        rho = res['far_rho']
        box = self.box_mean()
        # Step 2: choose appropriate Fourier kernel based on requested projection
        if direction is None or direction =='':
            Sq = Fourier3D(q,d,g,rho)
        elif direction =='xy':
            Sq = Fourier2D(q,d,g,rho*box[2])
        elif direction =='z':
            Sq = Fourier1D(q,d,g,rho*box[1]*box[0])

        res['Sq'] = Sq
        res['q'] = q
        return res

    def calc_internal_distance(self,n,filters=dict()):
        """Distance between atoms separated by ``n`` bonds along a chain.

        Parameters
        ----------
        n : int
            Chemical separation along the chain (1, 2, 3, ...).
        filters : dict, optional
            Optional filter definitions used in
            :meth:`calc_vectors_t` to restrict the population.

        Returns
        -------
        dists_t : dict
            Mapping time -> array of internal distances.
        filt_t : dict
            Mapping time -> boolean mask describing which segments
            were included.
        """
        vect,filt_t = self.calc_vectors_t(n,filters=filters)
        # Convert per-frame bond vectors into Euclidean distances
        dists_t =  {t:np.sum(v*v,axis=1)**0.5 for t,v in vect.items()}
        return dists_t,filt_t

    def list_molecule_ids(self,mol):
        """Group atom indices by molecule for a given species.

        Parameters
        ----------
        mol : str
            Molecule name (as stored in ``self.mol_names``).

        Returns
        -------
        list of ndarray
            List where each element contains the atom indices belonging
            to one molecule of type ``mol``.
        """
        mf = self.mol_names == mol
        ids = self.at_ids[mf]
        this_mol_ids = self.mol_ids[mf]
        molecule_ids = []

        for mid in np.unique(this_mol_ids):
            molecule_ids.append( ids[ this_mol_ids == mid ] )
        return molecule_ids

    def calc_cluster_size_t(self,mol,dcut,method='min',mol2=None):
        """Cluster-size statistics as a function of time.

        Parameters
        ----------
        mol : str
            Name of the molecule species used to define clusters.
        dcut : float
            Distance cutoff used when deciding whether two segments
            belong to the same cluster.
        method : {"com", "min"}, optional
            Distance metric used for clustering (centre-of-mass vs
            minimum distance).
        mol2 : str or None, optional
            Reserved for future use (second species).

        Returns
        -------
        dict
            Rich dictionary containing time series of cluster-size
            distributions, summary statistics (mean/std/max), and
            auxiliary debugging information.
        """
        t0 = perf_counter()
        available_methods = ['com','min']
        if method not in available_methods:
            raise ValueError('Uknown method {:s} --> choose from {:}'.format(method,available_methods))
        ty_trick = self.at_types[self.mol_names == mol][0]
        topol_vector = ' '.join([ty_trick,ty_trick])
        ids1,ids2 = self.find_vector_ids(topol_vector)  # segment endpoints for this molecule type

        segmental_ids = self.find_segmental_ids(ids1, ids2)  # map segments back to chain topology

        maptomols = dict()
        for i,seg in enumerate(segmental_ids):  # map each segment index to its unique parent molecule id
            un = np.unique(self.mol_ids[seg])
            if un.shape[0] != 1:
                raise Exception('Segmental ids do not give a unique molecule value --> {}'.format(un))
            maptomols[i] = un[0]

        distribution = dict()  # per-frame lists of cluster sizes
        clusters = dict()      # optional detailed cluster membership per frame
        args = (segmental_ids,dcut,distribution,clusters)

        nframes = self.loop_trajectory('cluster_size'+'_'+method,args)  # build per-frame cluster lists and distributions

        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)

        data = dict()

        data['debugging'] = {'maptomols':maptomols}

        data['clusters'] = clusters
        data['time'] = np.array(list(distribution.keys()))/1000
        data['cluster-mean'] = np.array([np.mean(v) for v in distribution.values()])  # mean size vs time
        data['cluster-std'] = np.array([np.std(v) for v in distribution.values()])   # size fluctuations vs time
        data['cluster-maxsize'] = np.array([np.max(v) for v in distribution.values()])  # largest cluster per frame



        sizes = []  # flatten all per-frame cluster sizes into a single array
        for v in distribution.values():
            sizes.extend(v)
        sizes = np.array(sizes)
        data['sizes'] = sizes

        maxsize = sizes.max()

        data['nc'] = np.arange(1,maxsize+1,1,dtype=int)

        counts = np.array([np.count_nonzero(sizes == j) for j in range(1,maxsize+1) ])  # histogram over global cluster sizes

        data['counts'] = counts
        data['counts/n'] = counts/len(segmental_ids)
        data['clustersize-distribution'] = counts/np.sum(counts)
        data['molecule-distribution'] = data['nc']*data['clustersize-distribution']/np.sum(data['nc']*data['clustersize-distribution'])

        data['probclust-time'] = dict()
        data['probmol-time'] = dict()
        nc = data['nc']
        for k,v in distribution.items():  # build time-resolved probability distributions
            v = np.array([np.count_nonzero(np.array(v) == j) for j in nc ])
            data['probclust-time'][k] = v
            data['probmol-time'][k] = nc*v/np.sum(v*nc)

        data.update( {'probmol-{:d}-time'.format(j) : ass.numpy_values(data['probmol-time'])[:,i] for i,j in enumerate(nc)} )

        return data

    def calc_segmental_pair_distribution(self,binl,dmax,topol_vector,far_region=0.8):
        """Segmental pair distribution function between bonded segments.

        Parameters
        ----------
        binl : float
            Bin width for the distance histogram.
        dmax : float
            Maximum distance considered.
        topol_vector : str
            Topology vector string describing which atom types form the
            segmental bonds (e.g. ``"C C"``).
        far_region : float, optional
            Fraction of the tail region used to normalise ``g(r)``.

        Returns
        -------
        dict
            Pair-distribution information as returned by
            :meth:`normalize_gofr`.
        """
        t0 = perf_counter()

        ids1,ids2 = self.find_vector_ids(topol_vector)

        segmental_ids = self.find_segmental_ids(ids1, ids2)  # group vector ends into segments

        bins = np.arange(0,dmax+binl,binl)
        gofr = np.zeros(bins.shape[0]-1,dtype=float)
        args = (bins,segmental_ids,gofr)

        nframes = self.loop_trajectory('gofr_segments', args)  # fill gofr histogram from all frames

        gofr/=nframes



        n1 = len(segmental_ids)/2 # number of unique segments (ids appear twice)
        n = int((len(segmental_ids)-1)*n1)

        pair_distribution = self.normalize_gofr(bins,gofr,n,n1,far_region,dmax)  # normalise histogram into g(r)
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return pair_distribution

    def get_ids_based_on_atomtype(self,ty):
        if ty is None:
            ids = self.at_ids.copy()
        elif ass.iterable(ty):
            f =  self.at_types == ty[0]
            for i in range(1,len(ty)):
                f = np.logical_or(f, self.at_types == ty[i])
                ids = self.at_ids[f].copy()
        elif type(ty) is str:
            ids = self.at_ids[self.at_types==ty].copy()
        else:
            raise ValueError('uknown way to find ids')
        return ids
    
    def find_gr_pairs(self,ty1,ty2,intra=False,inter=False):
        """Select atom pairs to be used in :math:`g(r)` calculations.

        Parameters
        ----------
        ty1, ty2 : str or None
            Atom types defining the two members of each pair. ``None``
            selects all atom types on that side.
        intra : bool, optional
            If ``True``, keep only intra-molecular pairs (same
            ``mol_id``).
        inter : bool, optional
            If ``True``, keep only inter-molecular pairs (different
            ``mol_id``).

        Returns
        -------
        ids1, ids2 : ndarray of int
            Arrays of atom indices representing the first and second
            partner of each pair.
        n1 : int
            Number of reference atoms (``len(ids1)`` before pairing).
        n : int
            Total number of pairs after filtering.
        """
        if inter and intra:
            raise ValueError('Cannot demand both intra and inter pairs at the same time')

        ids1 = self.get_ids_based_on_atomtype(ty1)
        ids2 = self.get_ids_based_on_atomtype(ty2)

        print(f"DEBUG: Vectorizing {len(ids1)} x {len(ids2)} pairs...", flush=True)

        # 1. Build all distinct (i,j) pairs using Memory-Efficient NumPy
        # np.repeat and np.tile avoid Python list overhead completely
        i_idx = np.repeat(ids1, len(ids2))
        j_idx = np.tile(ids2, len(ids1))

        # 2. Filter out self-correlations (i != j)
        mask = (i_idx != j_idx)
        i_idx = i_idx[mask]
        j_idx = j_idx[mask]

        # 3. Vectorized Intra / Inter molecular filtering
        if intra:
            print("DEBUG: Filtering for INTRA-molecular pairs...", flush=True)
            # Keep pairs where molecule IDs are exactly the same
            mol_mask = (self.mol_ids[i_idx] == self.mol_ids[j_idx])
            i_idx = i_idx[mol_mask]
            j_idx = j_idx[mol_mask]

        if inter:
            print("DEBUG: Filtering for INTER-molecular pairs...", flush=True)
            # Keep pairs where molecule IDs are different
            mol_mask = (self.mol_ids[i_idx] != self.mol_ids[j_idx])
            i_idx = i_idx[mol_mask]
            j_idx = j_idx[mol_mask]

        print(f"DEBUG: find_gr_pairs finished successfully. Total pairs: {len(i_idx)}", flush=True)

        return i_idx, j_idx, len(ids1), len(i_idx)
        #The above function is corrected/edited !!!#

    def calc_pair_distribution(self,binl,dmax,type1=None,type2=None,intra=False,inter=False,
                               far_region=0.8):
        """Compute the radial pair-distribution function :math:`g(r)`.

        This routine accumulates a histogram of pair distances between
        atoms of type ``type1`` and ``type2`` over all frames and
        normalises it to obtain :math:`g(r)`, coordination numbers and
        number densities.

        Parameters
        ----------
        binl : float
            Bin width for the distance histogram.
        dmax : float
            Maximum distance up to which the distribution is computed.
        type1, type2 : str or None, optional
            Atom types defining the pair distribution. If one of them is
            ``None`` the other type is correlated with *all* atoms. If both
            are ``None`` the distribution is computed between all atoms.
        intra : bool, optional
            If ``True``, include only *intra*-molecular pairs.
        inter : bool, optional
            If ``True``, include only *inter*-molecular pairs.
        far_region : float, optional
            Fraction of ``dmax`` that defines the "bulk-like" tail
            (``(far_region * dmax, dmax)``) used to estimate the asymptotic
            number density for normalisation.

        Returns
        -------
        dict
            Dictionary with keys such as ``"d"`` (bin centres),
            ``"gr"`` (pair-distribution function), ``"coordination"``,
            and several auxiliary densities as produced by
            :meth:`normalize_gofr`.

        Notes
        -----
        Use :meth:`find_gr_pairs` to pre‑select pairs and
        :meth:`normalize_gofr` to post‑process the raw histogram.
        """
        t0 = perf_counter()
        print("DEBUG: Starting find_gr_pairs...", flush=True)

        bins = np.arange(0,dmax+binl,binl)
        gofr = np.zeros(bins.shape[0]-1,dtype=float)

        ids1,ids2, n1 ,n = self.find_gr_pairs(type1,type2,intra,inter)
        print(f"DEBUG: find_gr_pairs finished. Found {len(ids1)} pairs.", flush=True)

        args = (ids1,ids2,bins,gofr)

        nframes = self.loop_trajectory('gofr_pairs', args)


        gofr/=nframes  # time-average raw pair counts over all frames

        pair_distribution = self.normalize_gofr(bins,gofr,n,n1,far_region,dmax)
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return pair_distribution

    @staticmethod
    def normalize_gofr(bins,gofr,n,n1,far_region,dmax):
        """Normalise a raw pair-distance histogram.

        Parameters
        ----------
        bins : ndarray
            Array of histogram bin edges.
        gofr : ndarray
            Raw pair counts per bin accumulated over all frames.
        n : int
            Total number of contributing pairs.
        n1 : int
            Number of reference atoms (those counted as ``type1``).
        far_region : float
            Fraction of ``dmax`` used to define the region where the
            density is assumed to be bulk‑like.
        dmax : float
            Maximum distance considered in the histogram.

        Returns
        -------
        dict
            Dictionary containing bin centres (``"d"``), raw counts,
            shell volumes, number densities, coordination numbers and the
            normalised :math:`g(r)` under the key ``"gr"``.
        """
        pair_distribution = dict()
        cb = center_of_bins(bins)
        pair_distribution['d'] = cb
        npairs = gofr.copy()
        pair_distribution['npairs'] = npairs

        vshell = (4*np.pi/3)*(bins[1:]**3-bins[:-1]**3)

        pairdens = npairs/vshell
        pair_distribution['v'] = (4*np.pi/3)*cb**3
        pair_distribution['pair density'] = pairdens

        numdens = pairdens/n1

        pair_distribution['number density'] = numdens
        pair_distribution['probablilty number density'] = numdens/numdens.sum()

        pair_distribution['coordination'] = npairs/n

        b =(far_region*dmax,dmax)
        f = np.logical_and(b[0]<cb,cb<=b[1])
        far_rho = numdens[f].mean()
        far_rho_std = numdens[f].std()

        pair_distribution['far_rho'] = far_rho
        pair_distribution['far_rho_std'] = far_rho_std

        norm_numdens= numdens/far_rho  # g(r) = rho(r) / rho_bulk

        pair_distribution['gr'] = norm_numdens
        return pair_distribution

    def calc_size(self):
        size = np.zeros(3)
        args = (size,)
        nframes = self.loop_trajectory('minmax_size',args)
        return size/nframes




    def init_xt(self,xt,dtype=float):
        """Convert a time-indexed dictionary to a stacked NumPy array.

        Parameters
        ----------
        xt : dict
            Mapping from time keys (typically floats) to NumPy arrays of
            identical shape.
        dtype : data-type, optional
            Target dtype for the resulting array.

        Returns
        -------
        ndarray
            Array of shape ``(n_frames, *xt[t].shape)`` containing the
            values stacked in the order of ``xt.keys()``.
        """
        x0 = xt[list(xt.keys())[0]]
        nfr = len(xt)
        shape = (nfr,*x0.shape)
        x_nump = np.empty(shape,dtype=dtype)

        for i,t in enumerate(xt.keys()):
           x_nump[i] = xt[t]

        return  x_nump

    def init_prop(self,xt):
        """Allocate work arrays for time-dependent properties.

        Parameters
        ----------
        xt : dict
            Time-indexed input series whose length defines the number of
            time points for the property.

        Returns
        -------
        Prop_nump : ndarray
            Zero-initialised array that will hold the accumulated
            property values.
        nv : ndarray
            Zero-initialised counter array used to track how many
            contributions have been added at each time index.
        """
        nfr = len(xt)
        Prop_nump = np.zeros(nfr,dtype=float)
        nv = np.zeros(nfr,dtype=float)
        return Prop_nump,nv


    def calc_vectors_t(self,topol_vector,filters={}):
        """Compute segmental bond vectors as a function of time.

        Parameters
        ----------
        topol_vector : int or sequence of str
            Either an integer (2, 3 or 4) specifying 1‑2 / 1‑3 / 1‑4
            connectivity, or an explicit list of atom types used by
            :meth:`find_vector_ids` to locate segment vectors.
        filters : dict, optional
            Analysis filters applied on top of the raw vectors.

        Returns
        -------
        vec_t : dict
            Time-indexed dictionary of segmental vectors with shape
            ``(n_segments, 3)`` per frame.
        filt_per_t : dict
            Per-filter, per-time boolean masks indicating which
            segments contribute.
        """
        ids1,ids2 = self.find_vector_ids(topol_vector)
        args = (ids1,ids2,filters)

        t0 = perf_counter()

        vec_t = dict()
        filt_per_t = dict()

        args = (ids1, ids2, filters, vec_t, filt_per_t)

        nframes = self.loop_trajectory('vects_t', args)

        filt_per_t = ass.rearrange_dict_keys(filt_per_t)

        tf = perf_counter()-t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return vec_t,filt_per_t


    def get_Dynamics_inner_kernel_functions(self,prop,filt_option,weights_t,**kwargs):
        """Select kernel functions for :meth:`Dynamics`.

        Parameters
        ----------
        prop : str
            Property identifier (``"P1"``, ``"P2"``, ``"MSD"``,
            ``"scalar"``, ``"Fs"`` or a custom kernel name).
        filt_option : {"simple", "strict", "change", "const"} or None
            Filtering strategy used inside the kernel. ``None`` disables
            filtering.
        weights_t : dict or None
            Optional time-dependent weights. If not ``None`` a weighted
            kernel variant is selected.

        Returns
        -------
        tuple
            ``(kernel_func, args_builder, inner_func)`` where each
            element is a callable used by :func:`DynamicProperty_kernel`.
        """
        mapper = {'p1':'costh_kernel',
                  'p2':'cos2th_kernel',
                  'msd':'norm_square_kernel',
                   #'msd_cross':'cross_TSD',
                  'scalar':'mult_kernel',
                  'fs':'Fs_kernel',
                  }  # map high-level prop names to inner kernels
        prop = prop.lower()
        if prop in mapper:
            inner_func_name = mapper[prop.lower()]
        else:
            inner_func_name = prop

        name = 'dynprop'
        af_name = 'get'

        if filt_option is not None:
            ps = '_{:s}'.format(filt_option)
            name += ps
            af_name+= ps
        if weights_t is not None:
            ps = '_weighted'
            name += ps
            af_name += ps

        func_name = '{:s}__kernel'.format(name)
        args_func_name = '{:s}__args'.format(af_name)

        logger.info(' func name : "{:s}" \n argsFunc name : "{:s}" \n innerFunc name : "{:s}" '.format(func_name,args_func_name,inner_func_name))

        # Resolve main kernel, argument-builder, and inner property kernel by constructed names
        funcs = (globals()[func_name],
                 globals()[args_func_name],
                 globals()[inner_func_name])

        return funcs

    def set_partial_charge(self):
        if not hasattr(self,'partial_charge'):
            charge = np.empty((self.at_types.shape[0],1),dtype=float)
            for i,ty in enumerate(self.at_types):
                charge[i] = maps.charge_map[ty]
            self.partial_charge = charge
        return

    def segment_ids_per_chain(self,segmental_ids):
        seg0 = segmental_ids[:,0]
        segch = {j : np.isin(seg0,chargs)
                 for j,chargs in self.chain_args.items()}
        return segch

    @staticmethod
    def id_neibs(id0,neibs):
        """Return all atoms connected to ``id0`` via the neighbour graph.

        Parameters
        ----------
        id0 : int
            Starting atom index.
        neibs : dict
            Dictionary mapping atom indices to sets of bonded
            neighbours.

        Returns
        -------
        ndarray
            Sorted array of atom indices that are connected to
            ``id0`` through one or more bonds.
        """
        setids = neibs[id0]
        setids_old = set()
        while( len(setids) != len(setids_old) ):
            setids_old = setids
            for i in setids.copy():
                setids = setids | neibs[i]
        return np.array(list(setids))

    def find_general_ids(self, topol_vector):

        if topol_vector in self.mol_names:
            segmental_ids = self.list_molecule_ids(topol_vector)
        else:
            ids1,ids2 = self.find_vector_ids(topol_vector)

            segmental_ids = self.find_segmental_ids(ids1, ids2)
        self.stored_segmental_ids = segmental_ids
        return segmental_ids

    def find_segmental_ids(self,ids1,ids2):
        """
        Build segment atom-id lists by traversing the bond connectivity graph.
        For each start atom in `ids1`, this function performs a BFS on [self.neibs](cci:1://file:///c:/Users/n.patsalidis/Desktop/PHD/REPOSITORIES/unified_md_pipeline/package/md_pipeline/__init__.py:5933:8-5935:23)
        until it reaches any atom in `ids2`. The returned segment is the (shortest)
        bond path connecting the start atom to the reached target atom.
        Parameters
        ----------
        ids1, ids2 : array-like of int
            Start and target atom-id sets.
        Returns
        -------
        list[np.ndarray]
            List of unique segments. Each segment is an array of atom ids along the
            bond path from a start in `ids1` to a reached atom in `ids2`.
        """

        t0 = perf_counter()
        seg_ids = []
        neibs = self.neibs
        for i,j in zip(ids1,ids2):

            st_i, st_j = {i}, {j}
            both_closest_neibs = set()
            while len(both_closest_neibs) ==0:
                for ii in st_i.copy():
                    st_i.update( neibs[ii] )
                for jj in st_j.copy():
                    st_j.update( neibs[jj] )
                both_closest_neibs = st_i & st_j

            while i not in both_closest_neibs and j not in both_closest_neibs:
                for kk in both_closest_neibs.copy():
                    both_closest_neibs.update(neibs[kk])
            args_per_vec = list(both_closest_neibs)

            seg_ids.append (np.array(args_per_vec))
        
        # enfornce uniqness/ Temporary fix. Should be checked later
        
        seg_ids_copy = []
        seen = set()
        
        for sg in seg_ids:
            key = tuple(sorted(sg))
            if key not in seen:
                seen.add(key)
                seg_ids_copy.append(sg)

        seg_ids = seg_ids_copy

        try:
            seg_ids = np.array(seg_ids)
        except:
            seg_ids = seg_ids
            print('Warning: segmental ids are not uniform in number of atoms')

        self.stored_segmental_ids = seg_ids

        tf = perf_counter() - t0
        try:
            logger.info(f'Number of segments/Size of segments = {seg_ids.shape}, type = {type(seg_ids)}')
        except:
            logger.info(f'Number of segments = {len(seg_ids)}, type = {type(seg_ids)}')
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return  seg_ids

    def calc_chain_dipole_moment_t(self,filters=dict(),**kwargs,):
        """Compute chain dipole moments as a function of time.

        Parameters
        ----------
        filters : dict, optional
            Filters applied to chains (keys are propagated with a
            ``"chain_"`` prefix internally).
        **kwargs
            Additional options controlling how the dipoles are
            constructed. Recognised values include ``option="contour"``,
            ``"endproj"`` and ``"proj"``.

        Returns
        -------
        dipoles_t : dict
            Time-indexed dictionary of chain dipole vectors with shape
            ``(n_chains, 3)`` per frame.
        filters_t : dict
            Per-filter, per-time boolean masks used during the
            accumulation.
        """
        t0 = perf_counter()

        filters = {'chain_'+k : v for k,v in filters.items()}



        if 'option' in kwargs:
            option = kwargs['option']
        else:
            option =''
        dipoles_t = dict()
        filters_t = dict()
        if option =='contour':
            ids1,ids2 = self.find_vector_ids(kwargs['monomer'])
            segmental_ids = self.find_segmental_ids(ids1, ids2)
            segch = self.segment_ids_per_chain(segmental_ids)
            args = (filters,ids1,ids2,segmental_ids,
                    segch,dipoles_t,filters_t)
            ext ='__contour'
        elif option=='':
            ext =''
            args = (filters,dipoles_t,filters_t)
        elif option=='endproj':
            ext ='__endproj'
            args = (filters,dipoles_t,filters_t)
        elif option=='proj':
            ext ='__proj'
            projvec = np.array([x for x in kwargs['projvec']])
            args = (filters,projvec,dipoles_t,filters_t)
        nframes = self.loop_trajectory('chain_dipole_moment'+ext,args)

        filters_t = ass.rearrange_dict_keys(filters_t)

        tf = perf_counter() - t0

        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return dipoles_t,filters_t



    def calc_total_dipole_moment_t(self,q=None):
        """Compute the total system dipole moment as a function of time.

        Parameters
        ----------
        q : array_like, shape (3,), optional
            Optional direction vector. If given, each dipole is
            projected onto ``q / |q|`` before being stored.

        Returns
        -------
        dict
            Dictionary mapping time keys to total dipole vectors of
            shape ``(3,)`` (or projected scalars when ``q`` is given).
        """
        t0 = perf_counter()


        self.set_partial_charge()

        dipoles_t = dict()
        if q is not None:
            q = np.array(q) ; q = q/np.sum(q*q)**0.5
            q = q.reshape(1,3)
        args = (dipoles_t,q)

        nframes = self.loop_trajectory('total_dipole_moment',args)  # per-frame kernel sums q*r over all atoms

        tf = perf_counter() - t0

        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return dipoles_t

    def calc_adsorbed_mass_t(self,surface,dads=0.4):
        """Adsorbed mass of every molecule name as a function of time.

        An atom is adsorbed when its minimum-image distance to any atom of
        ``surface`` is smaller than ``dads``. For every frame and every
        molecule name (other than ``surface``) two masses are stored:

        * ``'atoms'``: mass of the adsorbed atoms only (surface coverage).
        * ``'molecules'``: full mass of the molecules with at least one
          adsorbed atom (adsorbed amount).

        Parameters
        ----------
        surface : str
            Molecule name (e.g. ``'AUNP'``) or atom type (e.g. ``'Au'``)
            of the adsorbing surface.
        dads : float, optional
            Atom-atom adsorption cutoff (default 0.4, coordinate units).

        Returns
        -------
        dict
            ``{'atoms': {name: {key: mass}}, 'molecules': {name: {key: mass}}}``
            with the frame keys of ``get_key`` (time by default) and the
            masses in the units of ``atom_mass``.

        Notes
        -----
        ``mol_ids`` must identify single molecules (e.g. a molnum-numbered gro).
        """
        t0 = perf_counter()

        fsurf = self.mol_names == surface
        if not fsurf.any():
            fsurf = self.at_types == surface
        if not fsurf.any():
            raise ValueError(f'surface "{surface}" is neither a molecule name nor an atom type')

        ids_s = np.where(fsurf)[0]
        ids_o = np.where(~fsurf)[0]
        names = np.unique(self.mol_names[ids_o])

        adsorbed = {'atoms': {nm: dict() for nm in names},
                    'molecules': {nm: dict() for nm in names}}
        args = (ids_s,ids_o,dads,names,adsorbed)

        nframes = self.loop_trajectory('adsorbed_mass',args)  # per-frame adsorbed masses per molecule name

        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return adsorbed

    def calc_segmental_dipole_moment_t(self,topol_vector,filters=dict()):
        """Compute segmental dipole moments versus time.

        Parameters
        ----------
        topol_vector : sequence of str
            Atom-type pattern used to identify segment edges
            (passed to :meth:`find_vector_ids`).
        filters : dict, optional
            Analysis filters applied when building segment dipoles.

        Returns
        -------
        dipoles_t : dict
            Time-indexed dictionary of segment dipole vectors.
        filters_t : dict
            Per-filter, per-time boolean masks.
        """
        t0 = perf_counter()

        #self.set_partial_charge()

        ids1,ids2 = self.find_vector_ids(topol_vector)

        segmental_ids = self.find_segmental_ids(ids1, ids2)

        dipoles_t = dict()
        filters_t = dict()

        args = (filters,ids1,ids2,segmental_ids,dipoles_t,filters_t)

        nframes = self.loop_trajectory('segmental_dipole_moment',args)

        filters_t = ass.rearrange_dict_keys(filters_t)

        tf = perf_counter() - t0

        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return dipoles_t,filters_t

    def calc_segmental_dipole_moment_correlation(self,topol_vector,
                                       filters=dict()):
        """Compute static correlations between segment dipole moments.

        Parameters
        ----------
        topol_vector : sequence of str
            Pattern used to define segment edges.
        filters : dict, optional
            Additional filters used to select subsets of segments.

        Returns
        -------
        dict
            Nested dictionary ``corrs[filt]`` with fields ``"nc"``
            (number of bonds separating segment pairs), ``"corr"`` and
            ``"corr(std)"`` (mean correlation and standard deviation).
        """
        t0 = perf_counter()
        filters.update({'system':None})
        dipoles_t,filters_t = self.calc_segmental_dipole_moment_t(topol_vector,
                                       filters)

        ids1,ids2 = self.find_vector_ids(topol_vector)
        bond_distmatrix = self.find_bond_distance_matrix(ids1)

        unb = np.unique(bond_distmatrix)
        b0 = dict()
        b1 = dict()
        for k in unb:
            if k>0:
                b =  np.nonzero(bond_distmatrix ==k)
                b0[k] = b[0]
                b1[k] = b[1]

        correlations ={filt:{k:[] for k in unb if k>0} for filt in filters_t}

        args = (dipoles_t,filters_t,b0,b1,correlations)

        nframes = self.loop_trajectory('vector_correlations', args)

        corrs = {kf:{'nc':[],'corr':[],'corr(std)':[]} for kf in correlations}
        for kf in filters_t:
            for k in correlations[kf]:
                c = correlations[kf][k]
                corrs[kf]['nc'].append(k)
                corrs[kf]['corr'].append(np.mean(c))
                corrs[kf]['corr(std)'].append(np.std(c))
            corrs[kf] = {key:np.array(corrs[kf][key]) for key in corrs[kf]}

        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)

        return corrs

    def stress_per_t(self,filters=dict()):
        """Compute per-atom stress tensors as a function of time.

        Parameters
        ----------
        filters : dict, optional
            Filters applied when accumulating per-atom stress.

        Returns
        -------
        atomstress_t : dict
            Time-indexed dictionary of per-atom stress arrays.
        filt_per_t : dict
            Per-filter, per-time boolean masks.
        """
        t0 = perf_counter()
        atomstress_t = dict()
        filt_per_t = dict()

        args = (filters,atomstress_t,filt_per_t)

        nframes = self.loop_trajectory('stress_per_atom_t', args)  # delegate per-frame work to coreFunctions

        filt_per_t = ass.rearrange_dict_keys(filt_per_t)

        tf = perf_counter()-t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return atomstress_t,filt_per_t

    def chains_CM(self,coords):
        """Compute centres of mass for all chains.

        Parameters
        ----------
        coords : ndarray, shape (N, 3)
            Atomic coordinates for the current frame.

        Returns
        -------
        ndarray
            Array of shape ``(n_chains, 3)`` with the centre-of-mass
            position of each chain.
        """
        chain_arg_keys = self.chain_args.keys()

        chain_cm = np.empty((len(chain_arg_keys),3),dtype=float)

        for i,args in enumerate(self.chain_args.values()):  # one CM per chain
            chain_cm[i] = CM(coords[args],self.atom_mass[args])

        return chain_cm

    def segs_CM(self,coords,segids):
        """Compute centres of mass for arbitrary segments.

        Parameters
        ----------
        coords : ndarray, shape (N, 3)
            Atomic coordinates for the current frame.
        segids : array_like of ndarray
            Iterable of integer index arrays or a 2D integer array of
            shape ``(n_segments, n_ids_per_segment)`` specifying which
            atoms belong to each segment.

        Returns
        -------
        ndarray
            Array of shape ``(n_segments, 3)`` with segment centres of
            mass.
        """
        mass = self.atom_mass
        if isinstance(segids, np.ndarray) and segids.ndim == 2:
            c = coords[segids]
            w = mass[segids]
            return np.sum(c * w[..., None], axis=1) / np.sum(w, axis=1)[:, None]

        n = len(segids)
        segcm = np.empty((n,3),dtype=float)
        for i,si in enumerate(segids):
            segcm[i] = CM(coords[si], mass[si])
        return segcm


    def calc_dihedrals_t(self,dih_type,filters=dict()):
        """Compute dihedral angles as a function of time.

        Parameters
        ----------
        dih_type : sequence of str
            Dihedral type key used to select entries from
            :attr:`dihedrals_per_type`.
        filters : dict, optional
            Filters applied when computing dihedrals.

        Returns
        -------
        dihedrals_t : dict
            Dictionary mapping time keys to arrays of shape
            ``(n_dihedrals,)`` (angles in radians).
        filt_per_t : dict
            Per-filter, per-time boolean masks.
        """
        t0 = perf_counter()

        dihedrals_t = dict()
        filt_per_t = dict()

        dih_type = tuple(dih_type)

        dih_ids = self.dihedrals_per_type[dih_type] #array (ndihs,4)
        ids1 = dih_ids[:,0] ; ids2 = dih_ids[:,3]

        args = (dih_ids,ids1,ids2,filters,dihedrals_t,filt_per_t)

        nframes = self.loop_trajectory('dihedrals_t', args)

        filt_per_t = ass.rearrange_dict_keys(filt_per_t)

        tf = perf_counter()-t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)

        return dihedrals_t, filt_per_t

    def calc_Rg(self,option='__permol'):
        """Compute the radius of gyration.

        Parameters
        ----------
        option : {"", "__permol"}, optional
            ``""`` computes a single system-wide :math:`R_g` and its
            standard deviation. ``"__permol"`` collects :math:`R_g`
            statistics per molecule type.

        Returns
        -------
        dict
            Mapping from labels (e.g. ``"Rg"``, ``"<mol>_Rg"``) to
            averaged values over all frames.

        Notes
        -----
        This method is a thin wrapper around the trajectory kernel
        ``"Rg"`` / ``"Rg__permol"`` executed via
        :meth:`loop_trajectory`.
        """
        t0 = perf_counter()

        if option=='':
            Rg = {'Rg':0.0,'Rgstd':0.0}
        elif 'permol' in option:
            option = '__permol'
            Rg = dict()
            for m in self.molecules:
                Rg.update({m+'_Rg':0.0,m+'_Rgstd':0.0})
        else:
            raise ValueError('option "{:s}" is not specified'.format(option))

        args = (Rg,)

        nframes = self.loop_trajectory('Rg'+option,args)

        Rg = {k1:v/nframes for k1,v in Rg.items()}

        tf= perf_counter() -t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return Rg

    def calc_segmolCM_t(self,topol_vector,filters=dict(),option=''):
        """Centres of mass for segments or molecules versus time.

        Parameters
        ----------
        topol_vector : str or sequence
            Segment identifier passed to :meth:`find_general_ids`.
        filters : dict, optional
            Optional filters applied to the selected segments.
        option : str, optional
            Suffix selecting specialised trajectory kernels.

        Returns
        -------
        segcm_t : dict
            Time-indexed dictionary of centres of mass.
        filt_per_t : dict
            Per-filter, per-time boolean masks.
        """
        t0 = perf_counter()

        segcm_t = dict()
        filt_per_t = dict()

        segmol_ids = self.find_general_ids(topol_vector)

        args = (segmol_ids, filters, segcm_t, filt_per_t)

        nframes = self.loop_trajectory('segmolCM_t'+option, args)

        filt_per_t = ass.rearrange_dict_keys(filt_per_t)

        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)

        return segcm_t,filt_per_t

    def calc_chainCM_t(self,filters=dict(),option=''):
        """Centres of mass of entire chains versus time.

        Parameters
        ----------
        filters : dict, optional
            Filters applied on chains (keys are prefixed with
            ``"chain_"`` internally).
        option : str, optional
            Suffix selecting specialised trajectory kernels.

        Returns
        -------
        vec_t : dict
            Time-indexed dictionary of chain centres of mass with shape
            ``(n_chains, 3)`` per frame.
        filt_per_t : dict
            Per-filter, per-time boolean masks.
        """
        t0 = perf_counter()
        filters = {'chain_'+k: v for k,v in filters.items()} #Need to modify when considering chains

        vec_t = dict()
        filt_per_t = dict()

        args = (filters,vec_t,filt_per_t)

        nframes = self.loop_trajectory('chainCM_t'+option, args)

        filt_per_t = ass.rearrange_dict_keys(filt_per_t)

        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)

        return vec_t,filt_per_t

    def calc_coords_t(self,ids,filters=dict()):
        """Return raw coordinates for a set of atoms versus time.

        Parameters
        ----------
        ids : array_like of int
            Atom indices whose coordinates are tracked.
        filters : dict, optional
            Filters applied when extracting coordinates.

        Returns
        -------
        c_t : dict
            Time-indexed dictionary of coordinate arrays.
        filt_t : dict
            Per-filter, per-time boolean masks.
        """
        t0 = perf_counter()

        c_t = dict()
        filt_t = dict()
        args = (filters,ids,c_t,filt_t)
        nframes = self.loop_trajectory('coords_t', args)
        filt_t = ass.rearrange_dict_keys(filt_t)

        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return c_t,filt_t

    def calc_segCM_t(self,topol_vector, filters=dict(), return_seg_ids=False):
        """Centres of mass of polymer segments versus time.

        Parameters
        ----------
        topol_vector : sequence of str
            Pattern used to define segment edges.
        filters : dict, optional
            Filters applied when computing segment centres of mass.
        Returns
        -------
        vec_t : dict
            Time-indexed dictionary of segment centres of mass.
        filt_per_t : dict
            Per-filter, per-time boolean masks.
        """
        t0 = perf_counter()

        ids1,ids2 = self.find_vector_ids(topol_vector)

        segmental_ids = self.find_segmental_ids(ids1, ids2)

        vec_t = dict()
        filt_per_t = dict()

        args = (filters,segmental_ids, ids1,ids2, vec_t,filt_per_t)

        nframes = self.loop_trajectory('segCM_t', args)

        filt_per_t = ass.rearrange_dict_keys(filt_per_t)

        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        if not return_seg_ids:
            return vec_t,filt_per_t
        else:
            return vec_t, filt_per_t, segmental_ids

    def crossDynamics(self, xt1, xt2, ft1=None, ft2=None, avoid_self=True,
                       both_times=True, both_pairs=True,
                       multy_origin=True, every=1):
        """Compute cross-correlation MSD between two trajectory sets.

        Calculates the distinct diffusion term: sum over i,j of
        ⟨(r1_i(t) - r1_i(0)) · (r2_j(t) - r2_j(0))⟩.

        Parameters
        ----------
        xt1, xt2 : dict
            Time-indexed trajectories {t: array(n_particles, D)}.
        ft1, ft2 : dict or None, optional
            Time-indexed filter masks {t: array(n_particles,)} for each set.
            If None, all particles are included.
        avoid_self : bool, optional
            If True (default), skip i=j pairs (for same-type distinct terms).
        both_times : bool, optional
            If True (default), require filter True at both t0 and tau.
        both_pairs : bool, optional
            If True (default), require filter True for both particles i and j.
        multy_origin : bool, optional
            If True, use multiple time origins for averaging.
        every : int, optional
            Stride between successive time origins.

        Returns
        -------
        dict
            Dictionary with keys 'time' and 'cross_TSD'.
        """
        tinit = perf_counter()

        assert len(xt1) == len(xt2), "not equal frames for arrays to cross correlate"

        Prop_nump, nv = self.init_prop(xt1)
        x_nump1 = self.init_xt(xt1)
        x_nump2 = self.init_xt(xt2)

        # If no filters provided, create all-True masks
        provided_ft1 = ft1 is not None and len(ft1) == len(xt1) and ft1[0].shape[0] == xt1[0].shape[0]
        provided_ft2 = ft2 is not None and len(ft2) == len(xt2) and ft2[0].shape[0] == xt2[0].shape[0]
        
        if not provided_ft1 and provided_ft2:
            ft1 = {t: np.ones(x.shape[0], dtype=bool) for t, x in xt1.items()}
        if not provided_ft2 and provided_ft1:
            ft2 = {t: np.ones(x.shape[0], dtype=bool) for t, x in xt2.items()}
        
        if provided_ft1 or provided_ft2:
            f_nump1 = self.init_xt(ft1, dtype=bool)
            f_nump2 = self.init_xt(ft2, dtype=bool)
        
            CrossDynamicProperty_filterkernel(Prop_nump, nv, x_nump1, x_nump2, f_nump1, f_nump2,
                                    multy_origin, every, avoid_self,
                                    both_times, both_pairs)
        else:
            CrossDynamicProperty_kernel(Prop_nump, nv, x_nump1, x_nump2, 
                                    multy_origin, every, avoid_self)
        t = ass.numpy_keys(xt1)
        result = {'time': t - t.min(), 'cross_TSD': Prop_nump}

        tf = perf_counter() - tinit
        ass.print_time(tf, inspect.currentframe().f_code.co_name)
        return result


    def Dynamics(self,prop,xt,filt_t=None,weights_t=None,
                 filt_option='simple', block_average=False,
                 multy_origin=True,every=1,q=None):
        """Compute generic single-particle dynamical correlation functions.

        Supported observables include first/second-order Legendre
        reorientational correlators (``"P1"``, ``"P2"``), mean-square
        displacements (``"MSD"``), scalar products (``"scalar"``) and
        the self-intermediate scattering function (``"Fs"``).

        Parameters
        ----------
        prop : str
            Observable identifier (e.g. ``"P1"``, ``"P2"``, ``"MSD"``,
            ``"Fs"``).
        xt : dict
            Time-indexed dictionary of input vectors/positions with
            shape ``(N, d)``.
        filt_t : dict or None, optional
            Optional time-indexed boolean masks for sub‑populations.
        weights_t : dict or None, optional
            Optional time-indexed weights for each particle.
        filt_option : {"simple", "strict", "change", "const"} or None
            Strategy for combining ``filt_t`` at origin and lag times.
        block_average : bool, optional
            If ``True``, perform a two-step average (over population
            then over time origins).
        multy_origin : bool, optional
            If ``True``, use multiple time origins in the averaging.
        every : int, optional
            Stride in time origins used for the kernel.
        q : float or array_like, optional
            Wave-vector magnitude used for ``"Fs"``.

        Returns
        -------
        dict or None
            Dictionary with keys ``"time"`` and ``prop.lower()``. If a
            division-by-zero occurs due to incompatible filters or
            weights, ``None`` is returned.
        """
        tinit = perf_counter()  # overall timing for this dynamics call

        Prop_nump,nv = self.init_prop(xt)  # allocate output array and infer population size
        x_nump = self.init_xt(xt)  # pack input dictionary into contiguous NumPy array




        if filt_t is not None:
            f_nump = self.init_xt(filt_t,dtype=bool)
            if filt_option is None:
                filt_option = 'simple'
            elif filt_option =='const':
                filt_t = ass.stay_True(filt_t)
                filt_option='strict'
        else:
            f_nump = None
            filt_option = None

        if weights_t is not None:
            w_nump = self.init_xt(weights_t)  # time-dependent weights stored in same layout as xt
        else:
            w_nump = None


        # Select the appropriate low-level kernels and argument builders for this observable
        func,func_args,func_inner = \
        self.get_Dynamics_inner_kernel_functions(prop,filt_option,weights_t)

        if prop.lower() == 'fs':
            if q is None:
                raise Exception('For {} calculation you must give a "q" value '.format(prop))
            kernel_args =(q,)
        else:
            kernel_args = tuple()

        # Collect all state and configuration into a flat argument tuple for the numba kernel
        args = (func,func_args,func_inner,
                Prop_nump,nv,
                x_nump,f_nump,w_nump,
                block_average,
                multy_origin,
                every,kernel_args)


        try:
            #prop_kernel(prop_nump, nv, x_nump, f_nump, nfr)
            DynamicProperty_kernel(*args)  # main numba kernel computing the correlation
        except ZeroDivisionError as err:
            logger.error('Dynamics Run {:s} --> There is a {} --> Check your filters or weights'.format(prop,err))
            return None


        #tf2 = perf_counter()
        if prop.lower() =='p2':
            Prop_nump = 0.5*(3*Prop_nump-1.0)
        t = ass.numpy_keys(xt)
        dynamical_property = {'time':t-t.min(), prop : Prop_nump }  # shift time axis to start at zero
        #tf3 = perf_counter() - tf2

        tf = perf_counter()-tinit
        #logger.info('Overhead: {:s} dynamics computing time --> {:.3e} sec'.format(prop,overheads+tf3))
        ass.print_time(tf,inspect.currentframe().f_code.co_name +'" ---> Property: "{}'.format(prop))
        return dynamical_property

    def multy_tau_average(self,xt,every=1):
        """Average a scalar time series over multiple time origins.

        Parameters
        ----------
        xt : dict
            Time-indexed dictionary of scalar or vector values.
        every : int, optional
            Stride in origin times used for the averaging.

        Returns
        -------
        dict or None
            Dictionary containing ``"time"`` and ``"corr"``. Returns
            ``None`` if a division-by-zero occurs.
        """
        tinit = perf_counter()

        Prop_nump,nv = self.init_prop(xt)
        x_nump = self.init_xt(xt)

        try:
            scalar_time_origin_average(Prop_nump,nv,x_nump,every)  # numba kernel performing origin averaging
        except ZeroDivisionError as err:
            logger.error('multy tau run  --> There is a {} --> Check your filters or weights'.format(err))
            return None


        t = ass.numpy_keys(xt)
        dynamical_property = {'time':t-t.min(), 'corr' : Prop_nump }  # time-shifted correlation

        tf = perf_counter()-tinit
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return dynamical_property

    def get_TACF_inner_kernel_functions(self,prop,filt_option,weights_t):
        """Select kernel functions for trigonometric autocorrelations.

        Parameters
        ----------
        prop : {"cos", "sin"}
            Type of trigonometric correlation to compute.
        filt_option : {"simple", "strict", "change", "const"} or None
            Filtering strategy used for the underlying dynamics.
        weights_t : dict or None
            Optional time-dependent weights.

        Returns
        -------
        tuple
            Seven callable objects required by :func:`TACF_kernel`:
            main kernel, argument builders, moment kernels and
            zero-time contributions.
        """
        inner_mapper = {'cos':'cosCorrelation_kernel',
                        'sin':'sinCorrelation_kernel'}  # main correlation kernels for cos/sin
        inner_zero_mapper = {'cos':'fcos_kernel',
                             'sin':'fsin_kernel'}  # zero-time contributions for cos/sin

        inner_func_name = inner_mapper[prop.lower()]
        inner_zero_func_name = inner_zero_mapper[prop.lower()]

        name = 'dynprop'
        af_name = 'get'
        args_z_name = 'get_zero'
        mean_func_name = 'mean'
        secmom_func_name = 'secmoment'


        if filt_option is not None:
            ps = '_{:s}'.format(filt_option)
            pz = '_filt'
            name += ps
            af_name+= ps
            args_z_name +=pz
            mean_func_name+=pz
            secmom_func_name+=pz
        if weights_t is not None:
            ps = '_weighted'
            args_z_name += ps
            name += ps
            af_name += ps
            mean_func_name+=ps
            secmom_func_name+=ps

        func_name = '{:s}__kernel'.format(name)
        args_func_name = '{:s}__args'.format(af_name)
        args_zero_func_name = '{:s}__args'.format(args_z_name)
        mean_func_name = '{:s}__kernel'.format(mean_func_name)
        secmom_func_name = '{:s}__kernel'.format(secmom_func_name)

        func_names = [func_name,args_func_name, inner_func_name,
                      mean_func_name,secmom_func_name,
                      args_zero_func_name,
                      inner_zero_func_name]  # all building blocks required by TACF_kernel

        s = ''.join( ['f{:d}={:s} \n'.format(i,f) for i,f in enumerate(func_names)] )

        logger.info(s)

        funcs = tuple([ globals()[f] for f in func_names])  # resolve function objects from their names
        return funcs

    def TACF(self,prop,xt,filt_t=None,
             wt=None,filt_option=None,block_average=False):
        """Compute trigonometric time autocorrelation functions.

        Parameters
        ----------
        prop : {"cos", "sin"}
            Choice of correlation kernel.
        xt : dict
            Time-indexed dictionary of scalar values.
        filt_t : dict or None, optional
            Optional boolean masks per time.
        wt : dict or None, optional
            Optional time-dependent weights.
        filt_option : {"simple", "strict", "change", "const"} or None
            Filtering strategy.
        block_average : bool, optional
            If ``True``, perform a two-step average over population and
            time origins.

        Returns
        -------
        dict
            Dictionary with keys ``"time"`` and ``"tacf"`` containing
            the autocorrelation function.
        """
        tinit = perf_counter()  # overall timing for TACF computation

        Prop_nump,nv = self.init_prop(xt)  # main correlation accumulator
        mu_val,mu_num = self.init_prop(xt)  # first moment accumulator and normalisation
        secmom_val,secmom_num = self.init_prop(xt)  # second moment accumulator and normalisation

        x_nump = self.init_xt(xt,dtype=float)  # pack scalar time series into NumPy array

        if filt_t is not None:
            f_nump = self.init_xt(filt_t,dtype=bool)
            if filt_option is None:
                filt_option= 'simple'
            if filt_option =='const':
                filt_option = 'strict'
                filt_t = ass.stay_True(filt_t)
        else:
            f_nump = None
            filt_option = None

        if wt is not None:
            w_nump = self.init_xt(wt)  # optional time-dependent weights
        else:
            w_nump = None

        # Select appropriate inner kernels and argument builders given prop / filters / weights
        func_name, func_args, inner_func,\
        mean_func, secmoment_func, func_args_zero, inner_func_zero \
        = self.get_TACF_inner_kernel_functions(prop,filt_option,wt)


        args = (func_name, func_args, inner_func,
              mean_func, secmoment_func, func_args_zero, inner_func_zero,
              Prop_nump,nv,
              mu_val,mu_num,secmom_val,secmom_num,
              x_nump, f_nump, w_nump,
              block_average)

        TACF_kernel(*args)
        #print(Prop_nump)
        t = ass.numpy_keys(xt)
        TACF_property = {'time':t -t.min(),'tacf':Prop_nump}
        tf = perf_counter()-tinit

        ass.print_time(tf,inspect.currentframe().f_code.co_name)

        return TACF_property

    def get_Kinetics_inner_kernel_functions(self,wt):
        """Select inner kernel functions for :meth:`Kinetics`.

        Parameters
        ----------
        wt : dict or None
            Optional time-dependent weights. If ``None``, an
            unweighted kernel is used.

        Returns
        -------
        tuple
            ``(kernel_func, args_builder)`` to be passed to
            :func:`Kinetics_kernel`.
        """
        if wt is None:
            func_args = 'get__args'
            func_name = 'Kinetics_inner__kernel'
        else:
            func_args = 'get_weighted__args'
            func_name = 'Kinetics_inner_weighted__kernel'

        logger.info('func name : {:s} , argsFunc name : {:s}'.format(func_name,func_args))

        # Resolve the selected kernel and its argument-builder from the global namespace
        return globals()[func_name],globals()[func_args]

    def Kinetics(self,xt,wt=None,block_average=False,
                 multy_origin=True):
        """Compute a simple two-state kinetic observable.

        This routine interprets the boolean time series in ``xt`` as a
        population in a given state and evaluates how that population
        decays or transforms over time. Optionally, time-dependent
        weights ``wt`` can be supplied.

        Parameters
        ----------
        xt : dict
            Dictionary mapping time indices to boolean arrays of shape
            ``(N,)`` that indicate whether each entity (e.g. segment or
            chain) is in the state of interest.
        wt : dict or None, optional
            Dictionary mapping time indices to weight arrays of shape
            ``(N,)``. When provided, the kinetic observable is computed
            as a weighted average.
        block_average : bool, optional
            If ``True``, averages are first taken over the population
            and then over time origins; if ``False`` both are averaged
            simultaneously.
        multy_origin : bool, optional
            If ``True`` (default), a multiple-time-origin scheme is
            used; otherwise only a single origin is considered.

        Returns
        -------
        dict
            Dictionary with keys ``"time"`` (time axis shifted to
            start at zero) and ``"K"`` (kinetic observable as a
            function of time).
        """
        tinit = perf_counter()  # overall timing for kinetics calculation

        Prop_nump,nv = self.init_prop(xt)  # allocate accumulator and infer population size
        x_nump = self.init_xt(xt,dtype=bool)  # pack boolean state trajectory into NumPy array

        if wt is not None:
            w_nump = self.init_xt(wt)
        else:
            w_nump = None

        func_name,func_args = self.get_Kinetics_inner_kernel_functions(wt)

        # Bundle state, configuration and chosen kernels into arguments for the numba kernel
        args = (func_name,func_args,
                Prop_nump,nv,
                x_nump,w_nump,
                block_average,
                multy_origin)
        Kinetics_kernel(*args)
        t = ass.numpy_keys(xt)
        kinetic_property = {'time':t-t.min(),'K': Prop_nump}  # shift time axis to start at zero
        tf = perf_counter()-tinit
        #logger.info('Overhead: {:s} dynamics computing time --> {:.3e} sec'.format(prop,overheads+tf3))
        ass.print_time(tf,inspect.currentframe().f_code.co_name +'" ---> Property: "Kinetics')
        return kinetic_property




class Analysis_Confined(Analysis):
    """Analysis class specialised for confined geometries.

    Extends :class:`Analysis` with helpers for systems where a subset
    of molecules (``particle``) acts as a confining object and another
    subset (``polymer``) is analysed relative to that object. Typical
    examples include polymer chains adsorbed on planar, cylindrical or
    spherical surfaces.

    The confinement type is selected via the ``conftype`` keyword and
    must correspond to one of the methods implemented in
    :class:`Distance_Functions`, :class:`Box_Additions`,
    :class:`bin_Volume_Functions` and :class:`unit_vector_Functions`
    (e.g. ``"zdir"``, ``"zcylindrical"``, ``"sherical"``).
    """

    def __init__(self,    topol_file,
                 connectivity_info,
                 memory_demanding=False,
                 reference_point_method = 'origin',
                 **kwargs):
        super().__init__(topol_file,
                         connectivity_info,
                         reference_point_method = reference_point_method,
                         memory_demanding = memory_demanding,**kwargs)
        known_kwargs = ['conftype','adsorption_interval','particle_method','polymer_method',
                        'polymer','particle','cylinder_length','types_from_itp', 'fftop',
                        ]
        defaults = {'particle_method':'molname',
                    'polymer_method':'molname'
                    }
        #Obligatory keywords
        if 'conftype' in kwargs:
            self.conftype = kwargs['conftype']
        else:
            raise Exception('"conftype" has no default value. Available options are:\n zdir\n ydir\n xdir\n zcylindrical\nsherical_particle')

        for k in ['particle','polymer']:
            if k not in kwargs:
                raise Exception('You need to pass the keyword "{:s}" since it does not have a default value'.format(k))

        #Unkown keywords
        for k in kwargs:
            if k not in known_kwargs:
                raise Exception('You have  passed the variable {:s} but I dont know what to do with it.\n Check also for typos'.format(k))

        #Special keywords/might have default
        if 'adsorption_interval' in kwargs:
           self.setup_adsorption(kwargs['adsorption_interval'])
        else:
            self.adsorption_interval = ((0,0),)

        #Keywords with default values
        for k,d in defaults.items():
            if k not in kwargs:
                setattr(self,k,d)
            else:
                setattr(self,k,kwargs[k])

        if 'cylinder_length' in kwargs:
            self.cylinder_length = kwargs['cylinder_lenght']
            try:
                self.ztrain = self.kwargs['ztrain']
            except KeyError as e:
                raise e('when you give a finite length of a cylinder you need to provide also the "ztrain", which corresponds to the adsorbed distance of the polymer above and below the cylinder')
            self.train_specific_method = self.train_in_finite_cylinder
        self.kwargs = kwargs


        self.confined_system_initialization()

        self.polymer_ids = np.where(self.polymer_filt)[0]
        self.particle_ids = np.where(self.particle_filt)[0]
        return

    def setup_adsorption(self,adsorption_interval):
        if not ass.iterable(adsorption_interval[0]):
                self.adsorption_interval = (tuple(float(x) for x in adsorption_interval),)
        else:
            self.adsorption_interval = tuple(tuple(ai) for ai in adsorption_interval)
        for ai in self.adsorption_interval:
            if len(ai) != 2:
                raise ValueError('Wrong value of Adsorption interval = {} --> must be of up and low value'.format(ai))
    ############## General Supportive functions Section #####################

    def find_connectivity_per_chain(self):
        cargs =dict()
        x = self.sorted_connectivity_keys
        for j,args in self.chain_args.items():
            f1 = np.isin(x[:,0],args)
            f2 = np.isin(x[:,1],args)
            f = np.logical_or(f1,f2)
            cargs[j] = x[f]
        self.connectivity_per_chain = cargs
        return

    def find_systemic_filter(self,name):
        method = getattr(self,name+'_method')

        if method == 'molname':
            compare_array = self.mol_names
        elif method == 'atomtypes':
            compare_array = self.at_types
        elif method == 'molids':
            compare_array = self.mol_ids
        elif method =='atomids':
            compare_array = self.at_ids
        else:
            raise NotImplementedError('method "{}" is not Implemented'.format(method))

        try:
            look_name_s = self.kwargs[name]
        except KeyError:
            raise Exception('You need to provide the key word "{:s}"'.format(name))
        else:
            t1 = type(look_name_s) is str
            t2 = type(look_name_s) is list
            t3 = type(look_name_s) is np.ndarray
            if t1 or t2 or t3:
                if t2 or t3:
                    for i in range(1,len(look_name_s)):
                        if type(look_name_s[i-1]) != type(look_name_s[i]):
                                raise Exception('elements in variable {:s} must be of the same type'.format(name))
            else:
                raise NotImplementedError('{:s} variable is allowed to be either string, list or array'.format(name))

        filt = np.isin(compare_array,look_name_s)
        setattr(self,name+'_filt',filt)

        return

    def find_particle_filt(self):
        self.find_systemic_filter('particle')
        return

    def find_polymer_filt(self):
        self.find_systemic_filter('polymer')
        return

    def translate_particle_in_box_middle(self,coords,box):
        particle_cm = self.get_particle_cm(coords)
        cds = coords.copy()
        cds += box/2 - particle_cm
        cds = implement_pbc(cds,box)
        return cds

    def translated_coords(self,frame):
        coords = self.get_coords(frame)
        box = self.get_box(frame)
        coords = self.translate_particle_in_box_middle(coords, box)
        return coords

    def get_whole_coords(self,frame):
        coords = self.get_coords(frame)
        box = self.get_box(frame)
        coords = self.translate_particle_in_box_middle(coords, box)
        coords = self.unwrap_coords(coords, box)
        return coords

    def confined_system_initialization(self):
        """Initialise derived data structures for a confined system.

        This method prepares all attributes that depend on the chosen
        confinement type:

        * identifies particle/polymer atoms and their masses,
        * selects distance, box and volume helper functions from
          :class:`Distance_Functions`, :class:`Box_Additions`,
          :class:`bin_Volume_Functions` and
          :class:`unit_vector_Functions`,
        * builds per-chain and per-particle index groups.

        It is called once during construction to keep later analysis
        routines lightweight.
        """
        t0 = perf_counter()
        self.find_particle_filt()
        self.nparticle = self.mol_ids[self.particle_filt].shape[0]

        self.find_polymer_filt()
        self.npol = self.mol_ids[self.polymer_filt].shape[0]

        self.particle_mass = self.atom_mass[self.particle_filt]
        self.polymer_mass = self.atom_mass[self.polymer_filt]

        #self.find_masses()
        self.unique_atom_types = np.unique(self.at_types)

        #Getting the prober functions
        self.dfun = self.get_class_function(Distance_Functions,self.conftype)
        self.box_add = self.get_class_function(Box_Additions,self.conftype)
        self.volfun = self.get_class_function(bin_Volume_Functions,self.conftype)
        self.unit_vectorFun = self.get_class_function(unit_vector_Functions,self.conftype)
        ##########

        self.find_args_per_residue(self.polymer_filt,'chain_args')
        self.find_connectivity_per_chain()
        self.find_args_per_residue(self.particle_filt,'particle_args')
        self.nparticles = len(self.particle_args.keys())

        self.all_args = np.arange(0,self.natoms,1,dtype=int)

        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return

    def get_class_function(self,_class,fun,inplace=False):
        fun = getattr(_class,fun)
        if inplace:
            attr_name = _class+'_function'
            setattr(self,attr_name, fun)
        return fun

    def get_frame_basics(self,frame):
        """Wrapped coordinates, box and the distance of every atom from the reference point.

        The distance follows the confinement type (zdir: |dz|, xdir, ydir, zcylindrical:
        distance from the axis, spherical: 3D) and is computed from
        :meth:`reference_displacement`: from the box corner for reference 'origin', with the
        minimum image for any other reference, so it does not depend on whether the
        coordinates are wrapped, whole or no-jump. Spherical confinement always uses the
        minimum image.
        """
        box  = self.get_box(frame)
        coords = self.get_coords(frame)%box
        rf = self.get_reference_point(self.current_frame)%box
        if self.conftype == 'spherical':
            return coords, box, minimum_image_distance(coords, rf, box)
        r = self.reference_displacement(coords, rf, box)
        if self.conftype == 'zdir':
            d = np.abs(r[:,2])
        elif self.conftype == 'ydir':
            d = np.abs(r[:,1])
        elif self.conftype == 'xdir':
            d = np.abs(r[:,0])
        elif self.conftype == 'zcylindrical':
            d = np.sqrt(np.sum(r[:,0:2]*r[:,0:2], axis=1))
        else:
            d = self.get_distance_from_ref(coords, rf)
        return coords,box,d

    def get_frame_basics_minimum_image_included(self,frame):
        """Former name of :meth:`get_frame_basics` (which now always handles PBC)."""
        return self.get_frame_basics(frame)

    def get_whole_frame_basics(self,frame):
        coords = self.get_whole_coords(frame)
        box  = self.get_box(frame)
        cm = self.get_particle_cm(coords)
        d = self.dfun(self,coords,cm)
        return coords,box,d,cm



    def get_particle_cm(self,coords):
        """Return the centre of mass of the confining particle.

        Parameters
        ----------
        coords : ndarray, shape (N, 3)
            System coordinates for the current frame.

        Returns
        -------
        ndarray, shape (3,)
            Centre-of-mass position of all atoms selected by
            ``self.particle_filt``.
        """
        cm =CM ( coords[self.particle_filt], self.particle_mass)
        return cm



    ###############End of General Supportive functions Section#########

    ############### Conformation Calculation Supportive Functions #####




    def is_bridge(self,coords,istart,iend,periodic_image_args):
        # used to distinguish loops from bridges

        # check if one belong to the periodic_images and other not --> this means bridge
        e = iend in periodic_image_args
        s = istart in periodic_image_args
        if (e and not s) or (s and not e):
            return True

        # check if belong to different particle
        if hasattr(self, 'many_particles') and self.many_particles == True:
            r0 = coords[istart]
            re = coords[iend]
            part_ids = np.unique(self.mol_ids[self.particle_filt])
            #dm0 = dict()
            #dm1 = dict()
            dcrit = abs(self.adsorption_interval[0][1] - self.adsorption_interval[0][0])
            for m in part_ids:
                c = coords[m == self.mol_ids]
                d0 = Distance_Functions.minimum_distance(r0.reshape(1,3),c)
                de = Distance_Functions.minimum_distance(re.reshape(1,3),c)
                #dm0[m] = d0
                #dm1[m] = dm1
                if d0[0] < dcrit and de[0]>dcrit:
                    return True
        return False

    def train_in_finite_cylinder(self,coords,cmp,ftrain):

        Lc = self.cylinder_length
        zd_train = self.ztrain

        zd = Distance_Functions.zdir(None,coords,cmp)

        fz = np.logical_and(zd >=Lc/2,zd<=Lc/2+zd_train)                                 #
        fud_surf = np.logical_and(fz,ftrain)

        return np.logical_or(ftrain,fud_surf)


    def get_filt_train(self):
        """Build boolean filters for adsorbed trains and image trains.

        The method determines which polymer atoms belong to adsorbed
        trains based on the configured ``adsorption_interval`` and the
        confinement geometry. It also marks atoms that are trains only
        in periodic images (``image_trains``).

        Returns
        -------
        ftrain : ndarray of bool, shape (N,)
            Mask selecting atoms that are part of an adsorbed train in
            the minimum-image representation.
        image_trains : ndarray of bool, shape (N,)
            Mask selecting atoms that are trains only through periodic
            images (i.e. adsorbed in a translated image but not in the
            primary box).
        """

        coords = self.get_coords(self.current_frame)
        box = self.get_box(self.current_frame)
        rf = self.get_reference_point(self.current_frame)

        rf_pbc = rf%box
        coords_pbc = coords%box

        d_pbc = self.get_distance_from_ref(coords_pbc, rf_pbc)
        d_raw = self.get_distance_from_ref(coords, rf)

        ftrain = False
        nonp_ftrain = False

        for interval in self.adsorption_interval:

            dlow = interval[0]
            dup = interval[1]

            fin = filt_uplow( d_pbc, dlow, dup)

            ftrain = np.logical_or(ftrain, fin)

            fin_nonp = filt_uplow(d_raw,dlow,dup)
            nonp_ftrain = np.logical_or(nonp_ftrain,fin_nonp)

        ftrain = np.logical_and(ftrain, self.polymer_filt)
        nonp_ftrain = np.logical_and(nonp_ftrain, self.polymer_filt)

        image_trains = np.logical_and(ftrain,np.logical_not(nonp_ftrain))

        return ftrain,image_trains

    def get_distance_from_particle(self,r=None,ids=None):
        """Minimum-image distance between atoms and the confining particle.

        Exactly one of ``r`` or ``ids`` may be specified; if both are
        ``None`` the full coordinate array of the current frame is
        used.

        Parameters
        ----------
        r : ndarray, shape (n, 3), optional
            Coordinates at which distances are evaluated.
        ids : array_like of int, optional
            Atom indices whose coordinates are taken from the current
            frame.

        Returns
        -------
        ndarray, shape (n,)
            Minimum-image distance from each point to the confining
            particle, as defined by ``self.dfun`` for the chosen
            confinement type.
        """
        frame = self.current_frame

        box = self.get_box(frame)
        coords = self.get_coords(frame)
        if r is None:
            if ids is not None:
                r = coords[ids]
            else:
                r = coords
        cm = self.get_particle_cm(coords)

        d = 1e16
        for L in self.box_add(box):
            d = np.minimum(d,self.dfun(self,r,cm+L))
        return d

    def get_distance_from_ref(self,coords, cref):
        """Get distance of the coords based on the confinment type
        ----------
        coords : ndarray, shape (n, 3), optional
            Coordinates at which distances are evaluated.
        cref : array_like (3,) or (n,3) for multiple reference points
        Returns
        -------
        ndarray, shape (n,)
            Distance of coords to cref  for the chosen
            confinement type.
        """
        if hasattr(self,'conftype'):
            dfun = getattr(Distance_Functions, self.conftype)
        else:
            dfun = getattr(Distance_Functions, 'minimum_distance')
            if cref.shape == (3,):
                cref = cref.reshape((1,3))
        d = dfun (coords, cref)
        return d

    def conformations(self):
        """Classify polymer conformations into trains, tails, loops, bridges.

        The classification is performed for the current frame using the
        adsorption filters from :meth:`get_filt_train` and the
        connectivity graph. Chunks along adsorbed chains are labelled
        according to whether they are directly adsorbed (trains), form
        loops, terminate away from the surface (tails), or connect
        different adsorption regions (bridges).

        Returns
        -------
        ads_chains : ndarray of int
            Indices of adsorbed chains.
        args_train : ndarray of int
            Atom ids belonging to trains.
        args_tail : ndarray of int
            Atom ids belonging to tails.
        args_loop : ndarray of int
            Atom ids belonging to loops.
        args_bridge : ndarray of int
            Atom ids belonging to bridges.
        """
        box = self.get_box(self.current_frame)

        ftrain, image_trains = self.get_filt_train()
        args_train = np.nonzero(ftrain)[0]
        periodic_image_args = set(np.nonzero(image_trains)[0])
        #logger.debug('Number of periodic image trains ={:d}\n Number of trains = {:d}'.format(len(periodic_image_args),args_train.shape[0]))
        #ads_chains
        ads_chains = np.unique(self.mol_ids[ftrain])

        fads_chains = np.isin(self.mol_ids,ads_chains)
        args_ads_chain_atoms = np.nonzero(fads_chains)[0]


        args_tail = np.empty(0,dtype=int) ;
        args_bridge = np.empty(0,dtype=int) ;
        args_loop  = np.empty(0,dtype=int)

        coords = self.get_coords(self.current_frame) # need to identify bridges over loops

        for j in ads_chains:
            #args_chain = self.chain_args[j]
            connectivity_args = self.connectivity_per_chain[j]
            #nch = args_chain.shape[0]

            #1) Identiyfy connectivity nodes
            nodes = []
            for c in connectivity_args:
                ft = ftrain[c]
                if ft[0] and not ft[1]: nodes.append( (c[1],c[0]) )
                if not ft[0] and ft[1]: nodes.append( (c[0],c[1]) )

            #2) Loop over nodes and identify chunks
            for node in nodes:

                chunk = {node[0]}
                istart = node[1]

                old_chunk = set() ; loopBridge = False ; found_iend = False
                new_neibs = chunk.copy()

                while old_chunk != chunk:
                    old_chunk = chunk.copy()
                    new_set = set()
                    for ii in new_neibs:
                        for neib in self.neibs[ii]:

                            if neib == istart: continue

                            if ftrain[neib]:
                                loopBridge = True

                                if not found_iend:
                                    iend = neib
                                    found_iend = True
                                continue

                            if neib not in chunk:
                                new_set.add(neib)
                                chunk.add(neib)
                    new_neibs = new_set

                if not found_iend:
                    try: del iend
                    except: pass


                chunk = np.array(list(chunk),dtype=int)

                assert not ftrain[chunk].any(), \
                    'chunk in train chain {:d}, node {}, chunk size = {:d}\
                    ,istart = {:d}, iend ={:d} \n\n chunk =\n {} \n\n'.format(j,
                    node,chunk.shape[0],istart,iend,chunk)
                assert fads_chains[chunk].all(),\
                    'chunk out of adsorbed chains, j = {:d} ,\
                        node = {} n\n chunk \n {} \n\n'.format(j,
                        node,chunk)

                if loopBridge:
                    if not self.is_bridge(coords,istart,iend,periodic_image_args):
                        args_loop = np.concatenate( (args_loop, chunk) )
                    else:
                        #logger.debug('chain = {:d}, chunk | (istart,iend) = ({:d}-{:d}) is bridge'.format(j,istart,iend))
                        args_bridge = np.concatenate( (args_bridge, chunk) )
                else:
                    args_tail = np.concatenate( (args_tail, chunk) )

        #args_tail = np.unique(args_tail)
        args_loop = np.unique(args_loop)
        args_bridge = np.unique(args_bridge)
        assert not np.isin(args_train,args_tail).any(),\
        'tails in trains, there are {:d}'.format(np.count_nonzero(np.isin(args_train,args_tail)))

        assert not np.isin(args_train,args_loop).any(),\
        'loops in trains, there are {:d}'.format(np.count_nonzero(np.isin(args_train,args_loop)))

        assert not np.isin(args_tail,args_loop).any(),\
        'loops in tails, there are {:d}'.format(np.count_nonzero(np.isin(args_tail,args_loop)))


        assert not np.isin(args_train,args_bridge).any(),\
        'bridge in trains, there are {:d}'.format(np.count_nonzero(np.isin(args_train,args_bridge)))

        assert not np.isin(args_tail,args_bridge).any(),\
        'bridge in tails, there are {:d}'.format(np.count_nonzero(np.isin(args_tail,args_bridge)))

        assert args_train.shape[0] + args_tail.shape[0] +\
               args_loop.shape[0] + args_bridge.shape[0] \
               == np.count_nonzero(fads_chains) , 'Confomormations do not sum up correnctly,\
                   correct sum = {:d}, sum = {:d}'.format( args_ads_chain_atoms.shape[0],
                   args_train.shape[0] + args_tail.shape[0] +\
                   args_loop.shape[0] + args_bridge.shape[0]
                                                      )


        return ads_chains,args_train,args_tail,args_loop,args_bridge

    def connected_chunks(self,args):
        """Split a set of atom ids into connectivity-based chunks.

        Parameters
        ----------
        args : array_like of int
            Atom indices belonging to a subset of chains.

        Returns
        -------
        list of set
            Each set contains the atom indices belonging to one
            connected component within ``args`` according to
            ``self.neibs``.
        """
        #t0 = perf_counter()
        set_args = set(args)
        chunks = []
        #aold = -1

        while(len(set_args)>0):

            a = set_args.pop()
            set_args.add(a)
            #assert a != aold,'while loop stuck on argument = {}'.format(a)
            old_set_a = set()
            new_set_a = {a}

            new_neibs = new_set_a.copy()

            while new_set_a != old_set_a:
                old_set_a = new_set_a.copy()

                for j in new_neibs.copy():
                    new_neibs = set()
                    for neib in self.neibs[j]:
                        if neib in set_args:
                            new_set_a.add(neib)
                            if neib not in old_set_a:
                                new_neibs.add(neib)

            chunks.append(new_set_a)
            set_args.difference_update(new_set_a)

            #aold # (for debugging-combined with assertion above)
        #ass.print_time(perf_counter()-t0,'connected_chunks')
        return chunks

    def length_of_connected_chunks(self,args,coords,exclude_bonds=None):
        # this currently is suitable for linear chains in corse-grained or united atom represtation
        # if there is an all atom representation exclude_bonds must be used
        bonds = self.sorted_connectivity_keys
        f1 = np.isin(bonds[:,0],args)
        f2 = np.isin(bonds[:,1],args)
        f = np.logical_and(f1,f2)
        cb = bonds[f]
        coords1 = coords[cb[:,0]]
        coords2 = coords[cb[:,1]]
        r = coords2-coords1
        dists = np.sqrt(np.sum(r*r,axis=1))
        return dists.sum()
    ############### End of Conformation Calculation Supportive Functions #####

    ######## Main calculation Functions for structural properties ############

    def get_bins(self,binl,dmax,offset=0):
        bins =np.arange(offset,offset+dmax+binl, binl)
        return bins

    def calc_density_profile(self,binl,dmax,offset=0,
                             option='',mode='mass',flux=False,types=None):
        """Compute one-dimensional density profiles relative to the confining object.

        Parameters
        ----------
        binl : float
            Bin width for the distance coordinate.
        dmax : float
            Maximum distance up to which the profile is accumulated.
        offset : float, optional
            Shift applied to the distance axis (useful for changing
            the origin).
        option : {"", "pertype", "bymol", "2side", "conformations"}, optional
            Controls how the density is decomposed:

            * ``""``: total density only.
            * ``"pertype"``: contributions per atom type.
            * ``"bymol"``: contributions per molecule type.
            * ``"2side"``: separate profiles on both sides of the
              confining surface (for one-directional confinement).
            * ``"conformations"``: mass/number density split into
              conformational states (trains, tails, loops, bridges,
              free).
        mode : {"mass", "number", "massnumber"}, optional
            Density type to accumulate. ``"mass"`` gives mass density,
            ``"number"`` number density, and ``"massnumber"`` is used
            internally for the conformations mode.
        flux : bool, optional
            If ``True``, compute density fluctuations (variance) instead
            of the mean density by performing a second pass over the
            trajectory.
        types : sequence of str or None, optional
            Subset of atom types to include when ``option="pertype"``.

        Returns
        -------
        dict
            Dictionary containing the distance axis under ``"d"``,
            the total density ``"rho"`` and, depending on ``option``,
            per-type/per-molecule or per-conformation contributions.
            When ``flux`` is enabled, an additional key ``"rho_flux"``
            holds the density fluctuations.
        """
        t0 = perf_counter()

        #initialize
        ##############
        scale = 1.660539e-3 if mode == 'mass' else 1.0
        density_profile = dict()

        if dmax is None:
            NotImplemented
        bins  =   self.get_bins(binl,dmax,offset)
        nbins = len(bins)-1
        rho = np.zeros(nbins,dtype=float)
        mass = self.atom_mass


        if option =='':
            args = (nbins,bins,rho)
            contr=''
        elif option == 'pertype':
            if types is None:
                types = self.unique_atom_types
            elif type(types) is list or type(types) is tuple:
                types = types
            elif type(types) is str:
                types = [ types ]
            else:
                raise Exception('Wrong types')
            for ty in types:
                if ty not in self.unique_atom_types:
                    raise ValueError('{:s} is not regognized as an atom type'.format(ty))

            rho_per_atom_type = {t:np.zeros(nbins,dtype=float) for t in types }
            ftt = {t: t == self.at_types for t in rho_per_atom_type.keys() }

            args = (nbins,bins,rho,rho_per_atom_type,ftt)
            contr = '__pertype'

        elif option == 'bymol':
            rho_per_mol = {m:np.zeros(nbins,dtype=float) for m in np.unique(self.mol_names) }
            ftt = {m:  m == self.mol_names for m in rho_per_mol.keys() }
            args = (nbins,bins,rho,rho_per_mol,ftt)
            contr = '__bymol'

        elif option =='2side':
            rho_down = np.zeros(nbins,dtype=float)
            args =(nbins,bins,rho,rho_down)
            contr ='__2side'
        elif option =='conformations':
            confdens = {nm+k:np.zeros(nbins,dtype=float) for nm in ['m','n']
                        for k in ['rho','train','tail','loop','bridge','free']
                        }
            stats = { k : 0 for k in ['adschains','train','looptailbridge',
                                  'tail','loop','bridge']}
            dlayers = [(bins[i],bins[i+1]) for i in range(nbins)]
            args = (dlayers, confdens, stats)
            contr='__conformations'
            mode='massnumber'

        if mode =='mass':
            args =(*args,mass)


        if flux:
            if mode =='number':
                raise NotImplementedError('number density fluxations are not implemented.Please use mass density and then rescale to number')
            density_profile.update(self.calc_density_profile(binl,dmax,
                                 offset=offset,mode=mode,option=option))
            rho_mean = density_profile['rho'].copy()
            rho_mean/=scale
            args = (nbins,bins,rho,mass,rho_mean**2)
            func =  'mass'+'_density_profile'+'_flux'
            if mode !='mass' or option!='':
                logger.warning('mass mode and total density fluxuations are calculated')
        else:
            func =  mode+'_density_profile'+contr


        #############

        #calculate
        #############
        nframes = self.loop_trajectory(func, args)
        #############

        #post_process
        ##############

        if flux is not None and flux !=False:
            density_profile['rho_flux'] = rho*scale**2/nframes
        else:
            rho*=scale/nframes
            d_center = center_of_bins(bins)
            density_profile.update({'d':d_center-offset})

            density_profile.update({'rho':rho})
            if option =='pertype':
                for t,rhot in rho_per_atom_type.items():
                    density_profile[t] = rhot*scale/nframes
            elif option=='bymol':
                for m,rhom in rho_per_mol.items():
                    density_profile[m] = rhom*scale/nframes
            elif option =='2side':
                rho_down *=scale/nframes
                density_profile.update({'rho_up':rho,'rho_down':rho_down,'rho':0.5*(rho+rho_down)})
            elif option =='conformations':
                stats = {k+'_perc':v/self.npol/nframes if 'adschains'!=k else v/len(self.chain_args)/nframes
                         for k,v in stats.items()}
                dens= {k:v*scale/nframes for k,v in confdens.items()}

                for k in ['train','tail','loop','bridge','free']:
                    dens['mrho'] += dens['m'+k]
                    dens['nrho'] += dens['n'+k]

                dens['rho'] = dens['mrho']

                density_profile.update(dens)
                density_profile.update(stats)

        #############

        tf = perf_counter() -t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)

        return density_profile



    def calc_P2(self,topol_vector,binl,dmax,offset=0,option=''):
        """Compute the second Legendre order parameter :math:`P_2` versus distance.

        The bond vectors are defined by ``topol_vector`` and the
        reference direction is implied by the confinement type (e.g.
        normal to a planar surface).

        Parameters
        ----------
        topol_vector : int or sequence of str
            If an integer (2, 3, 4), selects 1–2, 1–3 or 1–4 bond
            vectors, respectively. If a sequence of atom types, the
            corresponding connectivity/angles/dihedrals are used to
            define the vectors.
        binl : float
            Bin width for the distance coordinate.
        dmax : float
            Maximum distance considered.
        offset : float, optional
            Shift applied to the distance axis.
        option : {"", "conformation", "conformations"}, optional
            If empty, a single ``P2(d)`` is returned. When set to
            ``"conformation"``/``"conformations"``, separate curves
            are computed for different polymer conformations (trains,
            loops, bridges, tails, free).

        Returns
        -------
        dict
            Dictionary with at least ``"d"`` (bin centres) and ``"P2"``
            / ``"P2(std)"``. When ``option`` selects conformations,
            additional keys such as ``"P2train"`` and
            ``"P2train(std)"`` are included.
        """

        t0 = perf_counter()

        bins  =   self.get_bins(binl,dmax,offset)

        dlayers=[]
        for i in range(0,len(bins)-1):
            dlayers.append((bins[i],bins[i+1]))
        d_center = np.array([0.5*(b[0]+b[1]) for b in dlayers])

        ids1, ids2 = self.find_vector_ids(topol_vector)
        nvectors = ids1.shape[0]
        logger.info('topol {}: {:d} vectors  '.format(topol_vector,nvectors))



        if option in ['conformation','conformations']:
            confs = ['train','loop','bridge','tail','free']
            costh_unv = {k:[[] for i in range(len(dlayers))] for k in confs }
            args = (ids1,ids2,dlayers,nvectors,costh_unv)

            s = '_conformation'
        elif option=='':
            s =''
            costh_unv = [[] for i in range(len(dlayers))]
            costh = np.empty(nvectors,dtype=float)
            args = (ids1,ids2,dlayers,costh,costh_unv)
        else:
            raise NotImplementedError('option "{}" not Implemented.\n Check your spelling when you give strings'.format(option))


        nframes = self.loop_trajectory('P2'+s, args)

        if option =='':

            costh2_mean = np.array([ np.array(c).mean() for c in costh_unv ])
            costh2_std  = np.array([ np.array(c).std()  for c in costh_unv ])

            s='P2'
            orientation = {'d':  d_center}
            orientation.update({s: 1.5*costh2_mean-0.5, s+'(std)' : 1.5*costh2_std-0.5 })

        elif option in ['conformation','conformations']:

            orientation = {'d':  d_center}

            for j in confs:
                costh2_mean = np.array([ np.array(c).mean() for c in costh_unv[j] ])
                costh2_std  = np.array([ np.array(c).std()  for c in costh_unv[j] ])
                s='P2'+j
                orientation.update({s: 1.5*costh2_mean-0.5, s+'(std)' : 1.5*costh2_std-0.5 })

            orientation.update(self.calc_P2(topol_vector,binl,dmax,offset))

        tf = perf_counter() - t0

        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)

        return orientation

    def calc_particle_size(self):
        t0 = perf_counter()
        part_size = np.zeros(3)
        args = (part_size,)
        nframes = self.loop_trajectory('particle_size',args)
        part_size /= nframes
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)
        return part_size

    def calc_dihedral_distribution(self,phi,filters=dict()):
        """Compute dihedral angle distributions under different filters.

        Parameters
        ----------
        phi : sequence of str
            Dihedral type key passed to :meth:`calc_dihedrals_t`.
        filters : dict, optional
            Mapping from filter name to filter definition; used to build
            sub-population distributions.

        Returns
        -------
        dict
            Dictionary mapping each filter name (and ``"system"`` for
            the full population) to an array of dihedral angles in
            degrees.
        """
        t0 = perf_counter()
        diht,ft = self.calc_dihedrals_t(phi,filters = filters)
        distrib = {k: [] for filt in filters.values() for k in filt }

        for k in distrib:
            for t,dih in diht.items():
                distrib[k].extend(dih[ft[k][t]])

        distrib['system'] = []
        for t,dih in diht.items():
            distrib['system'].extend(dih)

        for k in distrib:
            distrib[k] = np.array(distrib[k])*180/np.pi

        tf = perf_counter()-t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name)
        return distrib

    def calc_chain_characteristics(self,binl,dmax,offset=0):
        """Chain shape characteristics as a function of distance from the surface.

        Parameters
        ----------
        binl : float
            Bin width for the chain centre-of-mass distance.
        dmax : float
            Maximum distance considered.
        offset : float, optional
            Shift applied to the distance axis.

        Returns
        -------
        dict
            Dictionary with distance axis ``"d"`` and several shape
            measures (e.g. ``"k2"``, ``"Rg2"``, ``"Ree2"``,
            ``"asph"``, ``"acyl"``) each accompanied by a ``"(std)"``
            entry with the corresponding standard deviation.
        """
        t0 = perf_counter()

        bins  =   self.get_bins(binl,dmax,offset)
        dlayers = [(bins[i],bins[i+1]) for i in range(len(bins)-1)]
        d_center = [0.5*(b[0]+b[1]) for b in dlayers]
        nl = len(dlayers)

        chars_strlist = ['k2','Rg2','Rg','Ree2','asph','acyl', 'Rgxx_plus_yy', 'Rgxx_plus_yy', 'Rgyy_plus_zz']
        chars = {k:[[] for d in dlayers] for k in chars_strlist }

        chain_args = self.chain_args

        # calculate
        args  = chain_args,dlayers,chars
        nframes = self.loop_trajectory('chain_characteristics', args)

        #post_process
        chain_chars = {'d':np.array(d_center)-offset}

        for k,v in chars.items():
            chain_chars[k] = np.array([ np.mean(chars[k][i]) for i in range(nl) ])
            chain_chars[k+'(std)'] = np.array([ np.std(chars[k][i]) for i in range(nl) ])

        tf= perf_counter() -t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)

        return chain_chars

    ###### End of Main calculation Functions for structural properties ########

    def calc_conformations_t(self,option=''):
        """Compute time evolution of conformational populations.

        Parameters
        ----------
        option : str, optional
            Suffix used to select specialised trajectory kernels.

        Returns
        -------
        dict
            Dictionary with a time axis under ``"time"`` and arrays for
            each conformation (e.g. ``"train"``, ``"loop"``,
            ``"tail"``, ``"bridge"``, ``"free"``) giving the number
            of atoms in that state as a function of time.
        """
        t0 = perf_counter()

        confs_t = dict()
        args = (confs_t,)
        nframes = self.loop_trajectory('confs_t'+option, args)
        confs_t = ass.rearrange_dict_keys(confs_t)

        conforms_t = {'time' : ass.numpy_keys( confs_t[ list(confs_t.keys())[0] ] ) }
        conforms_t.update({k: ass.numpy_values(c) for k,c in confs_t.items()})
        tf = perf_counter() - t0
        ass.print_time(tf,inspect.currentframe().f_code.co_name,nframes)

        return conforms_t


class Analysis_Crystals(Analysis):
    """Placeholder subclass of :class:`Analysis` for crystalline systems.

    Currently this simply forwards to :class:`Analysis` and stores a
    ``topol`` flag; it exists to provide a hook for future
    crystal-specific analysis methods.

    Parameters
    ----------
    molecular_system
        Topology / trajectory specification forwarded to
        :class:`Analysis`.
    memory_demanding : bool, optional
        Passed through to :class:`Analysis` to control frame storage.
    topol : bool, optional
        Stored flag indicating whether topology information is
        available.
    """
    def __init__(self,molecular_system,memory_demanding=True,topol=True):
        super().__init__(molecular_system,memory_demanding)
        self.topol =True
        return
