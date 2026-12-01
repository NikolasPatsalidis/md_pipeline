"""High-level driver: supraClass (single or multiple trajectories) and multy_traj.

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
from .analysis import *




class supraClass():
    """High-level convenience wrapper around the analysis classes.

    This class hides the details of choosing between
    :class:`Analysis` and :class:`Analysis_Confined`, manages
    multiple-trajectory handling via :class:`multy_traj`, and exposes
    a small, user-friendly API for computing structural and dynamical
    properties.

    Parameters
    ----------
    topol_file : str
        Path to the topology / .gro or .dat file used to initialise the
        molecular system.
    connectivity_info : list or str
        Connectivity / (Sequence of .itp files, str of .itp file or .dat file force-field information passed on to the
        underlying :class:`Analysis` class.
    memory_demanding : bool, optional
        If ``True``, trajectories are streamed from disk instead of
        being kept entirely in memory.
    keep_frames : tuple of (int or None, int or None), optional
        Frame indices that delimit the time window to keep when
        reading trajectories.
    **kwargs
        Additional keyword arguments forwarded to :class:`Analysis` or
        :class:`Analysis_Confined`.
    """

    def __init__(self, topol_file, connectivity_info,
                 memory_demanding=False, keep_frames=(None,None), **kwargs):
        """Initialise the underlying analysis object and trajectory window.

        The appropriate analysis backend is selected based on the
        presence of the ``'conftype'`` keyword (confined vs unconfined
        systems). All other keyword arguments are forwarded untouched
        to the backend class.
        """
        # Choose the appropriate system class based on confinement type
        if 'conftype' not in kwargs:
            systemClass = Analysis
        else:
            systemClass = Analysis_Confined

        # Initialize MD analysis object
        # by keyword: Analysis and Analysis_Confined order their optional arguments differently
        self.mdobj = systemClass(topol_file, connectivity_info, memory_demanding=memory_demanding, **kwargs)
        self.keep_frames = keep_frames  # store frames to keep

    def set_keep_frames(self, num_start=None, num_end=None):
        """Set the trajectory frame window to keep in memory."""
        self.keep_frames = (num_start, num_end)

    def get_property(self, trajf, funcname, *func_args, **func_kwargs):
        """Compute a property by applying a method over trajectories.

        Parameters
        ----------
        trajf : str or sequence of str
            Trajectory file(s) to process.
        funcname : str
            Name of the method of this class that is applied to each
            trajectory (e.g. ``"computeDynamics"``).
        *func_args, **func_kwargs
            Additional arguments forwarded to the selected method.

        Returns
        -------
        object
            Whatever object is returned by
            method: multy_traj.multiple_trajectory` for the chosen
            property ('func') function.
        """
        self.traj_files = trajf  # remember which files were used for potential deallocation
        func = getattr(self, funcname)  # method of supraClass used as callback for each trajectory
        # Dispatch over all trajectories with multy_traj, which handles looping and aggregation
        data = multy_traj.multiple_trajectory(trajf, func, *func_args, **func_kwargs)
        return data

    def dealloc_timeframes(self):
        """Delete cached trajectory frames to free memory if applicable."""
        try:
            # Only delete if multiple trajectory files were used; single-trajectory cases are cheap
            if type(self.traj_files) is not str:
                del self.mdobj.timeframes
                self.mdobj.timeframes = dict()  # reset to empty dictionary
        except:
            # Warning if unable to deallocate; memory may fill but not critical
            pass
            logger.warning('WARNING: timeframes not been able to deallocated. Unless you have multiple trajectories you should not have any problem other than filling the memory')

    def read_timeframes(self, trajf):
        """Read trajectory frames from file, respecting memory settings.

        If ``memory_demanding`` is ``False`` all frames up to
        ``keep_frames`` are read into :attr:`mdobj.timeframes`. For
        memory-demanding cases only streaming is prepared and the
        frames are not fully cached.
        """
        if not self.mdobj.memory_demanding:
            # In non-memory-demanding mode we cache all frames up to num_end
            num_end = 1e16 if self.keep_frames[1] is None else self.keep_frames[1]
            self.mdobj.read_file(trajf, num_end)  # read frames into memory
            # Restrict cached frames to desired window, if requested
            if not self.keep_frames == (None, None):
                self.mdobj.cut_timeframes(*self.keep_frames)
        else:
            self.mdobj.setup_reading(trajf)  # streaming mode: only prepare reader state
            # nothing is cached to cut: loop_trajectory uses only the frames in this window
            self.mdobj.stream_window = tuple(self.keep_frames)

    def handleCharge(self, appendhydro=[]):
        """Add ghost hydrogens and append atoms if requested.

        This is a thin wrapper around :mod:`add_atoms` helpers.
        """
        if len(appendhydro) > 0:
            add_atoms.add_ghost_hydrogens(self.mdobj, appendhydro)  # add ghost H
            add_atoms.append_atoms(self.mdobj, 'ghost')  # append to system

    def handleWeights(self, ft, dynOptions):
        """Prepare weight arrays for dynamics / TACF, MSD, etc. calculations.

        This separates selection masks in ``ft`` from per-entity weights
        and moves the latter into ``dynOptions`` where the inner kernels
        expect them.
        """
        # Extract degree weights from filter if present
        if 'degree' in ft:
            weights = ft['degree']
            ft = {t: v for t, v in ft.items() if t != 'degree'}
        # Handle weights in dynamic options
        if 'w' in dynOptions:
            if 'degree' in ft:
                dynOptions['weights_t'] = weights
            del dynOptions['w']  # remove 'w' key
        return ft, dynOptions

    @staticmethod
    def check_direction(direction):
        """Validate and convert a 3D direction vector to a NumPy array."""
        if len(direction) != 3:
            raise Exception('direction must be a 3D vector (list) or np.array')
        td = type(direction)
        if not (td is list or td is type(np.ones(3)) or td is tuple):
            raise Exception('direction is not the proper type')
        return np.array(direction)

    def computeTACF(self, prop, xt, ft, dynOptions):
        """Compute time autocorrelation function (TACF) for a property.
        Parameters
        ----------
        prop : str, property name
        xt : trajectory coordinates
        ft : filter options
        dynOptions : additional options for TACF
        """
        ft, dynOptions = self.handleWeights(ft, dynOptions)  # process weights
        if len(ft) > 0:
            # Compute TACF for each subset
            dyn = {k: self.mdobj.TACF(prop, xt, fs, **dynOptions) for k, fs in ft.items()}
            dyn['system'] = self.mdobj.TACF(prop, xt)  # also compute for the whole system
        else:
            dyn = self.mdobj.TACF(prop, xt)  # compute for full system
        return dyn

    def computeDynamics(self, prop, xt, ft, dynOptions):
        """Compute dynamics property (e.g., MSD, Fs) for trajectories."""
        ft, dynOptions = self.handleWeights(ft, dynOptions)  # handle weights
        if len(ft) > 0:
            # Compute property for each filter subset
            dyn = {k: self.mdobj.Dynamics(prop, xt, fs, **dynOptions) for k, fs in ft.items()}
            dyn['system'] = self.mdobj.Dynamics(prop, xt, **dynOptions)  # full system
        else:
            dyn = self.mdobj.Dynamics(prop, xt, **dynOptions)  # full system
        return dyn

    def computeKinetics(self, filt_t):
        """Compute kinetics from filtered trajectory data.
        Parameters
        ----------
        filt_t : dict, filtered trajectory masks
        Returns
        -------
        kinetics : dict, kinetics results with 'res', 'nonres', and 'time'
        """
        kinetics = dict()
        for key, ft in filt_t.items():
            # Invert filter for non-residence calculation
            ftads = {t: np.logical_not(v) for t, v in ft.items()}
            kinet = self.mdobj.Kinetics(ftads)
            kinetics[f'{key}-nonres'] = kinet['K'].copy()
            kinet = self.mdobj.Kinetics(ft)  # non-resident
            kinetics[f'{key}-res'] = kinet['K'].copy()
        kinetics['time'] = kinet['time'].copy()  # common time array
        return kinetics


    def residence_dynamics(self, trajf, topol_vec, filters = None):
        """Compute residence dynamics for a segmental molecule.
        Parameters
        ----------
        trajf : str or list, trajectory file(s) to analyze
        topol_vec : defines the segement
        filters : dict of filters
        Returns
        -------
        kinetics : dict, residence/non-residence kinetics with fraction and time arrays
        """


        # Load frames
        self.read_timeframes(trajf)

        # Segment CM and filters
        cm_t, filt_t = self.mdobj.calc_segCM_t(topol_vec, filters=filters)

        # Release memory
        self.dealloc_timeframes()

        # Compute kinetics
        kinetics = self.computeKinetics(filt_t)

        # Residence fractions
        for key, ft in filt_t.items():
            fraction = np.array([np.count_nonzero(f)/f.shape[0] for f in ft.values()])
            kinetics[f'{key}-fraction'] = fraction

        return kinetics

    def conductivity(self, trajf, ions_topol_vec, direction=[1,1,1],
                      filters=dict(), multy_origin=True, every=1,
                      both_times=True, both_pairs=True):
        """Compute ionic conductivity via self and distinct MSD terms.

        Calculates charge-weighted self-diffusion and cross-correlation
        (distinct) terms for ionic conductivity. Center-of-mass trajectories
        are multiplied by ion charges before computing MSD.

        Parameters
        ----------
        trajf : str or list
            Trajectory file path(s) to analyze.
        ions_topol_vec : list of str
            List of ion identifiers (molecule names or segment types)
            to include in the conductivity calculation.
        direction : array-like, optional
            Projection direction for anisotropic conductivity, e.g.,
            [1,0,0] for x-direction only. Default [1,1,1] uses all directions.
        filters : dict, optional
            Trajectory filters to apply, e.g., {'region': region_filter}.
            Each filter produces a separate distinct-term calculation.
        multy_origin : bool, optional
            If True (default), use multiple time origins for averaging.
        every : int, optional
            Stride between successive time origins. Default 1.
        both_times : bool, optional
            If True (default), require filter True at both t0 and tau.
        both_pairs : bool, optional
            If True (default), require filter True for both particles i and j
            in cross-correlation terms.

        Returns
        -------
        diffusion_self : dict
            Self-diffusion MSD results keyed by ion type, e.g.,
            {'Na': {'time': ..., 'MSD': ...}}.
        diffusion_distinct : dict
            Distinct (cross) MSD results keyed by ion pairs, e.g.,
            {'Na--Cl': {'time': ..., 'cross_TSD': ...}}.
        """
        # handle options
        direction = self.check_direction(direction)
        
        dynOptions = {'multy_origin':multy_origin, 
                        'every':every, 
                        'both_times':both_times,
                        'both_pairs':both_pairs
                     }
        if both_times:
            dynOptions_self = {'filt_option':'strict'}
        else:
            dynOptions_self = {'filt_option':'simple'}


        # Load trajectory frames
        self.read_timeframes(trajf)
        ions_info = dict()
        diffusion_self = dict()
        # self terms and self diffusion
        for ion in ions_topol_vec:
            t_ion = perf_counter()
            # Compute 0) segment center-of-mass trajectory 1) filter(s) trajectory
            cmt, ft, seg_ids = self.mdobj.calc_segCM_t(ion, filters=filters, return_seg_ids = True)
            # Apply directional projection if required
            if not (direction == np.ones(3)).all():
                cmt = {t: c * direction for t, c in cmt.items()}
            
            # shape (nions, 1)
            ion_charge = self.mdobj.atom_charge[seg_ids].sum(axis=1, keepdims=True)
            
            ions_info[f'cmt_{ion}'] = cmt
            ions_info[f'z_{ion}'] = ion_charge
            ions_info[f'zcmt_{ion}'] = { t : c*ion_charge for t, c in cmt.items() }
            ions_info[f'ft_{ion}'] = ft
            nions = len(cmt[list(cmt.keys())[0]])
            ions_info[f'nions_{ion}'] = nions

            # Compute MSD from projected coordinates
            temp_dict = self.computeDynamics('MSD', ions_info[f'zcmt_{ion}'], ft, dynOptions_self)
            if ft is None or len(ft)==0:
                diffusion_self[f'{ion}'] = {k.replace('MSD','TSD'): v*nions if k != 'time' else v
                                            for k, v in temp_dict.items()}
            else:
                for key in temp_dict.keys():
                    diffusion_self[f'{ion}__{key}'] = {k.replace('MSD','TSD'): v*nions if k != 'time' else v
                                                       for k, v in temp_dict[key].items()}

            print(f'Self diffusion {ion}: {perf_counter() - t_ion:.3f} sec', flush=True)

        # distinct terms
        diffusion_distinct = dict()
        for idx1, ion1 in enumerate(ions_topol_vec):
            zcm1 = ions_info[f'zcmt_{ion1}']
            ft1 = ions_info[f'ft_{ion1}']
            for idx2, ion2 in enumerate(ions_topol_vec):
                if idx2 < idx1: 
                    continue # avoid recalculating twice the cross-dinstict terms 
                t_cross = perf_counter()
                zcm2 = ions_info[f'zcmt_{ion2}']
                ft2 = ions_info[f'ft_{ion2}']
                
                avoid_self = ion1 == ion2 
                diffusion_distinct[f'{ion1}--{ion2}'] = self.mdobj.crossDynamics(
                    zcm1, zcm2, None, None, **dynOptions, avoid_self = avoid_self)
                for key in ft1.keys():
                    f1 = ft1[key]
                    f2 = ft2[key]
                    avoid_self = ion1 == ion2
                    diffusion_distinct[f'{ion1}--{ion2}__{key}'] = self.mdobj.crossDynamics(
                    zcm1, zcm2, f1, f2, avoid_self = avoid_self, **dynOptions)
                print(f'Distinct {ion1}--{ion2}: {perf_counter() - t_cross:.3f} sec', flush=True)

        self.dealloc_timeframes()
        
        diffusion = dict()
        for key in diffusion_self.keys():
            diffusion[f'self_{key}'] = diffusion_self[key]
        for key in diffusion_distinct.keys():
            diffusion[f'distinct_{key}'] = diffusion_distinct[key]
        
        return diffusion
    	

    def cluster_dynamics(self, trajf, mol, rcut, method='min'):
        """Compute cluster-size time evolution and isolated/clustered kinetics.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        mol : str, molecule name
        rcut : float, cutoff distance for clustering
        method : str, clustering method ('min' default)
        Returns
        -------
        kinet : dict, includes cluster sizes, isolated/in-cluster kinetics and time
        """
        # Load trajectory
        self.read_timeframes(trajf)
        data = self.mdobj.calc_cluster_size_t(mol, rcut, method)
        self.dealloc_timeframes()

        # Number of molecules of this type
        n = np.unique(self.mdobj.mol_ids[self.mdobj.mol_names == mol]).shape[0]

        # Cluster membership per time
        clusters_time = data['clusters']

        isol = dict()
        # Identify isolated molecules (clusters of size 1)
        for k, clusters in clusters_time.items():
            isisolated = np.zeros(n, dtype=bool)
            for c in clusters:
                if len(c) == 1:
                    mid = list(c)[0]
                    isisolated[mid] = True
            isol[k] = isisolated

        # Complement: molecules in clusters
        notisol = {t: np.logical_not(v) for t, v in isol.items()}

        kinet = dict()

        # Kinetics of isolated molecules
        det = self.mdobj.Kinetics(isol)
        kinet['isolated'] = det['K']

        # Kinetics of clustered molecules
        att = self.mdobj.Kinetics(notisol)
        kinet['in cluster'] = att['K']

        # Add cluster-size time data
        kinet.update(data)

        return kinet

    def cluster_size(self, trajf, mol, rcut, method='min'):
        """Compute cluster-size evolution for a given molecule type.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        mol : str, molecule name
        rcut : float, cutoff distance for clustering
        method : str, clustering method ('min' default)
        Returns
        -------
        dyn : dict, cluster-size data over time
        """
        # Load frames
        self.read_timeframes(trajf)

        # Compute cluster size per frame
        dyn = self.mdobj.calc_cluster_size_t(mol, rcut, method)

        # Free memory
        self.dealloc_timeframes()

        return dyn


    def dynamic_structure_factor(self, trajf, q, filters=dict(), dynOptions=dict()):
        """Compute the dynamic structure factor Fs(q,t).
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        q : array-like, wavevector(s)
        filters : dict, selection filters for atoms/segments
        dynOptions : dict, extra options for dynamics calculation
        Returns
        -------
        dyn : dict, dynamic structure factor data
        """
        # Load trajectory frames
        self.read_timeframes(trajf)

        # Insert q into options
        dynOptions["q"] = q

        # Determine which IDs to use (polymer or atoms)
        try:
            ids = self.mdobj.polymer_ids
        except:
            ids = self.mdobj.at_ids

        # Extract coordinates through time
        coords_t, ft = self.mdobj.calc_coords_t(ids, filters=filters)

        # Compute Fs(q,t)
        dyn = self.computeDynamics('Fs', coords_t, ft, dynOptions)

        # Free cached frames
        self.dealloc_timeframes()

        return dyn


    def segmental_dynamics(self, trajf, topol_vec=4, filters=dict(),
                           prop='P1', dynOptions=dict()):
        """Compute segmental reorientation dynamics.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        topol_vec : int, index defining segment vector
        filters : dict, selection filters
        prop : str, correlation type (e.g. 'P1')
        dynOptions : dict, options for dynamics computation
        Returns
        -------
        dyn : dict, segmental dynamics results
        """
        self.read_timeframes(trajf)

        # Segment vectors over time
        seg_t, fseg = self.mdobj.calc_vectors_t(topol_vec, filters=filters)

        # Compute correlation dynamics
        dyn = self.computeDynamics(prop, seg_t, fseg, dynOptions)

        self.dealloc_timeframes()
        return dyn


    def segmental_dipole_dynamics(self, trajf, topol_vec,
                                  appendhydro=[], filters=dict(),
                                  prop='P1', dynOptions=dict()):
        """Compute segmental dipole-moment dynamics.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        topol_vec : int, segment vector index
        appendhydro : list, hydrogens to include for charge handling
        filters : dict, selection filters
        prop : str, correlation function type
        dynOptions : dict, dynamics options
        Returns
        -------
        dyn : dict, dipole dynamics results
        """
        self.read_timeframes(trajf)

        # Adjust partial charges if hydrogens added
        self.handleCharge(appendhydro)

        # Dipole moment time series
        dm_t, fdm = self.mdobj.calc_segmental_dipole_moment_t(topol_vec, filters=filters)

        dyn = self.computeDynamics(prop, dm_t, fdm, dynOptions)

        self.dealloc_timeframes()
        return dyn


    def segmental_desorption(self, trajf, topol_vec, kin=['des','ads'], method='space'):
        """Compute segmental desorption/adsorption kinetics.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        topol_vec : int, segment vector index
        kin : str or list, which kinetics to compute ('des','ads', or both)
        method : str, filtering method ('space' or 'conf')
        Returns
        -------
        kinetics : dict, desorption/adsorption kinetics and time data
        """
        # Define filtering scheme
        if method == 'space':
            filt = {'space': self.mdobj.adsorption_interval}
        elif method == 'conf':
            filt = {'conformations': ['train']}
        else:
            raise ValueError('method should be equal to "space" or "conf", you gave {}'.format(method))

        # Normalize/validate kin
        valuerror = 'acceptable values are "des","ads", ["des","ads"], you gave {}'.format(kin)
        if kin == 'des' or kin == 'ads':
            kin = [kin]
        else:
            try:
                for k in kin:
                    if k not in ['des', 'ads']:
                        raise ValueError(valuerror)
            except:
                raise ValueError(valuerror)

        self.read_timeframes(trajf)

        # Segment vectors with filter applied
        seg_t, fseg = self.mdobj.calc_vectors_t(topol_vec, filters=filt)

        # Merge multiple interval masks into a single one
        keys = list(fseg.keys())
        ft = {t: v for t, v in fseg[keys[0]].items()}
        for key in keys[1:]:
            for t in ft:
                ft[t] = np.logical_or(ft[t], fseg[key][t])

        kinetics = dict()
        # Compute adsorption/desorption kinetics
        for k in kin:
            if k == 'ads':
                ftads = {t: np.logical_not(v) for t, v in ft.items()}
                kinet = self.mdobj.Kinetics(ftads)
                kinetics['ads'] = kinet['K'].copy()

            if k == 'des':
                kinet = self.mdobj.Kinetics(ft)
                kinetics['des'] = kinet['K'].copy()

            # Add time array (same for both)
            kinetics['time'] = kinet['time'].copy()

        self.dealloc_timeframes()
        return kinetics


    def segmental_msd(self, trajf, topol_vec, direction=[1,1,1],
                      filters=dict(), dynOptions=dict()):
        """ Compute segmental mean-squared displacement (MSD).
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        topol_vec : int, index of segment vector
        direction : array-like, projection direction (e.g., [1,1,1])
        filters : dict, optional trajectory filters
        dynOptions : dict, MSD computation options
        Returns
        -------
        dyn : dict, MSD results
        """
        direction = self.check_direction(direction)

        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute 0) segment center-of-mass trajectory 1) filter(s) trajectory
        cmt, ft = self.mdobj.calc_segCM_t(topol_vec, filters=filters)

        # Apply directional projection if required
        if not (direction == np.ones(3)).all():
            cmt = {t: c * direction for t, c in cmt.items()}

        # Compute MSD from projected coordinates
        dyn = self.computeDynamics('MSD', cmt, ft, dynOptions)

        self.dealloc_timeframes()
        return dyn

    def dihedral_dynamics(self, trajf, phi, prop='sin', filters=dict(), dynOptions=dict()):
        """Compute dihedral angle time autocorrelation function (TACF).
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        phi : str, dihedral type to analyze
        prop : str, correlation property ('sin','cos', etc.)
        filters : dict, optional filters applied to dihedrals
        dynOptions : dict, TACF computation options
        Returns
        -------
        dyn : dict, TACF results
        """
        # Ensure dihedral type exists
        if phi not in self.mdobj.dihedral_types:
            raise ValueError('{} is not in dihedrals'.format(phi))

        # Load frames
        self.read_timeframes(trajf)

        # Compute dihedral angles over time
        phit, ft = self.mdobj.calc_dihedrals_t(phi, filters=filters)

        # Compute correlation function
        dyn = self.computeTACF(prop, phit, ft, dynOptions)

        self.dealloc_timeframes()
        return dyn


    def dihedral_distribution(self, trajf, phi, filters=dict(), degrees=True):
        """Compute distribution of a dihedral angle over simulation time.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        phi : str, dihedral type to analyze
        filters : dict, optional filters applied to dihedral values
        degrees : bool, convert values to degrees if True
        Returns
        -------
        distr : dict or array, dihedral distributions for each filter group
        """
        # Validate dihedral type
        if phi not in self.mdobj.dihedral_types:
            raise ValueError('{} is not in dihedrals'.format(phi))

        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute time-resolved dihedral values
        phit, ft = self.mdobj.calc_dihedrals_t(phi, filters=filters)

        # Initialize distribution groups
        distr = {'system': []}
        distr.update({k: [] for k in ft})

        # Accumulate dihedral values
        for t, dih in phit.items():
            distr['system'].extend(dih)
            for k in ft.keys():
                distr[k].extend(dih[ft[k][t]])

        # Convert to degrees if requested
        if degrees:
            scale = 180 / np.pi
            distr = {k: np.array(distr[k]) * scale for k in distr}
        else:
            distr = {k: np.array(distr[k]) * scale for k in distr}

        self.dealloc_timeframes()

        # If only one distribution, return it directly
        if len(distr) == 1:
            distr = distr[list(distr.keys())[0]]

        return distr


    def conformation_evolution(self, trajf, option=''):
        """Compute time evolution of chain conformations.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        option : str, conformation selection mode ('' for default)
        Returns
        -------
        confs : dict, conformations indexed by time
        """
        # Load trajectory
        self.read_timeframes(trajf)

        # Compute conformations across frames
        confs = self.mdobj.calc_conformations_t(option)

        self.dealloc_timeframes()
        return confs


    def density_profile(self, trajf, binl, dmax, offset=0, option='', mode='mass', flux=None, types=None):
        """Compute density profile along a spatial axis.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        binl : float, bin length
        dmax : float, maximum distance along axis
        offset : float, optional position offset
        option : str, selection mode for atoms/molecules
        mode : str, 'mass' or 'number' density
        flux : array-like, optional flux weighting
        types : list, optional atom/molecule types to include
        Returns
        -------
        densprof : array, density profile
        """
        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute density profile
        densprof = self.mdobj.calc_density_profile(binl, dmax, offset, option, mode, flux, types)

        self.dealloc_timeframes()
        return densprof


    def orientation(self, trajf, topol_vec, binl, dmax, offset=0, option=''):
        """Compute segmental orientation parameter (P2) along an axis.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        topol_vec : int or list, topology vector index(es)
        binl : float, bin length
        dmax : float, maximum distance
        offset : float, optional offset
        option : str, selection mode
        Returns
        -------
        p2 : array, orientation parameter P2 profile
        """
        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute P2 orientation parameter
        p2 = self.mdobj.calc_P2(topol_vec, binl, dmax, offset, option)

        # Clear memory of trajectory frames
        self.dealloc_timeframes()
        return p2


    def Rg(self, trajf, option=''):
        """Compute radius of gyration (Rg) of chains.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        option : str, optional selection mode
        Returns
        -------
        cha : array or dict, Rg values
        """
        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute Rg
        cha = self.mdobj.calc_Rg(option)

        # Clear memory
        self.dealloc_timeframes()
        return cha


    def chain_structure(self, trajf, binl, dmax, offset=0, option=''):
        """Compute chain structural characteristics (e.g., density, bond lengths).
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        binl : float, bin length
        dmax : float, maximum distance
        offset : float, optional offset
        option : str, optional selection mode
        Returns
        -------
        cha : dict or array, chain structure metrics
        """
        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute chain structural characteristics
        cha = self.mdobj.calc_chain_characteristics(binl, dmax, offset)

        # Clear trajectory frames from memory
        self.dealloc_timeframes()
        return cha

    def static_dipole_correlations(self, trajf, topol_vec, appendhydro=[], filters=dict()):
        """Compute static dipole moment correlations for segments.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        topol_vec : int or list, topology vector indices
        appendhydro : list, optional hydrogen atoms to append
        filters : dict, optional selection filters
        Returns
        -------
        corrs : array or dict, dipole moment correlation results
        """
        # Load trajectory frames
        self.read_timeframes(trajf)

        # Optionally append hydrogen atoms
        self.handleCharge(appendhydro)

        # Compute static dipole correlations
        corrs = self.mdobj.calc_segmental_dipole_moment_correlation(topol_vec, filters)

        # Clear memory
        self.dealloc_timeframes()
        return corrs


    def segmental_pair_distribution(self, trajf, binl, dmax, topol_vector, far_region=0.8):
        """Compute segmental pair distribution function.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        binl : float, bin length
        dmax : float, maximum distance
        topol_vector : int or list, topology vector indices
        far_region : float, cutoff for far regions, default 0.8
        Returns
        -------
        paird : array, segmental pair distribution function
        """
        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute segmental pair distribution
        paird = self.mdobj.calc_segmental_pair_distribution(binl, dmax, topol_vector, far_region)

        # Clear memory
        self.dealloc_timeframes()
        return paird


    def pair_distribution(self, trajf, binl, dmax, type1=None, type2=None,
                          intra=False, inter=False, far_region=0.8):
        """Compute pair distribution function (g(r)) between particle types.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        binl : float, bin length
        dmax : float, maximum distance
        type1 : int or str, optional first particle type
        type2 : int or str, optional second particle type
        intra : bool, include intra-molecular pairs
        inter : bool, include inter-molecular pairs
        far_region : float, cutoff for far regions
        Returns
        -------
        pd : array, pair distribution function
        """
        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute pair distribution
        pd = self.mdobj.calc_pair_distribution(binl, dmax, type1, type2, intra, inter, far_region)

        # Clear memory
        self.dealloc_timeframes()
        return pd


    def Sq(self, trajf, dq, qmax, method='inverse', qmin=2, dmin=0, dr=None, dmax=None, ids=None, direction=None):
        """Compute static structure factor S(q) from trajectory.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        dq : float, q increment
        qmax : float, maximum q
        method : str, 'inverse' for g(r) inversion or direct calculation
        qmin : float, minimum q
        dmin : float, minimum distance for inverse method
        dr : float, optional bin size for inverse method
        dmax : float, optional max distance for inverse method
        ids : list or array, optional particle IDs
        direction : array-like, optional direction vector
        Returns
        -------
        dat : dict, contains 'q', 'Sq', 'qmax', and 'Sqmax'
        """
        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute S(q) based on chosen method
        if method == 'inverse':
            if dr is None: dr = dq
            if dmax is None: dmax = qmax/10.0
            dat = self.mdobj.calc_Sq_byInverseGr(dr, dmax, dq, qmax, qmin, ids, direction)
        else:
            dat = self.mdobj.calc_Sq(qmin, dq, qmax, direction=None, ids=None)

        # Find qmax and Sqmax
        q = dat['q']; Sq = dat['Sq']
        dat.update({'qmax': q[q>1][Sq[q>1].argmax()], 'Sqmax': Sq.max()})

        # Clear memory
        self.dealloc_timeframes()
        return dat


    def get_dirs_for_stress_relaxation(self, u):
        """Get indices of stress components based on direction.
        Parameters
        ----------
        u : str or int, stress direction ('shear','normal','x','y','z','xy','xz','yz') or index
        Returns
        -------
        dirs : list of int, indices of stress components
        """
        valueErr = 'u (direction of stress) must be one of {shear, normal, x, y, z, xy, xz, yz, yx, zx, zy, 0-7}'
        if u == 'shear': dirs = [1,2,3,5,6,7]
        elif u == 'normal': dirs = [0,4,8]
        elif u == 'z': dirs = [8]
        elif u == 'y': dirs = [4]
        elif u == 'x': dirs = [0]
        elif u in ['xy','yx']: dirs = [1,3]
        elif u in ['xz','zx']: dirs = [2,6]
        elif u in ['yz','zy']: dirs = [5,8]
        else:
            try: dirs = [int(u)]
            except: raise ValueError(valueErr)
            else:
                if dirs[0]<0 or dirs[0]>8: raise ValueError(valueErr)
        return dirs


    def average_the_inner(self, srel, n, key):
        """Average inner dictionary values over multiple realizations.
        Parameters
        ----------
        srel : dict, nested structure {group:{i:{key:array}}}
        n : int, number of elements to average
        key : str, key to extract from inner dict
        Returns
        -------
        average_s : dict, averaged data with 'time' and 'g'
        """
        average_s = dict()
        for k in srel:
            average_s[k] = np.zeros(n, dtype=float)
            for i in srel[k]:
                average_s[k] += srel[k][i][key]
            average_s[k] /= len(srel[k])

        for k in srel:
            i0 = list(srel[k].keys())[0]
            average_s[k] = {'time': srel[k][i0]['time'], 'g': average_s[k]}
        return average_s


    def region_stress_relaxation(self, trajf, u='shear', filters=dict()):
        """Compute region-averaged stress relaxation correlations.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        u : str, stress direction
        filters : dict, optional masks for regions
        Returns
        -------
        average_s : dict, averaged stress correlation functions
        """
        dirs = self.get_dirs_for_stress_relaxation(u)

        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute stress tensor per timeframe
        stress_t, ft = self.mdobj.stress_per_t(filters=filters)

        # Prepare region-wise stress values
        vregion = {'system': {i: {t: np.mean(stress_t[t], axis=0)[i] for t in stress_t} for i in dirs}}
        if len(ft) != 0:
            vregion.update({k: {t: np.mean(stress_t[t][f[t]], axis=0) for t in stress_t} for k, f in ft.items()})

        # Compute relaxation using multy_tau_average
        srel = {k: {i: self.mdobj.multy_tau_average(v[i]) for i in dirs} for k, v in vregion.items()}

        # Average over inner indices
        average_s = self.average_the_inner(srel, len(stress_t), 'corr')

        # Clear memory
        self.dealloc_timeframes()
        return average_s


    def atom_stress_relaxation(self, trajf, u='shear', filters=dict(), dynOptions=dict()):
        """Compute atom-resolved stress relaxation correlations.
        Parameters
        ----------
        trajf : str or list, trajectory file(s)
        u : str, stress direction
        filters : dict, optional masks for atoms
        dynOptions : dict, optional dynamics computation options
        Returns
        -------
        average_s : dict or array, averaged stress correlation functions
        """
        dirs = self.get_dirs_for_stress_relaxation(u)

        # Load trajectory frames
        self.read_timeframes(trajf)

        # Compute stress tensor per timeframe
        stress_t, ft = self.mdobj.stress_per_t(filters=filters)

        # Extract stress components for desired directions
        sti = {i: {t: v[:, i] for t, v in stress_t.items()} for i in dirs}

        # Compute dynamics for each direction
        srel = {i: self.computeDynamics('scalar', st, ft, dynOptions) for i, st in sti.items()}

        # Handle region-based rearrangement if filters exist
        if len(ft) == 0:
            srel = {'system': srel}
        else:
            srel = ass.rearrange_dict_keys(srel)

        # Average over inner structure
        average_s = self.average_the_inner(srel, len(stress_t), 'scalar')

        # Return system if no regions
        if len(ft) == 0: return average_s['system']

        # Clear memory
        self.dealloc_timeframes()
        return average_s


class multy_traj():
    """Class for handling multiple trajectory files and averaging/wrapping their data."""

    def __init__(self):
        return

    @staticmethod
    def average_data(files,function,*fargs, **fkwargs):
        """Compute average and standard deviation over multiple files.
        Parameters
        ----------
        files : list, set, or tuple, trajectory file identifiers
        function : callable, function to read/process a single file
        fargs : additional positional arguments for function
        fkwargs : additional keyword arguments for function
        Returns
        -------
        averaged_data : dict, averaged data with added standard deviation fields
        """

        def ave1():
            """Average for dict-of-arrays data structure.

            Assumes that ``function`` returns a flat dict mapping keys
            to arrays of identical shape for each file.
            """
            ave_data = dict()
            # Initialize lists of values for each key from first file
            ldata = {k:[data[k]] for k in data}
            for i in range(1,len(files)):
                file = files[i]
                di = function(file,*fargs,**fkwargs)
                # Append each key's data from current file
                for k in ldata:
                    ldata[k].append( di[k])
            # Compute mean and std for each key across files
            for k in ldata:
                ave_data[k] = np.nanmean( ldata[k], axis=0 )
                ave_data[k+'_std'] =  np.nanstd( ldata[k], axis=0 )
                ave_data[k + '(rawlist)'] = ldata[k]
            return ave_data

        def ave2():
            """Average for dict-of-dict-of-arrays data structure.

            Used when ``function`` returns nested dictionaries (e.g.
            region -> property -> array) for each file.
            """
            ave_data = {k1:dict() for k1 in data}
            # Initialize lists of values for each nested key
            ldata = {k1:{k2: [data[k1][k2] ] for k2 in data[k1]} for k1 in data}
            for i in range(1,len(files)):
                file = files[i]
                di = function(file,*fargs,**fkwargs)
                # Append each nested key's data from current file
                for k1 in ldata:
                    for k2 in ldata[k1]:
                        ldata[k1][k2].append(di[k1][k2])
            # Compute mean and std for each nested key
            for k1 in ldata:
                for k2 in ldata[k1]:
                    ave_data[k1][k2] = np.nanmean( ldata[k1][k2], axis=0 )
                    ave_data[k1][k2+'_std'] =  np.nanstd( ldata[k1][k2], axis=0 )
                    ave_data[k1][k2 + '(rawlist)'] = ldata[k1][k2]
            return ave_data

        files = list(files)
        data = function(files[0],*fargs,**fkwargs)  # probe structure using first file

        # Choose appropriate averaging method based on the structure of the result
        if ass.is_dict_of_dicts(data):
            ave_method =  ave2
        elif type(data) is dict:
            ave_method = ave1
        else:
            raise Exception('Type of data and arrangement not recognized')

        averaged_data = ave_method()
        return averaged_data

    @staticmethod
    def wrap_the_data(data_to_wrap,wrapon):
        """Concatenate multiple datasets along a specified axis/key.
        Parameters
        ----------
        data_to_wrap : dict, data from multiple files
        wrapon : str, key to determine concatenation points
        Returns
        -------
        wraped_data : dict, concatenated data across files
        """
        wraped_data = dict()
        print(data_to_wrap.keys())  # debug aid: show contributing file keys
        for i,(file,data) in enumerate(data_to_wrap.items()):
            if i==0:
                wraped_data = data  # first file as base
                continue

            # Case for dict-of-dict data (e.g. region -> property -> array)
            if ass.is_dict_of_dicts(data):
                print(data.keys())
                # Save old wrap key values to determine overlapping time/coordinate overlap
                varw_old =  {k: wraped_data[k][wrapon] for k in wraped_data}
                for k,d  in data.items():
                    jp0 = d[wrapon][0]  # start of new segment
                    jp1 = d[wrapon][1]  # end of new segment
                    joint_point = jp0 if jp0 !=0 else jp1  # define joint point (skip leading zeros)
                    fk = varw_old[k]<joint_point  # old points before joint
                    # Cut overlapping points from old data
                    for ik in d:
                        try:
                            wraped_data[k][ik] = wraped_data[k][ik][fk]
                        except KeyError:
                            pass
                    fnk = d[wrapon]>=joint_point  # new points to append from current segment
                    # Append new points to wrapped data
                    for ik in d:
                        if  ik in wraped_data[k]:
                            ctupl = (wraped_data[k][ik], d[ik][fnk])
                        else:
                            ctupl =(d[ik][fnk],)
                        wraped_data[k][ik] = np.concatenate(ctupl)

            # Case for dict-of-array data (single-level dict)
            elif type(data) is dict:
                varw_old = wraped_data[wrapon]  # previous wrap key
                jp0 = data[wrapon][0]
                jp1 = data[wrapon][1]
                joint_point = jp0 if jp0 !=0 else jp1
                fk = varw_old<joint_point  # mask for old points to keep
                # cut overlapping old points
                for ik in data:
                    try:
                        wraped_data[ik] = wraped_data[ik][fk]
                    except KeyError:
                        pass
                fnk = data[wrapon]>=joint_point  # mask for new points to append
                for ik in data:
                    if ik in wraped_data:
                        ctupl = (wraped_data[ik], data[ik][fnk])
                    else:
                        ctupl = (data[ik][fnk],)
                    wraped_data[ik] = np.concatenate(ctupl)
            else:
                raise Exception('Unrecognized type of data for wrapping')
        return wraped_data

    @staticmethod
    def multiple_trajectory(files,function,*fargs,**fkwargs):
        """Process multiple trajectory files with averaging and optional wrapping.
        Parameters
        ----------
        files : str, list, tuple, set, or dict, input trajectory files
        function : callable, function to read/process a single file
        fargs : additional positional arguments for function
        fkwargs : additional keyword arguments for function (can include 'wrapon')
        Returns
        -------
        mult_data : dict or array, combined/averaged trajectory data
        """
        if 'wrapon' not in fkwargs:
            wrapon = 'time'  # default concatenation key
        else:
            wrapon = fkwargs['wrapon']

        type_files = type(files)

        # Case: dict of file sets or lists (e.g. grouping by state/ensemble)
        if type_files is dict:
            changing_args = ass.is_tuple_of_samesized_tuples(fargs)  # per-key argument tuples?
            if changing_args:
                # Each dict key gets its corresponding tuple of args
                if len(fargs) != len(files):
                    raise Exception('if you pass tuple of tuples then they should match dictionary size')
                return {k:
                        multy_traj.multiple_trajectory(f, function, *fargs[i], **fkwargs)
                        for i,(k,f) in enumerate(files.items())
                        }
            else:
                # Same args for all files in dict
                return {k:
                        multy_traj.multiple_trajectory(f, function, *fargs, **fkwargs)
                        for k,f in files.items()
                        }

        # Case: set of files -> only averaging, no wrapping
        if type_files is set:
            mult_data = multy_traj.average_data(files,function,*fargs,**fkwargs)

        # Case: list or tuple of files -> process each, then wrap in a single dataset
        elif type_files is list or type_files is tuple:
            data_to_wrap = dict()
            for file in files:
                type_file  = type(file)
                if type_file is set:
                    data = multy_traj.average_data(file,function,*fargs,**fkwargs)
                elif type_file is str:
                    data  =  function(file,*fargs,**fkwargs)
                # Use concatenated file names as key if set, else the filename itself
                if type_file is set:
                    key = '-'.join(file)
                else:
                    key = file
                data_to_wrap[key] = data
            # Wrap all processed files into single dataset
            mult_data = multy_traj.wrap_the_data(data_to_wrap,wrapon)

        # Case: single file
        elif type_files is str:
            mult_data = function(files,*fargs,**fkwargs)

        else:
            raise Exception('type {} is not recognized as file or files to read'.format(type_files))

        return mult_data
