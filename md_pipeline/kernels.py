"""Numba kernels: distances, minimum image, dynamics/TACF/kinetics kernels, property kernels.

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



@jit(nopython=True,fastmath=True,parallel=False)
def distance_kernel(d,coords,c):
    """
    Compute distances between a set of points and a single reference point.
    Parameters
    ----------
    d : np.ndarray, preallocated array to store distances
    coords : np.ndarray, array of n points with m dimensions
    c : np.ndarray, reference point coordinates
    Notes
    -----
    Updates distances in-place in `d` using Euclidean distance.
    """
    nd = coords.shape[1]  # number of dimensions of coordinate vectors
    for i in prange(d.shape[0]):  # loop over points whose distances are stored in d
        d[i] = 0
        for j in range(nd):
            rel = coords[i][j] - c[j]  # displacement in each dimension
            d[i] += rel * rel
        d[i] = d[i] ** 0.5  # final Euclidean distance
    return

@jit(nopython=True,fastmath=True,parallel=True)
def smaller_distance_kernel(d1,d2,c1,c2):
    """
    Compute the minimum distance from each point in c1 to all points in c2.
    Parameters
    ----------
    d1 : np.ndarray, preallocated array to store minimum distances for each point in c1
    d2 : np.ndarray, preallocated array for temporary distances from each c1[i] to c2
    c1 : np.ndarray, first set of n1 points in m dimensions
    c2 : np.ndarray, second set of n2 points in m dimensions
    Notes
    -----
    Updates d1 in-place with the minimum Euclidean distance from each point in c1 to points in c2.
    Each parallel iteration keeps its own running minimum (d2 is no longer used as a shared
    workspace, which raced between threads); d2 stays in the signature for compatibility.
    """
    for i in prange(c1.shape[0]):  # each iteration: one reference point in c1
        dmin = 1e16
        for j in range(c2.shape[0]):
            s = 0.0
            for k in range(c1.shape[1]):
                dx = c2[j,k] - c1[i,k]
                s += dx*dx
            if s < dmin:
                dmin = s
        d1[i] = np.sqrt(dmin)
    return

@jit(nopython=True,fastmath=True,parallel=True)
def smaller_distance_pbc_kernel(d1,c1,c2,box):
    """Like smaller_distance_kernel, with minimum-image distances in an orthorhombic box."""
    for i in prange(c1.shape[0]):
        dmin = 1e16
        for j in range(c2.shape[0]):
            s = 0.0
            for k in range(c1.shape[1]):
                dx = c2[j,k] - c1[i,k]
                dx -= box[k]*np.round(dx/box[k])
                s += dx*dx
            if s < dmin:
                dmin = s
        d1[i] = np.sqrt(dmin)
    return

@jit(nopython=True,fastmath=True)
def fill_property(prop,nv,i,j,value,mi,block_average):
    """Accumulate a correlation property and normalisation factor.

    Parameters
    ----------
    prop : ndarray
        Output array where the property is accumulated for lag
        ``j - i``.
    nv : ndarray
        Normalisation counts per lag, updated in place.
    i, j : int
        Time-origin and current-time indices.
    value : float
        Correlation value for this (i, j) pair.
    mi : float
        Effective multiplicity / weight for this pair.
    block_average : bool
        If ``True``, perform block averaging over contributions; if
        ``False``, accumulate raw sums.
    """

    idx = j-i
    if block_average:
        try:
            prop[idx] +=  value/mi
            nv[idx] += 1.0
        except:
            pass
    else:
        prop[idx] +=  value
        nv[idx] += mi

    return


@jit(nopython=True,fastmath=True,parallel=True)
def Kinetics_kernel(func,func_args,
                    Prop,nv,xt,wt=None,
                    block_average=False,
                    multy_origin=True):
    """Numba kernel for two-state kinetics correlations.

    Parameters
    ----------
    func : callable
        Inner kernel returning ``(value, mi)`` for a given time pair.
    func_args : callable
        Function building the argument tuple for ``func``.
    Prop : ndarray
        Output array for the kinetic observable, updated in place.
    nv : ndarray
        Normalisation counts per lag, updated in place.
    xt : ndarray
        Boolean time series over which kinetics is evaluated.
    wt : ndarray or None, optional
        Optional weights per time and entity.
    block_average : bool, optional
        If ``True``, use block averaging over time origins.
    multy_origin : bool, optional
        If ``True``, use multiple time origins; otherwise a single
        origin is used.
    """

    n = xt.shape[0]

    if multy_origin: mo = n
    else: mo = 1

    for i in range(mo):
        for j in prange(i,n):
            args = func_args(i,j,xt,None,wt)

            value,mi = func(*args)
            fill_property(Prop,nv,i,j,value,mi,block_average)

    for i in prange(n):
        Prop[i] /= nv[i]
    return

@jit(nopython=True,fastmath=True)
def Kinetics_inner__kernel(x0,xt):
    """Unweighted two-state kernel for Kinetics.

    Parameters
    ----------
    x0 : ndarray of bool
        State at the time origin.
    xt : ndarray of bool
        State at time ``t``.

    Returns
    -------
    value : float
        Number of entities that stayed in the state.
    m : float
        Number of entities that were initially in the state.
    """
    value = 0.0 ; m = 0.0
    for i in range(x0.shape[0]):
        if x0[i]:
            if xt[i]:
                value += 1.0
            m += 1.0
    return value,m

@jit(nopython=True,fastmath=True)
def Kinetics_inner_weighted__kernel(x0,xt,w0):
    """Weighted two-state kernel for Kinetics.

    Parameters
    ----------
    x0 : ndarray of bool
        State at the time origin.
    xt : ndarray of bool
        State at time ``t``.
    w0 : ndarray of float
        Weights per entity at the origin.

    Returns
    -------
    value : float
        Weighted number of entities that stayed in the state.
    m : float
        Sum of weights of entities initially in the state.
    """
    value = 0.0 ; m = 0.0
    for i in range(x0.shape[0]):
        if x0[i]:
            wi = w0[i]
            if xt[i]:
                value += wi
            m += wi
    return value,m

@jit(nopython=True,fastmath=True)
def get_zero__args(i,xt,ft,wt):
    """Return arguments for zero-time TACF kernels without filtering."""
    return (xt[i],)

@jit(nopython=True,fastmath=True)
def get_zero_filt__args(i,xt,ft,wt):
    """Return arguments for zero-time TACF kernels with filtering."""
    return (xt[i],ft[i])

@jit(nopython=True,fastmath=True)
def get_zero_weighted__args(i,xt,ft,wt):
    """Return arguments for zero-time weighted TACF kernels."""
    return (xt[i],  wt[i])

@jit(nopython=True,fastmath=True)
def get_zero_filt_weighted__args(i,xt,ft,wt):
    """Return arguments for zero-time filtered and weighted TACF kernels."""
    return (xt[i],ft[i],wt[i])

@jit(nopython = True,fastmath=True)
def mean__kernel(ifunc,x):
    """Compute mean value of a function over an array.

    Parameters
    ----------
    ifunc : callable
        Function applied element-wise to ``x``.
    x : ndarray
        Input data.

    Returns
    -------
    mean : float
        Sum of ``ifunc(x[i])``.
    mi : float
        Number of contributing elements.
    """
    mean =0.0 ; mi=0.0
    for i in range(x.shape[0]):
        mean += ifunc(x[i])
    mi = float(x.shape[0])
    return mean, mi

@jit(nopython = True,fastmath=True)
def mean_weighted__kernel(ifunc,x,w):
    """Compute weighted mean of a function over an array."""
    mean =0.0 ; mi=0.0
    for i in range(x.shape[0]):
        wi = w[i]
        mean += wi*ifunc(x[i])
        mi += wi
    return mean,mi

@jit(nopython = True,fastmath=True)
def mean_filt__kernel(ifunc,x,f):
    """Compute mean of a function over filtered elements."""
    mean =0.0 ; mi=0.0
    for i in range(x.shape[0]):
        if f[i]:
            mean+=ifunc(x[i])
            mi+=1.0
    return mean, mi

@jit(nopython = True,fastmath=True)
def mean_filt_weighted__kernel(ifunc,x,f,w):
    """Compute weighted mean of a function over filtered elements."""
    mean =0 ; mi=0
    for i in range(x.shape[0]):
        if f[i]:
            wi = w[i]
            mean+=wi*ifunc(x[i])
            mi+=wi
    return mean, mi


@jit(nopython = True,fastmath=True)
def secmoment__kernel(ifunc,x):
    """Compute second moment of a function over an array."""
    sec =0.0 ; mi=0.0
    for i in range(x.shape[0]):
        xi = ifunc(x[i])
        sec += xi*xi
    mi = float(x.shape[0])
    return sec, mi

@jit(nopython = True,fastmath=True)
def secmoment_weighted__kernel(ifunc,x,w):
    """Compute weighted second moment of a function over an array."""
    sec =0.0 ; mi=0.0
    for i in range(x.shape[0]):
        wi = w[i]
        xi = ifunc(x[i])
        sec += wi*xi*xi
        mi += wi
    return sec,mi

@jit(nopython = True,fastmath=True)
def secmoment_filt__kernel(ifunc,x,f):
    """Compute second moment over filtered elements."""
    sec =0.0 ; mi=0.0
    for i in range(x.shape[0]):
        if f[i]:
            xi = ifunc(x[i])
            sec+=xi*xi
            mi+=1.0
    return sec, mi

@jit(nopython = True,fastmath=True)
def secmoment_filt_weighted__kernel(ifunc,x,f,w):
    """Compute weighted second moment over filtered elements."""
    sec =0.0 ; mi=0.0
    for i in range(x.shape[0]):
        if f[i]:
            wi = w[i]
            xi = ifunc(x[i])
            sec+=wi*xi*xi
            mi+=w[i]
    return sec, mi


@jit(nopython=True,fastmath=True,parallel=True)
def TACF_kernel(func, func_args, inner_func,
              mean_func, secmoment_func, func_args_zero, inner_func_zero,
              Prop,nv,
              mu_val,mu_num,secmom_val,secmom_num,
              xt, ft=None, wt=None,
              block_average=False):
    """Numba kernel for trigonometric time autocorrelation functions.

    Parameters
    ----------
    func : callable
        Main TACF kernel applied to inner function values.
    func_args : callable
        Builder for (i, j) argument tuples of ``func``.
    inner_func : callable
        Low-level kernel (e.g. cosine or sine) applied to data.
    mean_func, secmoment_func : callable
        Kernels computing first and second moments at zero time.
    func_args_zero : callable
        Builder for zero-time argument tuples.
    inner_func_zero : callable
        Inner function evaluated at zero time.
    Prop : ndarray
        Output TACF array updated in place.
    nv : ndarray
        Normalisation counts per lag.
    mu_val, mu_num, secmom_val, secmom_num : ndarray
        Work arrays for mean and second-moment accumulation.
    xt : ndarray
        Time series of input values.
    ft : ndarray or None, optional
        Optional boolean filters.
    wt : ndarray or None, optional
        Optional weights per time and entity.
    block_average : bool, optional
        If ``True``, use block averaging over origins.
    """

    n= xt.shape[0]

    for i in range(n):

        args_zero = func_args_zero(i,xt,ft,wt)

        mu_val[i],mu_num[i] = mean_func(inner_func_zero,*args_zero)

        secmom_val[i],secmom_num[i] = secmoment_func(inner_func_zero,*args_zero)

        for j in prange(i,n):
            # Need to add an empty tuple for consistency of the dynprop__kernel
            kernel_args = tuple()
            args = (*func_args(i,j,xt,ft,wt), kernel_args)

            value,mi = func(inner_func,*args)

            fill_property(Prop,nv,i,j,value,mi,block_average)

    if block_average:
        for i in range(n):

            mui = mu_val[i]/mu_num[i]
            seci = secmom_val[i]/secmom_num[i]

            mui_square = mui*mui
            vari = seci - mui_square

            Prop[i] = (Prop[i]/nv[i] - mui_square)/vari

        return
    else:
        mu =0 ;nmu =0
        sec = 0;nsec =0
        for i in prange(n):
            mu+=mu_val[i]  ; nmu+=mu_num[i]
            sec+= secmom_val[i] ; nsec += secmom_num[i]
        mu/=nmu
        sec/=nsec

        mu_sq = mu*mu
        var = sec-mu_sq

        for i in prange(n):
            Prop[i] = (Prop[i]/nv[i] - mu_sq)/var

        return
@jit(nopython=True,fastmath=True,parallel=True )
def scalar_time_origin_average(Prop,nv,xt,every=1):
    """Average a scalar observable over multiple time origins.

    Parameters
    ----------
    Prop : ndarray
        Output array for the averaged observable.
    nv : ndarray
        Normalisation counts per lag.
    xt : ndarray
        Scalar time series.
    every : int, optional
        Spacing between time origins.
    """
    n = xt.shape[0]
    for i in range(0,n,every):
        s1 = xt[i]
        for j in prange(i,n):

            s2 = xt[j]

            value = s1*s2

            fill_property(Prop,nv,i,j,value,1.0,False)
    for i in prange(n):
        Prop[i] /= nv[i]
    return

@jit(nopython=True,fastmath=True,parallel=True)
def DynamicProperty_kernel(func,func_args,inner_func,
              Prop,nv,xt,ft,wt,
              block_average,multy_origin,
              every,kernel_args):
    """Generic Numba kernel for dynamical correlation properties.

    This routine underlies many single-particle dynamical observables
    (MSD, dipole correlations, segmental dynamics, etc.). It loops
    over time origins and time lags, constructs the appropriate
    arguments via ``func_args`` and applies the user-provided
    ``inner_func`` through ``func`` to accumulate the observable in
    ``Prop`` with normalisation counts ``nv``.

    Parameters
    ----------
    func : callable
        High-level kernel that takes ``inner_func`` and arguments
        built by ``func_args`` and returns ``(value, mi)``.
    func_args : callable
        Function building argument tuples for ``func`` given
        ``(i, j, xt, ft, wt, kernel_args)``.
    inner_func : callable
        Low-level function applied to the underlying vectors/scalars
        (e.g. displacement, orientation).
    Prop : ndarray
        Output array holding the accumulated dynamical property as a
        function of lag time.
    nv : ndarray
        Normalisation counts per lag, updated in place.
    xt : ndarray
        Time-resolved data (e.g. coordinates, vectors, scalars).
    ft : ndarray or None
        Optional boolean filters per time and entity.
    wt : ndarray or None
        Optional weights per time and entity.
    block_average : bool
        If ``True``, use block averaging over time origins.
    multy_origin : bool
        If ``True``, use multiple time origins; otherwise restrict to
        a single origin.
    every : int
        Interval between successive time origins.
    kernel_args : tuple
        Extra arguments forwarded to ``func_args`` and ``func``.
    """
    n = xt.shape[0]

    if multy_origin: mo = n
    else: mo = 1

    for i in range(0,mo,every):
        for j in prange(i,n):

            args = func_args(i,j,xt,ft,wt)
            value,mi = func(inner_func,*args,kernel_args)

            fill_property(Prop,nv,i,j,value,mi,block_average)

    for i in prange(n):
        Prop[i] /= nv[i]
    return

@jit(nopython=True, fastmath=True)
def cross_in_population(fit0, fitau, fjt0, fjtau, both_times, both_pairs):
    """Check if particle pair passes filter criteria for cross-correlation.
    
    Parameters
    ----------
    fit0, fitau : bool
        Filter values for particle i at t0 and tau.
    fjt0, fjtau : bool
        Filter values for particle j at t0 and tau.
    both_times : bool
        If True, require filter True at both t0 and tau.
    both_pairs : bool
        If True, require filter True for both particles i and j.
    
    Returns
    -------
    bool
        True if pair passes filter criteria.
    """
    if both_times and both_pairs:
        return fit0 and fitau and fjt0 and fjtau
    elif both_times and not both_pairs:
        return fit0 and fitau
    elif not both_times and both_pairs:
        return fitau and fjtau
    else:
        return fitau

@jit(nopython=True,fastmath=True,parallel=True)
def CrossDynamicProperty_kernel(Prop, nv, xt1, xt2,
                                 multy_origin, every, avoid_self):
    """Numba kernel for cross-correlation MSD between two trajectory sets.

    Computes the distinct diffusion term: sum over i,j of (Δr1_i · Δr2_j).
    When avoid_self=True, skips i=j pairs (for same-type distinct terms).

    Parameters
    ----------
    Prop : ndarray, shape (nframes,)
        Output array for accumulated cross-MSD values per lag time.
    nv : ndarray, shape (nframes,)
        Normalisation counts per lag, updated in place.
    xt1 : ndarray, shape (nframes, n1, D)
        Trajectory of particle set 1.
    xt2 : ndarray, shape (nframes, n2, D)
        Trajectory of particle set 2.
    multy_origin : bool
        If True, use multiple time origins; otherwise single origin.
    every : int
        Stride between successive time origins.
    avoid_self : bool
        If True, skip i=j pairs in the double sum.
    """
    nframes = xt1.shape[0]
    n1 = xt1.shape[1]
    n2 = xt2.shape[1]

    if multy_origin:
        mo = nframes
    else:
        mo = 1

    for t0 in range(0, mo, every):
        for tau in prange(t0, nframes):
            val = 0.0
            for i in range(n1):
                for j in range(n2):
                    if avoid_self and i == j:
                        continue
                    val += cross_TSD_kernel(xt1[t0, i], xt1[tau, i],
                                            xt2[t0, j], xt2[tau, j])
            idx = tau - t0
            Prop[idx] += val
            nv[idx] += 1.0

    for i in prange(nframes):
        if nv[i] > 0:
            Prop[i] /= nv[i]
    return


@jit(nopython=True,fastmath=True,parallel=True)
def CrossDynamicProperty_filterkernel(Prop, nv, xt1, xt2, ft1, ft2,
                                 multy_origin, every, avoid_self,
                                 both_times, both_pairs):
    """Numba kernel for cross-correlation MSD between two trajectory sets.

    Computes the distinct diffusion term: sum over i,j of (Δr1_i · Δr2_j).
    When avoid_self=True, skips i=j pairs (for same-type distinct terms).

    Parameters
    ----------
    Prop : ndarray, shape (nframes,)
        Output array for accumulated cross-MSD values per lag time.
    nv : ndarray, shape (nframes,)
        Normalisation counts per lag, updated in place.
    xt1 : ndarray, shape (nframes, n1, D)
        Trajectory of particle set 1.
    xt2 : ndarray, shape (nframes, n2, D)
        Trajectory of particle set 2.
    ft1 : ndarray, shape (nframes, n1)
        Filter mask for particle set 1.
    ft2 : ndarray, shape (nframes, n2)
        Filter mask for particle set 2.
    multy_origin : bool
        If True, use multiple time origins; otherwise single origin.
    every : int
        Stride between successive time origins.
    avoid_self : bool
        If True, skip i=j pairs in the double sum.
    both_times : bool
        If True, require filter True at both t0 and tau.
    both_pairs : bool
        If True, require filter True for both particles i and j.
    """
    nframes = xt1.shape[0]
    n1 = xt1.shape[1]
    n2 = xt2.shape[1]

    if multy_origin:
        mo = nframes
    else:
        mo = 1

    for t0 in range(0, mo, every):
        for tau in prange(t0, nframes):
            val = 0.0
            for i in range(n1):
                for j in range(n2):
                    if avoid_self and i == j:
                        continue
                    if not cross_in_population(ft1[t0, i], ft1[tau, i],
                                               ft2[t0, j], ft2[tau, j],
                                               both_times, both_pairs):
                        continue
                    val += cross_TSD_kernel(xt1[t0, i], xt1[tau, i],
                                            xt2[t0, j], xt2[tau, j])
            idx = tau - t0
            Prop[idx] += val
            nv[idx] += 1.0

    for i in prange(nframes):
        if nv[i] > 0:
            Prop[i] /= nv[i]
    return

@jit(nopython=True,fastmath=True)
def get__args(i,j,xt,ft,wt):
    """Build basic (unfiltered, unweighted) argument tuple for kernels.

    Parameters
    ----------
    i, j : int
        Time-origin and current-time indices.
    xt : ndarray
        Time-resolved data.
    ft, wt : any
        Unused here; kept for a uniform call signature.

    Returns
    -------
    tuple
        ``(xt[i], xt[j])``.
    """
    return (xt[i],xt[j])

@jit(nopython=True,fastmath=True)
def get_weighted__args(i,j,xt,ft,wt):
    """Build weighted argument tuple for kernels.

    Returns
    -------
    tuple
        ``(xt[i], xt[j], wt[i])``.
    """
    return (xt[i], xt[j],  wt[i])

@jit(nopython=True,fastmath=True)
def get_const__args(i,j,xt,ft,wt):
    """Build argument tuple with 'const' filter over an interval [i, j].

    The ``const`` mask is ``True`` only if all intermediate filters
    are ``True`` for a given entity.
    """
    const = np.empty_like(ft[i])
    for k in range(const.shape[0]):
        for t in range(i,j+1):
            const[k] = const[k] and ft[t][k]
    return (xt[i],xt[j],const)

@jit(nopython=True,fastmath=True)
def get_simple__args(i,j,xt,ft,wt):
    """Build argument tuple with simple per-time filter at origin i.

    Returns
    -------
    tuple
        ``(xt[i], xt[j], ft[i])``.
    """
    return (xt[i],xt[j],ft[i])

@jit(nopython=True,fastmath=True)
def get_simple_weighted__args(i,j,xt,ft,wt):
    """Build argument tuple with simple filter and weights at origin i."""
    return (xt[i],xt[j],ft[i],wt[i])


@jit(nopython=True,fastmath=True)
def get_strict__args(i,j,xt,ft,wt):
    """Build argument tuple with strict filtering at both times i and j.

    Returns
    -------
    tuple
        ``(xt[i], xt[j], ft[i], ft[j])``.
    """
    return (xt[i],xt[j],ft[i],ft[j])

@jit(nopython=True,fastmath=True)
def get_strict_weighted__args(i,j,xt,ft,wt):
    """Build argument tuple with strict filtering and weights at origin i.

    Returns
    -------
    tuple
        ``(xt[i], xt[j], ft[i], ft[j], wt[i])``.
    """
    return (xt[i],xt[j],ft[i],ft[j],wt[i])


@jit(nopython=True,fastmath=True)
def get_change__args(i,j,xt,ft,wt):
    """Build argument tuple to detect state changes between i and j.

    Returns
    -------
    tuple
        ``(xt[i], xt[j], ft[i], ft[j])``.
    """
    return (xt[i],xt[j],ft[i],ft[j])

@jit(nopython=True,fastmath=True)
def get_change_weighted__args(i,j,xt,ft,wt):
    """Build argument tuple for weighted state-change kernels.

    Returns
    -------
    tuple
        ``(xt[i], xt[j], ft[i], ft[j], wt[i])``.
    """
    return (xt[i],xt[j],ft[i],ft[j],wt[i])

@jit(nopython=True,fastmath=True)
def dynprop__kernel(inner_kernel,r1,r2,kernel_args):
    """Base kernel for unfiltered, unweighted dynamical properties.

    Parameters
    ----------
    inner_kernel : callable
        Function applied to each pair ``(r1[i], r2[i], *kernel_args)``.
    r1, r2 : ndarray
        Arrays of shape ``(N, ...)`` containing values at two times.
    kernel_args : tuple
        Extra arguments forwarded to ``inner_kernel``.

    Returns
    -------
    tot : float
        Sum of inner-kernel values over all entities.
    mi : float
        Number of contributing entities.
    """
    tot = 0
    mi = 0
    N = r1.shape[0]
    for i in prange(N):
        inner = inner_kernel(r1[i],r2[i],*kernel_args)
        tot+=inner
        mi+=1
    return tot,mi

@jit(nopython=True,fastmath=True)
def dynprop_simple__kernel(inner_kernel,r1,r2,ft0,kernel_args):
    """Dynamical kernel restricted to entities selected at origin.

    Only entities with ``ft0[i]`` true contribute.

    Parameters
    ----------
    inner_kernel : callable
        Function applied to each pair ``(r1[i], r2[i], *kernel_args)``.
    r1, r2 : ndarray
        Arrays of shape ``(N, ...)`` containing values at two times.
    ft0 : ndarray of bool
        Selection mask at the origin time.
    kernel_args : tuple
        Extra arguments forwarded to ``inner_kernel``.
    """
    tot = 0
    mi = 0
    N = r1.shape[0]
    for i in prange(N):
        if ft0[i]:
            inner = inner_kernel(r1[i],r2[i],*kernel_args)
            tot+=inner
            mi+=1
    return tot,mi

@jit(nopython=True,fastmath=True)
def dynprop_strict__kernel(inner_kernel,r1,r2,ft0,fte,kernel_args):
    """Dynamical kernel requiring entities to be selected at both times.

    Only entities with ``ft0[i] and fte[i]`` true contribute.

    Parameters
    ----------
    inner_kernel : callable
        Function applied to each pair ``(r1[i], r2[i], *kernel_args)``.
    r1, r2 : ndarray
        Arrays of shape ``(N, ...)`` containing values at two times.
    ft0, fte : ndarray of bool
        Selection masks at origin and end times respectively.
    kernel_args : tuple
        Extra arguments forwarded to ``inner_kernel``.
    """
    tot = 0
    mi = 0
    N = r1.shape[0]
    for i in prange(N):
        if ft0[i] and fte[i]:
            inner = inner_kernel(r1[i],r2[i],*kernel_args)
            tot+=inner
            mi+=1
    return tot,mi

@jit(nopython=True,fastmath=True)
def dynprop_change__kernel(inner_kernel,r1,r2,ft0,fte,kernel_args):
    """Dynamical kernel restricted to entities that change state.

    Only entities with ``ft0[i]`` true and ``fte[i]`` false contribute,
    i.e. that are selected at the origin but not at the end time.

    Parameters
    ----------
    inner_kernel : callable
        Function applied to each pair ``(r1[i], r2[i], *kernel_args)``.
    r1, r2 : ndarray
        Arrays of shape ``(N, ...)`` containing values at two times.
    ft0, fte : ndarray of bool
        Selection masks at origin and end times respectively.
    kernel_args : tuple
        Extra arguments forwarded to ``inner_kernel``.
    """
    tot = 0
    mi = 0
    N = r1.shape[0]
    for i in prange(N):
        if ft0[i] and not fte[i]:
            inner = inner_kernel(r1[i],r2[i],*kernel_args)
            tot+=inner
            mi+=1
    return tot,mi

@jit(nopython=True,fastmath=True)
def dynprop_const__kernel(inner_kernel,r1,r2,const,kernel_args):
    """Dynamical kernel restricted to entities with constant state.

    Only entities with ``const[i]`` true contribute.

    Parameters
    ----------
    inner_kernel : callable
        Function applied to each pair ``(r1[i], r2[i], *kernel_args)``.
    r1, r2 : ndarray
        Arrays of shape ``(N, ...)`` containing values at two times.
    const : ndarray of bool
        Boolean mask selecting entities that remain in a given state.
    kernel_args : tuple
        Extra arguments forwarded to ``inner_kernel``.
    """
    tot = 0
    mi = 0
    N = r1.shape[0]

    for i in prange(N):
        if const[i]:
            inner = inner_kernel(r1[i],r2[i],*kernel_args)
            tot+=inner
            mi+=1
    return tot,mi

@jit(nopython=True,fastmath=True)
def dynprop_weighted__kernel(inner_kernel,r1,r2,w,kernel_args):
    """Weighted dynamical kernel without additional filtering.

    Each entity contributes regardless of state; its contribution is
    multiplied by the corresponding weight ``w[i]``.

    Parameters
    ----------
    inner_kernel : callable
        Function applied to each pair ``(r1[i], r2[i], *kernel_args)``.
    r1, r2 : ndarray
        Arrays of shape ``(N, ...)`` containing values at two times.
    w : ndarray of float
        Weights applied to each entity.
    kernel_args : tuple
        Extra arguments forwarded to ``inner_kernel``.
    """
    tot = 0
    mi = 0
    N = r1.shape[0]
    for i in prange(N):
        inner = inner_kernel(r1[i],r2[i],*kernel_args)
        tot+=w[i]*inner
        mi+=w[i]
    return tot,mi

@jit(nopython=True,fastmath=True)
def dynprop_simple_weighted__kernel(inner_kernel,r1,r2,ft0,w,kernel_args):
    """Weighted simple dynamical kernel using origin-time selection.

    Only entities with ``ft0[i]`` true contribute; their contributions
    are multiplied by the corresponding weight ``w[i]``.

    Parameters
    ----------
    inner_kernel : callable
        Function applied to each pair ``(r1[i], r2[i], *kernel_args)``.
    r1, r2 : ndarray
        Arrays of shape ``(N, ...)`` containing values at two times.
    ft0 : ndarray of bool
        Selection mask at origin time.
    w : ndarray of float
        Weights applied to each entity.
    kernel_args : tuple
        Extra arguments forwarded to ``inner_kernel``.
    """
    tot = 0
    mi = 0
    N = r1.shape[0]
    for i in prange(N):
        if ft0[i]:
            inner = inner_kernel(r1[i],r2[i],*kernel_args)
            tot+=w[i]*inner
            mi+=w[i]
    return tot,mi

@jit(nopython=True,fastmath=True)
def dynprop_strict_weighted__kernel(inner_kernel,r1,r2,ft0,fte,w,kernel_args):
    """Weighted strict dynamical kernel (selected at both times).

    Only entities with ``ft0[i] and fte[i]`` true contribute; their
    contributions are multiplied by the corresponding weight ``w[i]``.

    Parameters
    ----------
    inner_kernel : callable
        Function applied to each pair ``(r1[i], r2[i], *kernel_args)``.
    r1, r2 : ndarray
        Arrays of shape ``(N, ...)`` containing values at two times.
    ft0, fte : ndarray of bool
        Selection masks at origin and end times respectively.
    w : ndarray of float
        Weights applied to each entity.
    kernel_args : tuple
        Extra arguments forwarded to ``inner_kernel``.
    """
    tot = 0
    mi = 0
    N = r1.shape[0]
    for i in prange(N):
        if ft0[i] and fte[i]:
            inner = inner_kernel(r1[i],r2[i],*kernel_args)
            tot+=w[i]*inner
            mi+=w[i]
    return tot,mi

@jit(nopython=True,fastmath=True)
def dynprop_change_weighted__kernel(inner_kernel,r1,r2,ft0,fte,w,kernel_args):
    """Weighted dynamical kernel for entities that change state.

    Only entities with ``ft0[i]`` true and ``fte[i]`` false contribute;
    their contributions are multiplied by the corresponding weight
    ``w[i]``.

    Parameters
    ----------
    inner_kernel : callable
        Function applied to each pair ``(r1[i], r2[i], *kernel_args)``.
    r1, r2 : ndarray
        Arrays of shape ``(N, ...)`` containing values at two times.
    ft0, fte : ndarray of bool
        Selection masks at origin and end times respectively.
    w : ndarray of float
        Weights applied to each entity.
    kernel_args : tuple
        Extra arguments forwarded to ``inner_kernel``.
    """
    tot = 0
    mi = 0
    N = r1.shape[0]
    for i in prange(N):
        if ft0[i] and not fte[i]:
            inner = inner_kernel(r1[i],r2[i],*kernel_args)
            tot+=w[i]*inner
            mi+=w[i]
    return tot,mi




@jit(nopython=True,parallel=True)
def numba_bin_count(d,bins,counter):
    """Count distances into bins using a simple histogram.

    Parameters
    ----------
    d : ndarray
        Distances to be binned.
    bins : ndarray
        Bin edges of length ``nbins + 1``.
    counter : ndarray
        Histogram array of length ``nbins`` updated in place.
    """
    for j in prange(bins.shape[0]-1):
        for i in range(d.shape[0]):
            if bins[j]<d[i] and d[i] <=bins[j+1]:
                counter[j] +=1
    return

@jit(nopython=True,fastmath=True)
def fcos_kernel(x):
    """Element-wise cosine kernel used in TACF and related routines.

    Parameters
    ----------
    x : ndarray or float
        Input angles in radians.

    Returns
    -------
    ndarray or float
        ``np.cos(x)`` with the same shape as ``x``.
    """
    return np.cos(x)

@jit(nopython=True,fastmath=True)
def fsin_kernel(x):
    """Element-wise sine kernel used in TACF and related routines.

    Parameters
    ----------
    x : ndarray or float
        Input angles in radians.

    Returns
    -------
    ndarray or float
        ``np.sin(x)`` with the same shape as ``x``.
    """
    return np.sin(x)

@jit(nopython=True,fastmath=True)
def cosCorrelation_kernel(x1,x2):
    """Compute product of cosines for two angle arrays.

    Parameters
    ----------
    x1, x2 : ndarray
        Angle arrays in radians with compatible shapes.

    Returns
    -------
    ndarray
        ``np.cos(x1) * np.cos(x2)``.
    """

    c1= np.cos(x1)
    c2 = np.cos(x2)
    return c1*c2

@jit(nopython=True,fastmath=True)
def sinCorrelation_kernel(x1,x2):
    """Compute product of sines for two angle arrays.

    Parameters
    ----------
    x1, x2 : ndarray
        Angle arrays in radians with compatible shapes.

    Returns
    -------
    ndarray
        ``np.sin(x1) * np.sin(x2)``.
    """

    s1= np.sin(x1)
    s2 = np.sin(x2)
    return s1*s2

@jit(nopython=True,fastmath=True)
def mult_kernel(r1,r2,*args):
    """Simple element-wise multiplication kernel ``r1 * r2``.

    Parameters
    ----------
    r1, r2 : ndarray
        Arrays with compatible shapes for element-wise multiplication.

    Returns
    -------
    ndarray
        Element-wise product ``r1 * r2``.
    """
    return r1*r2

@jit(nopython=True,fastmath=True)
def cos2th_kernel(r1,r2,*args):
    """Kernel returning :math:`\cos^2(\theta)` between two vectors.

    Parameters
    ----------
    r1, r2 : ndarray
        Vectors whose mutual angle is used.

    Returns
    -------
    float
        :math:`\cos^2(\theta)` for the angle between ``r1`` and ``r2``.
    """
    costh = costh_kernel(r1,r2)
    return costh*costh

@jit(nopython=True,fastmath=True)
def costh_kernel(r1,r2,*args):
    """Compute cosine of the angle between two vectors.

    Parameters
    ----------
    r1, r2 : ndarray
        Vectors whose angle is computed.

    Returns
    -------
    float
        Cosine of the angle between ``r1`` and ``r2``.
    """
    costh=0 ; rn1 =0 ;rn2=0
    n = r1.shape[0]
    for j in range(n):
        costh += r1[j]*r2[j]
        rn1 += r1[j]*r1[j]
        rn2 += r2[j]*r2[j]
    rn1 = rn1**0.5
    rn2 = rn2**0.5
    costh/=rn1*rn2
    return costh

@jit(nopython=True,fastmath=True)
def Fs_kernel(r1,r2,q):
    """Self-intermediate scattering function kernel for a single atom.

    Parameters
    ----------
    r1, r2 : array_like, shape (3,)
        Initial and final positions of a particle.
    q : float
        Scalar magnitude of the scattering vector.

    Returns
    -------
    float
        Contribution :math:`\cos( q (r_2 - r_1) )` using the summed
        Cartesian components, consistent with the original code.
    """
    ri =  q*(r2[0] +r2[1] + r2[2] - r1[0] - r1[1] -r1[2])
    return np.cos(ri)

@jit(nopython=True,fastmath=True)
def norm_square_kernel(r1,r2,*args):
    """Return squared norm of displacement between ``r1`` and ``r2``.

    Parameters
    ----------
    r1, r2 : ndarray, shape (N, ...)
        Coordinate arrays; the displacement is ``r2 - r1``.

    Returns
    -------
    float
        Squared norm :math:`|r_2 - r_1|^2` summed over all entries.
    """

    nm = 0
    for i in range(r1.shape[0]):
        ri = r2[i] - r1[i]
        nm+= ri*ri
    return nm

@jit(nopython=True,fastmath=True)
def cross_TSD_kernel(r1_0, r1_t, r2_0, r2_t):
    """Dot product of displacements for cross-correlation MSD.

    Computes (r1_t - r1_0) · (r2_t - r2_0) for distinct diffusion terms.

    Parameters
    ----------
    r1_0, r1_t : ndarray, shape (D,)
        Position of particle 1 at origin and lag time.
    r2_0, r2_t : ndarray, shape (D,)
        Position of particle 2 at origin and lag time.

    Returns
    -------
    float
        Dot product of the two displacement vectors.
    """
    dot = 0.0
    for d in range(r1_0.shape[0]): # typically, over the 3 dimensions
        dot += (r1_t[d] - r1_0[d]) * (r2_t[d] - r2_0[d])
    return dot


@jit(nopython=True,fastmath=True,parallel=True)
def costh__parallelkernel(r1,r2,*args):
    """Parallel average of cos(theta) over many vector pairs.

    Parameters
    ----------
    r1, r2 : ndarray, shape (M, D)
        Collections of ``M`` pairs of ``D``-dimensional vectors.

    Returns
    -------
    float
        Mean value of :math:`\cos(\theta)` over all pairs.
    """
    tot = 0
    for i in prange(r1.shape[0]):
        tot += costh_kernel(r1[i],r2[i])
    ave = tot/float(r1.shape[0])
    return ave

@jit(nopython=True,fastmath=True)
def costhsquare__kernel(costh,r1,r2,*args):
    """Fill array with :math:`\cos^2(\theta)` for each vector pair.

    Parameters
    ----------
    costh : ndarray
        Output array; on return ``costh[i] = cos^2(theta_i)``.
    r1, r2 : ndarray, shape (M, D)
        Collections of vector pairs.
    """
    for i in range(r1.shape[0]):
        costh[i] = cos2th_kernel(r1[i],r2[i])

@jit(nopython=True,fastmath=True)
def costhmean__kernel(r1,r2,*args):
    """Mean value of cos(theta) over all vector pairs.

    Parameters
    ----------
    r1, r2 : ndarray, shape (M, D)
        Collections of vector pairs.

    Returns
    -------
    float
        Mean value of :math:`\cos(\theta)` over all pairs.
    """
    mean =0
    for i in range(r1.shape[0]):
        costh = costh_kernel(r1[i],r2[i])
        mean+=costh
    ave = mean/r1.shape[0]
    return ave



@jit(nopython=True,fastmath=True)
def unwrap_coords_kernel(unc,k0,k1,b2,n,dim,box):
    """Unwrap coordinates across periodic boundaries for selected pairs.

    Parameters
    ----------
    unc : ndarray
        Unwrapped coordinates, modified in place.
    k0, k1 : ndarray of int
        Index arrays defining atom pairs.
    b2 : array_like
        Half box lengths per dimension.
    n : iterable of int
        Indices of pairs to process.
    dim : iterable of int
        Dimensions to consider (0, 1, 2).
    box : array_like
        Box lengths per dimension.

    Returns
    -------
    ndarray
        The modified coordinate array ``unc``.
    """
    for j in dim:
        for i in n:
            if unc[k0[i],j] - unc[k1[i],j] > b2[j]:
                unc[k1[i],j] += box[j]
            elif unc[k1[i],j] - unc[k0[i],j] > b2[j]:
                unc[k1[i],j] -= box[j]
    return unc

@jit(nopython=True,fastmath=True)
def end_to_end_distance(coords):
    """Return squared end-to-end distance of a chain.

    Parameters
    ----------
    coords : ndarray, shape (N, 3)
        Ordered chain coordinates.

    Returns
    -------
    float
        Squared end-to-end distance ``|r_0 - r_{N-1}|^2``.
    """
    rel = coords[0]-coords[coords.shape[0]-1]
    Ree2 = np.dot(rel,rel)
    return Ree2
@jit(nopython=True,fastmath=True)
def chain_characteristics_kernel(coords,mass,ch_cm,Gyt):
    """Kernel computing basic chain-shape invariants from coordinates.

    Returns
    -------
    Ree2 : float
        Squared end-to-end distance.
    Rg2 : float
        Squared radius of gyration.
    k2 : float
        Relative shape anisotropy.
    asph : float
        Asphericity.
    acyl : float
        Acylindricity.
    Rgxx_plus_yy, Rgxx_plus_zz, Rgyy_plus_zz : float
        Selected tensor element combinations used in diagnostics.
    """
    rel = coords[0]-coords[coords.shape[0]-1]
    Ree2 = np.dot(rel,rel)
    rccm = coords-ch_cm
    for i in range(rccm.shape[0]):
        Gyt+=mass[i]*np.outer(rccm[i],rccm[i])
    Gyt/=np.sum(mass)
    S =  np.linalg.eigvals(Gyt)
    S =-np.sort(-S) # sorting in desceanding order
    Rg2 =np.sum(S)
    #Shat = Gyt-Rg2*np.identity(3)/3
    asph = S[0] -0.5*(S[1]+S[2])
    acyl = S[1]-S[2]
    k2 = (asph**2 + 0.75*acyl**2)/Rg2**2

    Rgxx_plus_yy = Gyt[0][0] + Gyt[1][1]
    Rgxx_plus_zz = Gyt[0][0] + Gyt[2][2]
    Rgyy_plus_zz = Gyt[1][1] + Gyt[2][2]

    return Ree2, Rg2,k2,asph,acyl, Rgxx_plus_yy, Rgxx_plus_zz, Rgyy_plus_zz

@jit(nopython=True, fastmath=True,parallel=True)
def dihedral_values_kernel(dih_ids,coords,dih_val):
    """Compute dihedral angles for all quadruplets in ``dih_ids``.

    Parameters
    ----------
    dih_ids : ndarray, shape (M, 4)
        Atom index quadruplets defining dihedrals.
    coords : ndarray, shape (Natoms, 3)
        Cartesian coordinates.
    dih_val : ndarray, shape (M,)
        Output array filled with dihedral angles in radians.
    """
    for i in prange(dih_ids.shape[0]):
        r0 = coords[dih_ids[i,0]]
        r1 = coords[dih_ids[i,1]]
        r2 = coords[dih_ids[i,2]]
        r3 = coords[dih_ids[i,3]]
        dih_val[i] = calc_dihedral(r0,r1,r2,r3)
    return

@jit(nopython=True,fastmath=True)
def numba_sum_wfilt(x,filt):
    """Sum elements of ``x`` where ``filt`` is true.

    Parameters
    ----------
    x : ndarray
        Input array.
    filt : ndarray of bool
        Boolean mask of the same length as ``x``.

    Returns
    -------
    float
        Sum of ``x[i]`` over indices where ``filt[i]`` is true.
    """
    s = 0
    for i in range(x.shape[0]):
        if filt[i]:
            s += x[i]
    return s

@jit(nopython=True,fastmath=True,parallel=True)
def numba_parallel_sum_wfilt(x,filt):
    """Parallel version of :func:`numba_sum_wfilt`.

    Parameters
    ----------
    x : ndarray
        Input array.
    filt : ndarray of bool
        Boolean mask of the same length as ``x``.

    Returns
    -------
    float
        Sum of ``x[i]`` over indices where ``filt[i]`` is true.
    """
    s = 0
    for i in prange(x.shape[0]):
        if filt[i]:
            s += x[i]
    return s

@jit(nopython=True,fastmath=True)
def numba_sum(x):
    """Sum elements of a 1D array using a simple loop.

    Parameters
    ----------
    x : ndarray
        Input array.

    Returns
    -------
    float
        Sum of all elements of ``x``.
    """
    s =0
    for i in range(x.shape[0]):
        s+=x[i]
    return s

@jit(nopython=True,fastmath=True,parallel=True)
def numba_parallel_sum(x):
    """Parallel sum of a 1D array using Numba ``prange``.

    Parameters
    ----------
    x : ndarray
        Input array.

    Returns
    -------
    float
        Sum of all elements of ``x``.
    """
    s =0
    for i in prange(x.shape[0]):
        s+=x[i]
    return s


@jit(nopython=True,fastmath=True)
def minimum_image_relative_coords(relative_coords,box):
    """Apply minimum-image convention to relative coordinates.

    Parameters
    ----------
    relative_coords : ndarray, shape (N, 3)
        Relative displacement vectors.
    box : array_like, shape (3,)
        Box lengths in each Cartesian direction.

    Returns
    -------
    ndarray
        Array of shape ``(N, 3)`` with each displacement wrapped into
        the range ``[-box[j]/2, box[j]/2]``.
    """
    imaged_rel_coords = relative_coords.copy()
    for i in range(relative_coords.shape[0]):
        for j in range(3):
            if relative_coords[i][j] > 0.5*box[j]:
                imaged_rel_coords[i][j] -= box[j]
            elif relative_coords[i][j] < -0.5*box[j]:
                imaged_rel_coords[i][j] += box[j]
    return imaged_rel_coords


@jit(nopython=True,fastmath=True,parallel=True)
def minimum_image_distance(coords,cref,box):
        """Minimum-image distance from a reference point.

        Parameters
        ----------
        coords : ndarray, shape (N, 3)
            Coordinates of the points.
        cref : ndarray, shape (3,)
            Reference coordinate.
        box : array_like, shape (3,)
            Box lengths in each Cartesian direction.

        Returns
        -------
        ndarray
            Distances of each point to ``cref`` under minimum-image
            convention.
        """
        r = coords - cref

        for j in range(3):
            b = box[j]
            b2 = b/2
            fm = r[:,j] < - b2
            fp = r[:,j] >   b2
            r[:,j][fm] += b
            r[:,j][fp] -= b
        d = np.zeros(r.shape[0],dtype=float)
        for i in prange(r.shape[0]):
            for j in range(3):
                x = r[i,j]
                d[i] += x*x
            d[i] = np.sqrt(d[i])

        return d

@jit(nopython=True,fastmath=True,parallel=True)
def minimum_image_distance_coords(coords,cref,box):
        """Minimum-image distance and wrapped coordinates.

        Parameters
        ----------
        coords : ndarray, shape (N, 3)
            Original coordinates.
        cref : ndarray, shape (3,)
            Reference coordinate.
        box : array_like, shape (3,)
            Box lengths.

        Returns
        -------
        d : ndarray, shape (N,)
            Distances under minimum-image convention.
        imag_coords : ndarray, shape (N, 3)
            Corresponding wrapped coordinates.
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
        d = np.zeros(r.shape[0],dtype=float)
        for i in prange(r.shape[0]):
            for j in range(3):
                x = r[i,j]
                d[i] += x*x
            d[i] = np.sqrt(d[i])

        return d,imag_coords

@jit(nopython=True,fastmath=True,parallel=True)
def numba_Sq2(nc,v,q,Sq):
    """Accumulate static structure factor :math:`S(q)` from vectors.

    Parameters
    ----------
    nc : int
        Number of particles.
    v : ndarray, shape (Np, 3)
        Pair displacement vectors.
    q : ndarray, shape (Nq, 3)
        Scattering vectors.
    Sq : ndarray, shape (Nq,)
        Structure-factor array updated in place.
    """
    nq = q.shape[0]
    npairs = v.shape[0]
    nc = float(nc)
    s = np.empty_like(Sq)
    qm = -q
    for i in range(nq):
        s[i] = 0.0
    for j in prange(npairs):
        s += np.cos(np.dot(qm,v[j]))
    Sq += 2*s/nc

    return


@jit(nopython=True,fastmath=True,parallel=True)
def pair_vects(coords,box,v):
    """Compute all unique pair vectors under PBC.

    Parameters
    ----------
    coords : ndarray, shape (N, 3)
        Particle coordinates.
    box : array_like, shape (3,)
        Box lengths.
    v : ndarray, shape (N*(N-1)/2, 3)
        Output array filled with minimum-image pair displacement
        vectors.
    """
    n = coords.shape[0]
    coords = implement_pbc(coords,box)
    for i in prange(n):
        rel_coords = coords[i] - coords[i+1:]
        rc = minimum_image_relative_coords(rel_coords,box)
        idx_i = i*n
        for k in range(0,i+1):
            idx_i-=k
        for j in range(rc.shape[0]):
            v[idx_i+j] = rc[j]
    return



@jit(nopython=True,fastmath=True,parallel=True)
def pair_dists(coords,box,dists):
    """Compute all unique pair distances under PBC.

    Parameters
    ----------
    coords : ndarray, shape (N, 3)
        Particle coordinates.
    box : array_like, shape (3,)
        Box lengths.
    dists : ndarray, shape (N*(N-1)/2,)
        Output array filled with pair distances.
    """
    n = coords.shape[0]
    for i in prange(n):
        rel_coords = coords[i] - coords[i+1:]
        rc = minimum_image_relative_coords(rel_coords,box)
        dist = np.sum(rc*rc,axis=1)**0.5
        idx_i = i*n
        for k in range(0,i+1):
            idx_i-=k
        for j in range(rc.shape[0]):
            dists[idx_i+j] = dist[j]
    return

@jit(nopython=True,fastmath=True,parallel=True)
def numba_in_contact(coords1,coords2,box,dcut,contact):
    """Flag the points of ``coords1`` closer than ``dcut`` to any point of ``coords2``.

    Parameters
    ----------
    coords1 : ndarray, shape (N1, 3)
        Points to test.
    coords2 : ndarray, shape (N2, 3)
        Reference points (e.g. surface atoms).
    box : ndarray, shape (3,)
        Box lengths (minimum-image convention).
    dcut : float
        Contact distance.
    contact : ndarray of bool, shape (N1,)
        Output, True when a point is in contact.
    """
    n1 = coords1.shape[0]
    n2 = coords2.shape[0]
    dcut2 = dcut*dcut
    for i in prange(n1):
        for j in range(n2):
            d2 = 0.0
            for k in range(3):
                x = coords1[i,k] - coords2[j,k]
                x -= box[k]*np.round(x/box[k])
                d2 += x*x
            if d2 < dcut2:
                contact[i] = True
                break
    return

@jit(nopython=True,fastmath=True,parallel=True)
def numba_coordination(coords1,coords2,box,maxdist,coordination):
    """Compute coordination numbers within a cutoff between two sets.

    Parameters
    ----------
    coords1 : ndarray, shape (N1, 3)
        First set of coordinates.
    coords2 : ndarray, shape (N2, 3)
        Second set of coordinates.
    box : array_like, shape (3,)
        Box lengths.
    maxdist : float
        Cutoff distance.
    coordination : ndarray, shape (N1,)
        Output array with the number of neighbours per particle in
        ``coords1``.
    """
    n1 = coords1.shape[0]
    n2 = coords2.shape[0]
    for i in prange(n1):
        rel_coords = coords1[i] - coords2
        rc = minimum_image_relative_coords(rel_coords,box)
        dist = np.sqrt(np.sum(rc*rc,axis=1))
        for j in range(n2):
            if dist[j]<maxdist:
                coordination[i]+=1

    return

@jit(nopython=True,fastmath=True,parallel=True)
def pair_dists_general(coords1,coords2,box,dists):
    """Compute all pair distances between two sets under PBC.

    Parameters
    ----------
    coords1 : ndarray, shape (N1, 3)
        First set of coordinates.
    coords2 : ndarray, shape (N2, 3)
        Second set of coordinates.
    box : array_like, shape (3,)
        Box lengths.
    dists : ndarray, shape (N1*N2,)
        Output array where block ``i`` contains distances from
        ``coords1[i]`` to all ``coords2`` points.
    """
    n1 = coords1.shape[0]
    n2 = coords2.shape[0]
    for i in prange(n1):
        rel_coords = coords1[i] - coords2
        #rc=rel_coords
        rc = minimum_image_relative_coords(rel_coords,box)
        dists[i*n2:(i+1)*n2] = np.sum(rc*rc,axis=1)**0.5
        #for j in range(n2):
         #   dists[i*n2+j] = dist[j]
    return

@jit(nopython=True,fastmath=True)
def CM(coords,mass):
    """Centre of mass of a group of atoms.

    Parameters
    ----------
    coords : ndarray, shape (N, 3)
        Atomic coordinates.
    mass : ndarray, shape (N,)
        Atomic masses.

    Returns
    -------
    ndarray, shape (3,)
        Centre-of-mass position.
    """
    cm = np.sum(mass*coords.T,axis=1)/mass.sum()
    return cm

@jit(nopython=True,fastmath=True)
def implement_pbc(coords,boxsize):
    """Wrap coordinates back into the primary simulation box.

    Parameters
    ----------
    coords : ndarray, shape (N, 3)
        Possibly unwrapped coordinates.
    boxsize : array_like or float
        Box lengths; broadcasting rules apply.

    Returns
    -------
    ndarray
        Coordinates mapped into ``[0, boxsize)``.
    """
    cn = coords%boxsize
    return cn

@jit(nopython=True,fastmath=True)
def square_diff(x,c):
    """Relative squared deviation ``((x - c) / c)**2``.

    Parameters
    ----------
    x, c : float or ndarray
        Value and reference.

    Returns
    -------
    float or ndarray
        Relative squared deviation.
    """
    return ((x-c)/c)**2
@jit(nopython=True,fastmath=True)
def norm2(r):
    """Euclidean norm of a 1D vector.

    Parameters
    ----------
    r : ndarray, shape (N,)
        Input vector.

    Returns
    -------
    float
        :math:`|r|`.
    """
    x =0
    for i in range(r.shape[0]):
        x += r[i]*r[i]
    return x**0.5
@jit(nopython=True,fastmath=True)
def norm2_axis1(r):
    """Euclidean norm along axis 1 for a 2D array.

    Parameters
    ----------
    r : ndarray, shape (N, D)
        Input array.

    Returns
    -------
    ndarray, shape (N,)
        Norm of each row.
    """
    return (r*r).sum(axis=1)**0.5


@jit(nopython=True,fastmath=True)
def calc_dist(r1,r2):
    """Distance between two 3D points.

    Parameters
    ----------
    r1, r2 : ndarray, shape (3,)
        Cartesian coordinates.

    Returns
    -------
    float
        Euclidean distance ``|r2 - r1|``.
    """
    r = r2 - r1
    d = np.sqrt(np.dot(r,r))
    return d

@jit(nopython=True,fastmath=True)
def calc_angle(r1,r2,r3):
    """Bond angle formed by three points.

    Parameters
    ----------
    r1, r2, r3 : ndarray, shape (3,)
        Positions of atoms 1, 2, 3.

    Returns
    -------
    float
        Angle at ``r2`` in radians.
    """
    d1 = r1 -r2 ; d2 = r3-r2
    nd1 = np.sqrt(np.dot(d1,d1))
    nd2 = np.sqrt(np.dot(d2,d2))
    cos_th = np.dot(d1,d2)/(nd1*nd2)
    return np.arccos(cos_th)

@jit(nopython=True,fastmath=True)
def calc_dihedral(r1,r2,r3,r4):
    """Dihedral angle defined by four points.

    Parameters
    ----------
    r1, r2, r3, r4 : ndarray, shape (3,)
        Consecutive atom coordinates.

    Returns
    -------
    float
        Dihedral angle in radians using the IUPAC convention.
    """
    d1 = r2-r1
    d2 = r3-r2
    d3 = r4-r3
    c1 = np.cross(d1,d2)
    c2 = np.cross(d2,d3)
    n1 = c1/np.sqrt(np.dot(c1,c1))
    n2 = c2/np.sqrt(np.dot(c2,c2))
    m1= np.cross(n1,d2/np.sqrt(np.dot(d2,d2)))
    x= np.dot(n1,n2)
    y= np.dot(m1,n2)
    dihedral = np.arctan2(y, x)
    return dihedral


@jit(nopython=True,fastmath=True)
def numba_dipoles(pc,coords,segargs,dipoles):
    """Compute segment dipole moments from partial charges and positions.

    Parameters
    ----------
    pc : ndarray
        Partial charges per atom.
    coords : ndarray, shape (Natoms, 3)
        Atomic coordinates.
    segargs : ndarray
        Index lists/arrays defining segments (one per dipole).
    dipoles : ndarray, shape (Nseg, 3)
        Output array filled in place with segment dipole vectors.
    """
    n = segargs.shape[0]
    for i in prange(n):
        cargs = segargs[i]
        dipoles[i] = np.sum(pc[cargs]*coords[cargs],axis=0)
    return
@jit(nopython=True,fastmath=True,parallel=True)
def numba_isin(x1,x2,f):
    """Vectorised membership test ``x1[i] in x2`` written into mask ``f``.

    Parameters
    ----------
    x1 : ndarray
        Values to test.
    x2 : ndarray
        Reference set of values.
    f : ndarray of bool
        Output mask with ``f[i]`` set to True if ``x1[i]`` is found in
        ``x2``.
    """
    for i in prange(x1.shape[0]):
        for x in x2:
            if x1[i] == x:
                f[i] = True
    return
@jit(nopython=True,fastmath=True,parallel=True)
def numba_CM(coords,ids,mass,cm):
    """Compute centres-of-mass for a collection of index groups.

    Parameters
    ----------
    coords : ndarray, shape (Natoms, 3)
        Atomic coordinates.
    ids : ndarray of object or 2D int array
        Per-group atom indices, as used by :func:`CM`.
    mass : ndarray
        Atomic masses.
    cm : ndarray, shape (Ngroups, 3)
        Output array filled with centres-of-mass for each group.
    """
    for i in prange(ids.shape[0]):
        ji = ids[i]
        cm[i] = CM(coords[ji],mass[ji])
    return

@jit(nopython=True,fastmath=True,parallel=True)
def numba_elementwise_minimum(x1,x2):
    """Element-wise minimum of two arrays.

    Parameters
    ----------
    x1, x2 : ndarray
        Input arrays of the same shape.

    Returns
    -------
    ndarray
        Array ``xmin`` where ``xmin[i] = min(x1[i], x2[i])``.
    """
    xmin = np.empty_like(x1)
    for i in prange(x1.shape[0]):
        if x1[i]<x2[i]:
            xmin[i] = x1[i]
        else:
            xmin[i] = x2[i]
    return xmin
