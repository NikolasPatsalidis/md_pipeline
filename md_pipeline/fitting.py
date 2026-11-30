"""Relaxation-time distribution fitting (fitData) and fit functions, cost kernels.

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

@jit(nopython=True, fastmath=True)
def compute_residual(pars, A, y):
    """Compute RMS residual between linear model prediction and observed data.
    Parameters
    ----------
    pars : array-like, Model parameters (weights + bias)
    A : array-like, Input features (n_samples x n_features)
    y : array-like, Observed target values
    Returns
    -------
    float, RMS residual
    """
    w = pars[:-1]  # weights (all parameters except last entry)
    bias = pars[-1]  # scalar bias term
    r = np.dot(A, w) + bias - y  # residuals between model prediction and data
    return np.sqrt(np.sum(r*r) / y.size)  # root-mean-square residual


@jit(nopython=True, fastmath=True)
def dCRdw(pars, A, y):
    """Gradient of RMS residual w.r.t model parameters.
    Parameters
    ----------
    pars : array-like, Model parameters (weights + bias)
    A : array-like, Input features
    y : array-like, Observed target values
    Returns
    -------
    dw : array-like, Gradient of RMS residual
    """
    dw = np.zeros(pars.shape)  # gradient vector (same shape as parameters)
    n = y.size  # number of samples
    w = pars[:-1]  # weights
    bias = pars[-1]  # bias
    r = np.dot(A, w) + bias - y  # residual vector
    c = np.sqrt(np.sum(r*r) / n)  # current RMS residual (used for normalization)
    # compute gradient for weights
    for j in range(w.size):  # loop over weights
        for i in range(n):  # accumulate derivative over samples
            dw[j] += r[i] * A[i,j]
    # gradient for bias
    dw[-1] = np.sum(r)  # derivative w.r.t. bias is just sum of residuals
    dw *= 1.0 / n / c  # scale by number of samples and RMS residual
    return dw


@jit(nopython=True, fastmath=True)
def constraint(pars, A, y, residual):
    """Difference between target residual and current RMS residual.
    Parameters
    ----------
    pars : array-like, Model parameters (weights + bias)
    A : array-like, Input features
    y : array-like, Observed target values
    residual : float, Target RMS residual
    Returns
    -------
    float, Residual difference
    """
    return residual - compute_residual(pars, A, y)  # zero when constraint is satisfied


@jit(nopython=True, fastmath=True)
def dCdw(pars, A, y, residual):
    """Negative gradient of RMS residual w.r.t parameters.
    Parameters
    ----------
    pars : array-like, Model parameters (weights + bias)
    A : array-like, Input features
    y : array-like, Observed target values
    residual : float, Target RMS residual (not used)
    Returns
    -------
    dw : array-like, Negative gradient
    """
    return -dCRdw(pars, A, y)  # constraint gradient is negative residual gradient


@jit(nopython=True,fastmath=True)
def smoothness(pars,dlogtau):
    """Compute smoothness penalty (sum of squared second differences).
    Parameters
    ----------
    pars : array-like, Parameters including bias
    dlogtau : float, Scaling factor
    Returns
    -------
    float, Smoothness penalty
    """
    w = pars[:-1]  # exclude bias from smoothness penalty
    x = np.empty_like(w)  # second-difference vector
    n = w.size-1
    # interior points: discrete second derivative w[j+1] - 2*w[j] + w[j-1]
    for j in range(1,n):
        x[j] = w[j+1]-2*w[j]+w[j-1]
    # boundaries: one-sided approximations for the endpoints
    x[0] = w[2]-2*w[1]+w[0]
    x[n] = w[n]-2*w[n-1]+w[n-2]
    return np.sum(x*x)/dlogtau**3  # scale by dlogtau**3 for grid independence


@jit(nopython=True,fastmath=True)
def dSdw(pars,dlogtau):
    """Gradient of smoothness penalty.
    Parameters
    ----------
    pars : array-like, Parameters including bias
    dlogtau : float, Scaling factor
    Returns
    -------
    dw : array-like, Gradient array
    """
    w = pars[:-1]  # weights (excluding bias)
    dw = np.empty_like(pars)  # gradient including zero entry for bias
    # interior points: derivative of sum of squared second differences
    for j in range(2,w.size-2):
        dw[j] = 12*w[j]-8*(w[j+1]+w[j-1])+2*(w[j+2]+w[j-2])
    # boundary points: one-sided finite-difference derivatives
    dw[0] = 2*(w[2]-2*w[1]+w[0])
    dw[1] = 18*w[1]-12*w[2]-8*w[0]+2*w[3]
    n = w.size-1
    dw[n] = 2*(w[n-2]-2*w[n-1]+w[n])
    dw[n-1] = 18*w[n-1]-12*w[n-2]-8*w[n]+2*w[n-3]
    dw[:-1] /= dlogtau**3  # same scaling as in smoothness
    dw[-1] = 0  # bias gradient is zero by construction
    return dw


@jit(nopython=True,fastmath=True)
def Trelax(w,fi):
    """Sum of w*fi.
    Parameters
    ----------
    w : array-like, Weights
    fi : array-like, Relaxation factors
    Returns
    -------
    float
    """
    return np.sum(w*fi)


@jit(nopython=True,fastmath=True)
def Frelax(w,fi):
    """Sum of w/fi.
    Parameters
    ----------
    w : array-like, Weights
    fi : array-like, Relaxation factors
    Returns
    -------
    float
    """
    return np.sum(w/fi)


@jit(nopython=True,fastmath=True)
def FrelaxCost(w,fi):
    """Relaxation cost ignoring bias.
    Parameters
    ----------
    w : array-like, Weights including bias
    fi : array-like, Relaxation factors
    Returns
    -------
    float
    """
    return Frelax(w[:-1],fi)  # ignore last entry (bias) when evaluating cost


@jit(nopython=True,fastmath=True)
def dFdw(w,fi):
    """Gradient of FrelaxCost; zero for bias.
    Parameters
    ----------
    w : array-like, Weights including bias
    fi : array-like, Relaxation factors
    Returns
    -------
    dw : array-like
    """
    d = np.empty_like(w)  # gradient vector including bias slot
    d[:-1] = 1.0/fi  # derivative w.r.t. each weight (excluding bias)
    d[-1] = 0  # cost does not depend on bias explicitly
    return d


@jit(nopython=True,fastmath=True)
def FrelaxCon(w,fi,target):
    """Constraint: target minus sum(w/fi); bias ignored.
    Parameters
    ----------
    w : array-like, Weights including bias
    fi : array-like, Relaxation factors
    target : float
    Returns
    -------
    float
    """
    return target - np.sum(w[:-1]/fi)  # constraint is zero when sum(w/fi) == target


@jit(nopython=True,fastmath=True)
def dFCdw(w,fi,target):
    """Gradient of FrelaxCon; zero for bias.
    Parameters
    ----------
    w : array-like, Weights including bias
    fi : array-like, Relaxation factors
    target : float
    Returns
    -------
    dw : array-like
    """
    d = np.empty_like(w)  # gradient of constraint w.r.t. weights
    d[:-1] = -1.0/fi  # derivative of target - sum(w/fi)
    d[-1] = 0  # bias has no effect on the constraint
    return d


@jit(nopython=True,fastmath=True)
def L2(w):
    """Compute L2 norm squared: sum(w^2)/size.
    Parameters
    ----------
    w : array-like, Weights
    Returns
    -------
    float
    """
    return np.sum(w*w)/w.size  # mean-squared L2 norm


@jit(nopython=True,fastmath=True)
def dL2dw(w):
    """Gradient of L2 norm squared: 2*w/size.
    Parameters
    ----------
    w : array-like, Weights
    Returns
    -------
    dw : array-like
    """
    return 2*w/w.size  # derivative of mean-squared L2 norm


@jit(nopython=True,fastmath=True)
def FitCost(pars,dlogtau):
    """Compute smoothness-based fit cost.
    Parameters
    ----------
    pars : array-like, Parameters including bias
    dlogtau : float
    Returns
    -------
    float
    """
    return smoothness(pars,dlogtau)  # alias to keep optimizer API consistent


@jit(nopython=True,fastmath=True)
def dFitCostdw(pars,dlogtau):
    """Gradient of smoothness-based fit cost.
    Parameters
    ----------
    pars : array-like, Parameters including bias
    dlogtau : float
    Returns
    -------
    dw : array-like
    """
    return dSdw(pars,dlogtau)  # corresponding gradient wrapper

class fitLinear():
    '''
    Piecewise linear fitting class using pwlf (piecewise linear fit)
    '''
    def __init__(self, xdata, ydata, nlines=1):
        """
        Initialize fitLinear object.
        Parameters
        ----------
        xdata : np.ndarray, independent variable
        ydata : np.ndarray, dependent variable
        nlines : int, number of linear segments
        """
        self.xdata = np.array(xdata)
        self.ydata = np.array(ydata)
        self.nlines = nlines
        self.fitlines()

    @staticmethod
    def piecewise_linear(x, x0, y0, k1, k2):
        """
        Piecewise linear function with two segments.
        Parameters
        ----------
        x : np.ndarray, independent variable
        x0 : float, break point
        y0 : float, y value at break point
        k1 : float, slope before x0
        k2 : float, slope after x0
        Returns
        -------
        np.ndarray
        """
        return np.piecewise(x, [x < x0],
                            [lambda x:k1*x + y0-k1*x0, lambda x:k2*x + y0-k2*x0])

    @staticmethod
    def costF(p, x, y):
        """
        Cost function for fitting.
        Parameters
        ----------
        p : list/tuple, parameters for piecewise_linear
        x : np.ndarray, independent variable
        y : np.ndarray, dependent variable
        Returns
        -------
        float
        """
        yp = fitLinear.piecewise_linear(x, *p)
        return np.sum((y-yp)**2 / y**2)

    def find_slopes(self):
        """
        Calculate slopes and intersections of each linear segment.
        Updates self.slopes and self.intersections
        """
        slopes = []
        intersects = []
        xf = self.xyline[0]
        yf = self.xyline[1]
        a = xf.argsort()
        xf = xf[a]
        yf = yf[a]
        breaks = self.breaks[self.breaks.argsort()]
        for i, b in enumerate(breaks[1:]):
            bm = breaks[i]
            fb = np.logical_and(bm < xf, xf < b)
            x = xf[fb]
            y = yf[fb]
            slope = (y[-1]-y[0])/(x[-1]-x[0])
            ise = y[-1] - slope*x[-1]
            slopes.append(slope)
            intersects.append(ise)
        self.slopes = slopes
        self.intersections = intersects
        return

    def fitlines(self):
        """
        Fit piecewise linear function to data using pwlf.
        Updates self.breaks and self.xyline
        """
        import pwlf
        x = self.xdata
        y = self.ydata
        my_pwlf = pwlf.PiecewiseLinFit(x, y)
        breaks = my_pwlf.fit(self.nlines)
        self.breaks = breaks
        xd = np.arange(x.min(), x.max(), 0.01)
        self.xyline = (xd, my_pwlf.predict(xd))
        self.find_slopes()
        return


class xifit():
    '''
    Xi fitting class using a tanh function
    '''
    def __init__(self, tau, d, xirho=0.2):
        """
        Initialize xifit object.
        Parameters
        ----------
        tau : np.ndarray, relaxation times
        d : np.ndarray, distances
        xirho : float, reference distance
        """
        self.lntau = np.log(tau)
        self.tau = tau
        self.d = d
        self.xirho = xirho
        self.fit()

    @staticmethod
    def func(xi, c, lntau0, xirho, d):
        """
        Fit function: c * tanh((d-xirho)/xi) + lntau0
        Parameters
        ----------
        xi : float, width parameter
        c : float, amplitude
        lntau0 : float, base log(tau)
        xirho : float, reference distance
        d : np.ndarray, distance array
        Returns
        -------
        np.ndarray
        """
        return c*np.tanh((d-xirho)/xi) + lntau0

    @staticmethod
    def dfunc(xi, c, lntau0, xirho, d):
        """
        Derivative of func with respect to d
        """
        return c / np.cosh((d-xirho)/xi)**2 / xi

    @staticmethod
    def costf(pars, d, xirho, lntau):
        """
        Cost function for xi fit.
        Parameters
        ----------
        pars : list/tuple, fit parameters [xi, c, lntau0]
        d : np.ndarray, distance
        xirho : float, reference distance
        lntau : np.ndarray, log of tau
        Returns
        -------
        float
        """
        pred = xifit.func(*pars, xirho, d)
        r = ((lntau - pred)/lntau)**2
        return r.sum() / r.shape[0]

    def fit(self):
        """
        Fit xi function to data using differential evolution.
        Updates self.p, self.curve, self.dcurve
        """
        bounds = [(0, 3), (-5, 5), (-15, 15)]
        from scipy.optimize import differential_evolution
        opt_res = differential_evolution(self.costf, bounds,
                                        args=(self.d, self.xirho, self.lntau),
                                        maxiter=10000)
        self.opt_res = opt_res
        self.p = opt_res.x
        self.d = np.arange(self.d.min(), self.d.max()+0.01, 0.01)
        self.curve = np.exp(self.func(*self.p, self.xirho, self.d))
        self.dcurve = self.curve * self.dfunc(*self.p, self.xirho, self.d)
        return


class Arrheniusfit():
    '''
    Arrhenius fitting class
    '''
    def __init__(self, temp, tau):
        """
        Initialize Arrheniusfit object
        Parameters
        ----------
        temp : np.ndarray, temperature array
        tau : np.ndarray, relaxation times
        """
        self.tau = tau
        self.temp = temp
        self.fit()
        t = np.arange(temp.min(), temp.max()+0.01, 0.01)
        self.t = t
        self.curve = self.exp(t, *self.opt_res.x)
        return

    @staticmethod
    def exp(temp, A, Ea):
        """
        Arrhenius exponential function
        Parameters
        ----------
        temp : np.ndarray, temperature
        A : float, prefactor
        Ea : float, activation energy
        Returns
        -------
        np.ndarray
        """
        return A * np.exp(-Ea/temp)

    @staticmethod
    def costf(pars, temp, tau):
        """
        Cost function for Arrhenius fit
        """
        tau_pred = Arrheniusfit.exp(temp, *pars)
        return np.sum((np.log10(tau_pred)-np.log10(tau))**2)/tau.size

    def fit(self):
        """
        Fit Arrhenius function using differential evolution
        Updates self.p, self.curve
        """
        bounds = [(0, 1e4), (-1e5, 0)]
        from scipy.optimize import differential_evolution
        opt_res = differential_evolution(self.costf, bounds,
                                        args=(self.temp, self.tau),
                                        maxiter=1000)
        self.opt_res = opt_res
        self.p = opt_res.x
        self.t = np.arange(self.temp.min(), self.temp.max()+0.01, 0.01)
        self.curve = self.exp(self.t, *self.p)
        return


class VFTfit():
    '''
    Vogel-Fulcher-Tammann (VFT) fitting class
    '''
    def __init__(self, temp, tau, pars=[], pmin=None, pmax=None):
        """
        Initialize VFTfit object
        Parameters
        ----------
        temp : np.ndarray, temperature array
        tau : np.ndarray, relaxation times
        pars : list, optional pre-set parameters [A, D, t0]
        pmin : float, minimum temperature for curve
        pmax : float, maximum temperature for curve
        """
        self.tau = tau
        self.temp = temp
        if len(pars) == 0:
            self.fitVFT()
        elif len(pars) == 3:
            self.p = np.array(pars)
        if pmin is None:
            pmin = temp.min()
        if pmax is None:
            pmax = temp.max()
        t = np.arange(pmin, pmax+0.01, 0.01)
        self.t = t
        self.curve = self.vft(t, *self.p)
        return

    @staticmethod
    def vft(temp, A, D, t0):
        """
        VFT function
        Parameters
        ----------
        temp : np.ndarray
        A : float
        D : float
        t0 : float
        Returns
        -------
        np.ndarray
        """
        return A * np.exp(D / (temp - t0))

    @staticmethod
    def costf(pars, temp, tau):
        """
        Cost function for VFT fit
        """
        tau_pred = VFTfit.vft(temp, *pars)
        return np.sum((np.log10(tau_pred)/np.log10(tau) - 1)**2 / tau**0.5)/tau.size

    def fitVFT(self):
        """
        Fit VFT function using differential evolution
        Updates self.p
        """
        from scipy.optimize import differential_evolution
        bounds = [(0, 1e-3), (1e2, 1e4), (0, 180)]
        opt_res = differential_evolution(self.costf, bounds,
                                        args=(self.temp, self.tau),
                                        maxiter=10000)
        self.opt_res = opt_res
        self.p = opt_res.x
        return



class fitData():
    """
    FitData class: Computes the smoothest relaxation times distribution from
    autocorrelation or frequency-domain data using multi-objective optimization.
    It balances fitting accuracy vs smoothness of the relaxation time distribution.

    Attributes
    ----------
    xdata : np.ndarray
        Independent variable (time or frequency)
    ydata : np.ndarray
        Dependent variable (autocorrelation)
    func : str
        Name of the fitting function to use
    method : str
        Fitting method, e.g., 'distribution' for relaxation time distributions
    bounds : tuple
        Min and max bounds for relaxation times
    search_grid : tuple
        Grid dimensions for multi-objective optimization
    reg_bounds : tuple
        Bounds for regularization parameters
    keep_factor : float
        Factor for acceptable residual tolerance
    bias_factor : float
        Factor controlling bias in optimization
    nw : int
        Number of relaxation modes
    maxiter : int
        Maximum iterations for optimizers
    sigmF : list
        List of smoothness factors for optimization
    show_plots : bool
        Flag to show plots
    """
    from scipy.optimize import minimize

    def __init__(self, xdata, ydata, func, method='distribution', bounds=None,
                 search_grid=None, reg_bounds=None, keep_factor=2, bias_factor=1.0,
                 nw=50, bound_res=1e-9, maxiter=200, sigmF=[10,20,30,40,50,60],
                 show_plots=False, **options):
        """
        Initialize fitData object with data, fitting function, and optimization settings.

        Parameters
        ----------
        xdata : np.ndarray
            Independent variable array
        ydata : np.ndarray
            Dependent variable array
        func : str
            Name of fitting function (should exist in fitFuncs)
        method : str
            Fitting method ('distribution' or other)
        bounds : tuple
            Min and max bounds for relaxation times
        search_grid : tuple
            Grid size for multi-objective optimization
        reg_bounds : tuple
            Bounds for regularization
        keep_factor : float
            Multiplier for minimum residual to accept solutions
        bias_factor : float
            Bias factor in optimization
        nw : int
            Number of discrete relaxation modes
        bound_res : float
            Minimum resolution for bounds
        maxiter : int
            Maximum iterations for optimizer
        sigmF : list
            Smoothness factors to explore
        show_plots : bool
            Whether to show plots
        **options : dict
            Optional keyword arguments for weights, init_method, p0, opt_method, etc.
        """
        self.show_plots = show_plots
        self.method = method
        self.ydata = ydata
        self.xdata = xdata
        self.mode = func
        self.func = getattr(fitFuncs, func)

        if method == 'distribution':
            self.kernel = getattr(fitKernels, func)

        self.bounds = bounds if bounds is not None else (1e-7,1e7)
        self.search_grid = search_grid if search_grid is not None else (12,4,4)
        self.reg_bounds = reg_bounds if reg_bounds is not None else (1e-20,1e8)
        self.keep_factor = keep_factor
        self.bias_factor = bias_factor
        self.minimum_res = bound_res
        self.nw = nw
        self.maxiter = maxiter
        self.sigmF = sigmF
        self.sigma_factor = 30

        self.weights = options.get('weights', None)
        self.weighting_method = options.get('weighting_method', 'xy')
        self.is_distribution = options.get('is_distribution', True)
        self.zeroEdge_distribution = options.get('zeroEdge_distribution', True)
        self.show_report = options.get('show_report', True)
        self.init_method = options.get('init_method', 'normal')
        self.p0 = options.get('p0', None)
        self.opt_method = options.get('opt_method', 'SLSQP')
        return

    @property
    def keep_res(self):
        """
        Compute the maximum residual to accept in the Pareto optimization.
        Returns
        -------
        float
        """
        return self.keep_factor * self.minimum_res

    def clean_positive_derivative_data(self):
        """
        Remove data points where derivative of ydata with respect to xdata is positive.
        Ensures monotonic decreasing behavior.
        """
        der = np.empty_like(self.ydata)
        der[1:] = (self.ydata[1:] - self.ydata[:-1]) / (self.xdata[1:] - self.xdata[:-1])
        der[0] = der[1]
        f = der < 0
        self.xdata = self.xdata[f]
        self.ydata = self.ydata[f]
        return

    def clean_non_monotonic_data(self):
        """
        Remove non-monotonic data points to ensure strictly decreasing sequences.
        """
        x = self.xdata
        y = self.ydata
        f = np.ones(x.size, dtype=bool)
        for i in range(x.size):
            if (y[i] < y[i+1:]).any():
                f[i] = False
        self.xdata = self.xdata[f]
        self.ydata = self.ydata[f]
        return

    def clean_data(self):
        """
        Apply all data cleaning routines:
        - Remove positive derivative points
        - Remove non-monotonic points
        - Truncate at first zero point
        """
        self.clean_positive_derivative_data()
        self.clean_non_monotonic_data()
        izero = self.get_arg_t0()
        if izero != self.ydata.size:
            self.ydata = self.ydata[:izero]
            self.xdata = self.xdata[:izero]
        return

    def fitTheModel(self):
        """
        Perform the full multi-objective fit:
        - Clean data
        - Fit initial model
        - Estimate bounds and residuals
        - Perform Pareto optimization to select smoothest solution
        """
        self.clean_data()
        self.justFit()
        self.estimate_minimum_residual()
        self.taulow = self.estimate_taulow()
        self.tauhigh = self.estimate_tauhigh()
        self.refine_bounds(self.tauhigh)
        self.search_best()
        return

    def save_for_XPCS(self, fname):
        """
        Save processed data to file in format compatible with XPCS.
        Parameters
        ----------
        fname : str
            File path to save data
        """
        x = self.xdata
        y = self.ydata
        data = np.zeros((x.shape[0],3), dtype=float)
        data[:,0] = x
        data[:,1] = y + 1
        data[:,2] += np.random.uniform(0,1e-9,x.shape[0])
        np.savetxt(fname, data)
        return

    def estimate_tauhigh(self):
        """
        Estimate the upper bound of relaxation times based on smoother fit.
        Returns
        -------
        float
        """
        smfittau = self.smootherFit()
        tau = smfittau if self.get_arg_t0() == self.ydata.size else self.estimate_taudata()
        return 1e2 * tau

    def estimate_taulow(self):
        """
        Estimate lower bound of relaxation times based on small relaxation fit.
        Returns
        -------
        float
        """
        smalltau = self.smallerTauRelaxFit()
        taudata = self.estimate_taudata()
        tau = min(smalltau, taudata) if smalltau != 0 else taudata
        return 10**(-2*(1 - self.lasty)) * tau

    def estimate_taudata(self):
        """
        Estimate relaxation times from data integral.
        Returns
        -------
        float
        """
        x = self.xdata
        y = self.ydata
        izero = self.get_arg_t0()
        dt = x[1:izero] - x[:izero-1]
        yi = y[:izero-1]
        return np.sum(yi*dt)

    def estimate_minimum_residual(self):
        """
        Estimate minimum data residual for optimization.
        Updates self.minimum_res
        """
        mres = max(self.minimum_res, 1 * self.data_res)
        self.minimum_res = mres
        print('estimated data residual = {:.4e}'.format(mres))
        return

    def get_arg_t0(self):
        """
        Find index where ydata first reaches below threshold (1e-2)
        Returns
        -------
        int
        """
        smallys = np.where(self.ydata <= 1e-2)[0]
        return smallys[0] if len(smallys) > 0 else self.ydata.size


    def refine_bounds(self,th):
        """Refine bounds for tau based on mode and input threshold.
        Parameters
        ----------
        th: float threshold tau to define new bounds
        """
        if self.mode =='freq':
            bh = self.bounds[1]
            bl = 1/(th*1e5)  # lower bound in frequency mode
        else:
            bl = self.bounds[0]
            bh = th*1e5       # upper bound in tau mode
        self.bounds = (bl,bh)
        return


    def get_weights(self):
        """Return weighting vector based on weighting_method.
        Returns
        -------
        w: np.ndarray weights for each data point
        """
        if self.weighting_method == 'high-y':
            w = np.abs(self.ydata)+0.3  # high ydata gives higher weight
        elif self.weighting_method=='xy':
            w = 1  # simple weighting (placeholder for x^0.1 + y)
        else:
            w = np.ones(self.ydata.shape[0])  # uniform weights
        return w


    @property
    def bestreg(self):
        """Return the best regularization parameter based on criteria.
        Returns
        -------
        regbest: float best regularization value
        """
        a = self.bestcrit()  # index of best criterion
        regbest = self.regs[a]
        return regbest


    def search_best(self):
        """Search for best combination of tau and sigma_factor across search_grid.
        Notes
        -----
        - Updates storing_dict with results for each trial
        - Refines tau bounds iteratively
        """
        self.crit = []
        self.storing_list=  ['relaxation_modes','con_res','data_res',
                             'params','prob_distr','loss','smoothness','tau_relax',
                             'bias','sigma_factor']
        self.storing_dict = {k:[] for k in self.storing_list}

        for st in self.storing_list:
            setattr(self,'best_'+st,None)

        tl = self.taulow
        th = self.tauhigh
        print('trelax bounds: [{:.3e} , {:.3e}]'.format(tl,th))
        if tl > th:
            raise Exception('Minimizing the relaxation time gives higher tau than minimizing the smoothness')

        self.bestcr = float('inf')
        tau_bounds = (tl,th)

        for numreg in self.search_grid:
            dilog = (np.log10(tau_bounds[1])-np.log10(tau_bounds[0]))/numreg
            self.search_reg(numreg,tau_bounds)

            f = np.array(self.storing_dict['data_res']) < self.keep_res
            c = np.array(self.crit)[f]
            re = np.array(self.storing_dict['tau_relax'])[f]
            rem = re[c.argmin()]
            th = rem*10**dilog
            tl = rem*10**(-dilog)
            tau_bounds = (tl,th)

        for st in self.storing_list:
            setattr(self,st,getattr(self,'best_'+st))
        return


    def search_reg(self,numreg,taub):
        """Perform regularization search over target taus and sigma factors.
        Parameters
        ----------
        numreg: int number of tau points to evaluate
        taub: tuple (tau_min,tau_max) bounds for search
        Notes
        -----
        - Stores results in storing_dict
        - Updates crit array with combined criterion
        """
        for attr in ['crit','smv','drv','regs']:
            try:
                getattr(self,attr)
            except AttributeError:
                setattr(self,attr,[])  # initialize missing attributes

        target_taus = np.logspace(np.log10(taub[0]),np.log10(taub[1]),base=10,num=numreg)
        for tartau in target_taus:
            self.target_tau = tartau
            self.refine_bounds(tartau)
            for sigmF in self.sigmF:
                self.sigma_factor = sigmF
                self.exactFit(tartau)  # perform exact fit for this tau

                s = self.smoothness ; t = self.tau_relax ; d = self.data_res
                for k in self.storing_list:
                    self.storing_dict[k].append(getattr(self,k))  # store results

                crt = self.criterium(d,s,t)  # compute combined criterion
                self.crit.append(crt)
                self.nsearches = len(self.crit)

        self.refine_keep_res()  # adjust keep_res if needed
        self.select_best_solution()  # pick best solution
        return

    @property
    def lasty(self):
        """Return last value of ydata.
        Returns
        -------
        float last element of ydata
        """
        return self.ydata[-1]


    def criterium(self,d,s,t):
        """Compute combined optimization criterion.
        Parameters
        ----------
        d: float data residual
        s: float smoothness value
        t: float relaxation time
        Returns
        -------
        float combined criterion value
        Notes
        -----
        - Penalizes large residuals, large smoothness, and large/low t depending on lasty
        """
        return d**2*s*t**(1-self.lasty)


    def refine_keep_res(self):
        """Adaptively loosen keep_res until at least one solution satisfies threshold.
        Notes
        -----
        - Multiplies keep_factor iteratively by 1.1
        - Stops once any data_res < keep_res
        - Raises exception if keep_res grows too large
        """
        dres = np.array(self.storing_dict['data_res'])  # all stored residuals
        fd = dres < self.keep_res  # boolean mask of acceptable fits
        i=0
        factor = 1.1  # growth factor for keep_factor

        # iterate until at least one solution satisfies keep_res
        while fd.any() == False:
            self.keep_factor=self.keep_factor*factor  # increase factor
            i+=1
            fd = dres < self.keep_res
            if self.keep_res>0.1:  # safety guard
                raise Exception('Increased keep_res too much and still no solution satysfies it')
        return


    def select_best_solution(self):
        """Select best solution using minimum criterion among acceptable residuals.
        Notes
        -----
        - Filters solutions with data_res < keep_res
        - Picks the entry with minimal criterion
        - Stores all best_* attributes and best_sol dict
        """
        f = np.array(self.storing_dict['data_res']) < self.keep_res  # valid solutions mask
        a = np.array(self.crit)[f].argmin()  # index of best criterion among valid
        best = dict()

        for st in self.storing_list:
            attr = np.array(self.storing_dict[st])[f][a]  # extract best attribute
            if type(attr) is type(np.ones(3)):  # copy arrays to avoid referencing
                attr = attr.copy()
            best[st] = attr
            setattr(self,'best_'+st,attr)
        self.best_sol = best
        return


    @staticmethod
    def get_logtimes(a,b,n):
        """Generate logarithmically spaced tau values.
        Parameters
        ----------
        a: float lower bound
        b: float upper bound
        n: int number of samples
        Returns
        -------
        np.ndarray logarithmically spaced tau array
        """
        tau = np.logspace(np.log10(a),np.log10(b),base=10,num=n)
        return tau


    def initial_params(self):
        """Generate initial parameter guess depending on init_method.
        Returns
        -------
        np.ndarray initial parameter vector
        Notes
        -----
        - Methods: 'uniform','from_previous','ones','zeros','normal'
        - 'normal' uses Gaussian distribution centered at nw/2
        """
        if self.init_method =='uniform':
            pars = np.ones(self.nw)/self.nw  # uniform distribution
        elif self.init_method =='from_previous':
            try:
                pars = self.params  # reuse previous solution
            except:
                pars = np.ones(self.nw)/self.nw
        elif self.init_method =='ones':
            pars = np.ones(self.nw)  # unnormalized equal weights
        elif self.init_method=='zeros':
            pars = np.zeros(self.nw) + 1e-15  # tiny weights to avoid singularities
        elif self.init_method=='normal':
            x = np.arange(0,self.nw,1)
            mu = self.nw/2  # center of Gaussian
            sigma = mu/self.sigma_factor  # width depends on sigma_factor
            pars = np.exp(-(x-mu)**2/(sigma)**2)  # Gaussian distribution
            pars /= pars.sum()  # normalize to 1
        return pars


    def distribution_constraints(self):
        """Build distribution-related optimization constraints.
        Returns
        -------
        list list of constraint dictionaries
        Notes
        -----
        - Adds normalization constraint when is_distribution=True
        - Adds zero-edge constraints when zeroEdge_distribution=True
        """
        constraints = []

        if self.is_distribution:
            # Constraint: sum(w[:-1]) must equal 1
            cdistr = lambda w: 1 - np.sum(w[:-1])

            def dcddw(w):
                # Jacobian: derivative of cdistr wrt weights
                dw = np.zeros(w.shape)
                dw[:-1] = -1.0
                return dw

            constraints.append({'type':'eq','fun':cdistr,'jac': dcddw})

        if self.zeroEdge_distribution:
            # First and last weights must be zero
            w0 = lambda w:  -w[0]
            wn = lambda w:  -w[-2]

            def dw0dw(w):
                # Jacobian for w0 constraint
                x = np.zeros(w.shape)
                x[0] = -1
                return x

            def dwndw(w):
                # Jacobian for wn constraint
                x = np.zeros(w.shape)
                x[-2] = -1
                return x

            constraints.append({'type':'eq','fun':w0,'jac':dw0dw})
            constraints.append({'type':'eq','fun':wn,'jac':dwndw})

        return constraints


    def get_them(self):
        """Assemble data and kernel matrices for inversion.
        Returns
        -------
        int number of weights
        np.ndarray tau values
        float log10 spacing of tau
        np.ndarray weighted y-data
        np.ndarray kernel matrix with weights applied
        Notes
        -----
        - Uses log-spaced tau range from bounds
        - Applies weights to each kernel column
        """
        n = self.nw  # number of weights
        tau = fitData.get_logtimes(self.bounds[0],self.bounds[1],n)  # log-spaced tau
        dlogtau = np.log10(tau[1]/tau[0])  # spacing in log10
        x = self.xdata.copy()  # input x-values
        y = self.ydata.copy()  # measured data
        A = self.kernel(x,tau)  # kernel matrix
        whs = self.get_weights()  # weighting function

        # Apply weights to each column of kernel
        for i in range(A.shape[1]):
            A[:,i] = A[:,i]*whs

        return n,tau,dlogtau,whs*y,A

    def get_params(self):
        """Build initial parameter vector and bounds for optimizer.
        Returns
        -------
        np.ndarray initial parameter guess
        list bounds for each parameter
        Notes
        -----
        - First nw parameters are distribution weights in [0,1]
        - Last parameter is bias term with symmetric bounds
        """
        p0 = self.initial_params()  # generate initial weights
        bounds = [(0,1) for i in range(self.nw)]  # bounds for weights

        p0 = np.concatenate((p0,[0.0]))  # append bias parameter
        ms = self.minimum_res  # minimum residual scale

        # Add bounds for bias parameter
        bounds.append((-1*ms*self.bias_factor,1*ms*self.bias_factor))

        return p0,bounds

    def evaluateNstore(self,opt_res):
        """Store optimization results after fitting.
        Parameters
        ----------
        opt_res : OptimizeResult, result returned from scipy.optimize.minimize
        """
        n, tau, dlogtau, y, A = self.get_them()  # retrieve assembled matrices

        w = opt_res.x[:-1]  # distribution weights
        self.bias = opt_res.x[-1]  # bias parameter

        # Distribution summary information
        isd = 1-w.sum()  # deviation from sum=1
        bl = w[0]        # lower edge weight
        bu = w[-1]       # upper edge weight
        self.prob_distr = {'isd':isd,'blow':bl,'bup':bu}

        # Compute residual and store values
        self.con_res = compute_residual(opt_res.x,A,y)
        self.data_res = self.con_res

        # Save parameters and metadata
        self.params = w
        self.opt_res = opt_res
        self.relaxation_modes = tau
        self.smoothness = smoothness(opt_res.x,dlogtau)
        self.loss = opt_res.fun
        self.tau_relax = self.trelax

        # Optional plotting
        if self.show_plots:
            self.show_relaxation_modes(prefix='')
            self.show_relaxation_modes(prefix='',show_contributions=True,yscale='log')
            self.show_fit()

        # Optional textual report
        if self.show_report:
            self.report()
        return


    def justFit(self):
        """Perform unconstrained fit with distribution constraints only.
        Returns
        -------
        OptimizeResult result of optimization
        Notes
        -----
        - Uses residual-only objective
        - Applies distribution constraints if enabled
        """
        n, tau, dlogtau, y, A = self.get_them()  # build kernel system

        constraints = self.distribution_constraints()  # normalization/edge constraints

        p0,bounds = self.get_params()  # initial parameters and bounds

        costf = compute_residual  # objective function

        # Main optimization
        opt_res = minimize(costf,p0,
                           args=(A,y),
                           method=self.opt_method,
                           constraints=constraints,
                           bounds=bounds,
                           jac=dCRdw,
                           options={'maxiter':int(self.maxiter/2),'disp':self.show_report},
                           tol=1e-16)

        self.evaluateNstore(opt_res)  # store results
        return opt_res


    def smallerTauRelaxFit(self):
        """Fit enforcing a smaller relaxation time via inequality constraint.
        Returns
        -------
        float relaxation time achieving minimum value
        Notes
        -----
        - Adds inequality constraint that enforces low τ_relax
        - Also applies distribution constraints
        """
        n, tau, dlogtau, y, A = self.get_them()  # prepare system

        # Inequality constraint for minimizing relaxation time
        constraints = [{'type':'ineq',
                        'fun':constraint,
                        'jac':dCdw,
                        'args':(A,y,self.minimum_res)}]

        constraints.extend(self.distribution_constraints())  # add distribution rules

        p0,bounds = self.get_params()  # initial guess and bounds

        costf = FrelaxCost  # relaxation-based objective

        # Optimization
        opt_res = minimize(costf,p0,
                           args=(tau,),
                           method=self.opt_method,
                           constraints=constraints,
                           bounds=bounds,
                           #jac=dFdw,
                           options={'maxiter':self.maxiter,'disp':self.show_report},
                           tol=1e-6)

        self.evaluateNstore(opt_res)  # store fit results
        return self.trelax

    def smootherFit(self):
        """Fit by minimizing the smoothness functional.
        Parameters
        ----------
        None
        Returns
        -------
        float, relaxation time after smoothing-based optimization
        Notes
        -----
        - Minimizes smoothness while enforcing feasibility and distribution constraints
        """
        n, tau, dlogtau, y, A = self.get_them()  # compute kernel/system

        # Inequality constraint ensuring minimal residual
        constraints = [{'type':'ineq',
                        'fun':constraint,
                        'jac':dCdw,
                        'args':(A,y,self.minimum_res)}]

        constraints.extend(self.distribution_constraints())  # add distribution constraints

        p0,bounds = self.get_params()  # initial parameters and bounds

        costf = smoothness  # objective: minimize smoothness

        # Optimization step
        opt_res = minimize(costf,p0,
                           args=(dlogtau,),
                           method=self.opt_method,
                           constraints=constraints,
                           bounds=bounds,
                           jac=dSdw,
                           options={'maxiter':self.maxiter,'disp':self.show_report},
                           tol=1e-6)

        self.evaluateNstore(opt_res)  # store results
        return self.trelax


    def exactFit(self,target_tau):
        """Fit enforcing an exact target relaxation time.
        Parameters
        ----------
        target_tau : float, relaxation time to be exactly enforced
        Returns
        -------
        OptimizeResult, result returned by minimizer
        Notes
        -----
        - Adds equality constraint to force tau_relax = target_tau
        - Includes feasibility, distribution, and contribution constraints
        """
        n, tau, dlogtau, y, A = self.get_them()  # kernel system

        # Primary inequality + relaxation equality constraint
        constraints = [{'type':'ineq',
                        'fun':constraint,
                        'jac':dCdw,
                        'args':(A,y,self.minimum_res)},
                       {'type':'eq',
                        'fun':FrelaxCon,
                        'jac':dFCdw,
                        'args':(tau,target_tau)}]

        constraints.extend(self.distribution_constraints())  # normalization/edges
        constraints.extend(self.contribution_constraints(target_tau,tau))  # custom contrib constraints

        p0,bounds = self.get_params()  # initial values and bounds

        costf = FitCost  # global fit objective

        # Main optimization
        opt_res = minimize(costf,p0,
                           args=(dlogtau,),
                           method=self.opt_method,
                           constraints=constraints,
                           bounds=bounds,
                           jac=dFitCostdw,
                           options={'maxiter':self.maxiter,'disp':self.show_report},
                           tol=1e-6)

        self.evaluateNstore(opt_res)  # store all results
        return opt_res


    def contribution_constraints(self,target_tau,tau):
        """Return additional contribution constraints.
        Parameters
        ----------
        target_tau : float, target relaxation time
        tau : array, relaxation modes used for contributions
        Returns
        -------
        list, constraint dictionaries (currently empty)
        Notes
        -----
        - Placeholder for future contribution-based constraints
        """
        constraints = []  # currently no additional rules
        return constraints

    def show_residual_distribution(self,fname=None,size=3.5,title=None):
        """Show histogram of residual values collected during the search.
        Parameters
        ----------
        fname : str or None, output file name (unused)
        size : float, figure size in inches
        title : str or None, optional title for the plot
        Returns
        -------
        None
        Notes
        -----
        - Displays a log-scale histogram of all stored data residuals
        """
        figsize = (size,size)
        dpi = 300
        fig,ax = plt.subplots(figsize=figsize,dpi=dpi)
        plt.xscale('log')
        if title is not None:
            plt.title(title)
        plt.ylabel(r'number of occurances')
        plt.xlabel(r"$residual$")
        plt.minorticks_on()
        # tick lengths proportional to figure size
        plt.tick_params(direction='in',which='minor',length=size*1.5)
        plt.tick_params(direction='in',which='major',length=size*3)
        plt.hist(self.storing_dict['data_res'],bins=100,color='k')  # residual histogram
        plt.show()
        return


    def show_tstar(self,tmax,n=1000,size=3.5,title=None):
        """Plot t* vs t*_relax over a chosen range.
        Parameters
        ----------
        tmax : float, maximum time to compute t*
        n : int, number of sampling points
        size : float, figure size in inches
        title : str or None, optional plot title
        Returns
        -------
        None
        Notes
        -----
        - Computes t* and corresponding relaxation t* values
        """
        figsize = (size,size)
        dpi = 300
        fig,ax = plt.subplots(figsize=figsize,dpi=dpi)

        dt = tmax/n
        t = np.arange(0,tmax,dt)  # time grid
        tstar = [self.tstar(ts) for ts in t]  # compute t* relaxation

        plt.yscale('log')
        plt.xscale('log')
        if title is not None:
            plt.title(title)
        plt.xlabel(r'$t^*$')
        plt.ylabel(r"$t^{*}_{relax}$")
        plt.minorticks_on()
        plt.tick_params(direction='in',which='minor',length=size*1.5)
        plt.tick_params(direction='in',which='major',length=size*3)
        plt.plot(t,tstar,color='k',marker='.')
        plt.show()
        return


    def get_wrm(self):
        """Return current distribution weights and relaxation modes.
        Parameters
        ----------
        None
        Returns
        -------
        tuple, (weights, relaxation_modes)
        Notes
        -----
        - Raises if parameters or modes are unavailable
        """
        try:
            w = self.params  # weights
        except AttributeError as err:
            raise err
        try:
            rm = self.relaxation_modes  # relaxation times
        except AttributeError as err:
            raise err
        return w,rm


    def phit(self,ts):
        """Return φ(t) or φ*(t) depending on mode.
        Parameters
        ----------
        ts : float, time value
        Returns
        -------
        float, computed φ or φ* value
        Notes
        -----
        - Uses exp(-ts*rm) or exp(-ts/rm) depending on freq/time mode
        """
        w, rm = self.get_wrm()
        f = lambda w,rm: np.sum(w*np.exp(-ts*rm))
        t = lambda w,rm: np.sum(w*np.exp(-ts/rm))
        p = f(w,rm) if self.mode == 'freq' else t(w,rm)
        return p


    def dertstar(self,ts):
        """Derivative of t* with respect to t.
        Parameters
        ----------
        ts : float, time value
        Returns
        -------
        float, derivative dt*/dt
        Notes
        -----
        - Formula: 1 - φ(t)
        """
        dts = 1 - self.phit(ts)
        return dts


    def dtstar(self,ts):
        """Return t*(t) without mode-dependent scaling factors.
        Parameters
        ----------
        ts : float, time value
        Returns
        -------
        float, t* value
        Notes
        -----
        - Computes ∑ w(1 − e^{-ts*rm}) or ∑ w(1 − e^{-ts/rm})
        """
        w, rm = self.get_wrm()
        f = lambda w,rm: np.sum((1.0-np.exp(-ts*rm))*w)
        t = lambda w,rm: np.sum(w*(1.0-np.exp(-ts/rm)))
        tr = f(w,rm) if self.mode == 'freq' else t(w,rm)
        return tr


    def tstar(self,ts):
        """Return relaxation-weighted t* value.
        Parameters
        ----------
        ts : float, time value
        Returns
        -------
        float, weighted t*
        Notes
        -----
        - Computes ∑ w(1 − e^{-ts*rm})/rm or ∑ rm w(1 − e^{-ts/rm})
        """
        w, rm = self.get_wrm()
        f = lambda w,rm: np.sum((1.0-np.exp(-ts*rm))*w/rm)
        t = lambda w,rm: np.sum(rm*w*(1.0-np.exp(-ts/rm)))
        tr = f(w,rm) if self.mode == 'freq' else t(w,rm)
        return tr


    @property
    def tmax(self):
        '''
        Returns the characteristic maximum relaxation time tmax.
        In frequency mode this is 1/rm[argmax(w)], otherwise rm[argmax(w)].
        Returns: float, computed tmax value
        '''
        w, rm = self.get_wrm()  # get weights and relaxation modes
        a = w.argmax()  # index of dominant weight
        tr = 1/rm[a]  if self.mode =='freq' else rm[a]  # compute tmax depending on mode
        return tr

    @property
    def trelax(self):
        '''
        Computes the global relaxation time trelax via Frelax or Trelax depending on mode.
        Returns: float, relaxation time
        '''
        w, rm = self.get_wrm()  # load weights and modes
        tr = Frelax(w,rm) if self.mode =='freq' else Trelax(w,rm)  # call correct relaxation function
        return tr

    @property
    def print_trelax(self):
        '''
        Prints a formatted string showing the current relaxation time trelax and bounds.
        Returns: None, prints output to console
        '''
        print('For bounds {}: --> trelax = {:.4e} ns'.format(self.bounds,self.trelax))  # formatted print

    def report(self):
        '''
        Prints a summary report of key results stored in the object.
        Returns: None, prints available attributes defined in report list
        '''
        for k in ['prob_distr','con_res','data_res',
                  'smoothness','loss','trelax',
                  'target_tau','nsearches','bias']:
            try:
                a = getattr(self,k)  # attempt to load attribute
            except:
                pass  # silently skip missing attributes
            else:
                print('{:s} = {}'.format(k,a))  # print attribute value
        return

    def print_reg(self):
        '''
        Prints the best regularization parameter.
        Returns: None, prints bestreg to console
        '''
        print('best reg = {:.6e}'.format(self.bestreg))  # formatted output of best regularization value
        return

    def show_Pareto_front(self,size=3.5,
                              title=None,color='magenta',fname=None):
        '''Plots the Pareto front of smoothness vs relaxation time.
        size: float, base figure size
        title: str or None, optional plot title
        color: str, default plot color for main curve
        fname: str or None, if provided saves figure to file
        Returns: None, displays Pareto front plot
        '''
        figsize = (size,size)
        dpi = 300
        fig,ax=plt.subplots(figsize=figsize,dpi=dpi)  # create figure
        plt.minorticks_on()
        plt.tick_params(direction='in', which='minor',length=size*1.5)
        plt.tick_params(direction='in', which='major',length=size*3)
        d = np.array(self.storing_dict['data_res'])  # data residuals
        si = np.array(self.storing_dict['smoothness'])  # smoothness values
        ti = np.array(self.storing_dict['tau_relax'])  # relaxation times

        filt = d <= self.keep_res  # accepted points mask
        s = si[filt]
        t = ti[filt]

        nf = np.logical_not(filt)  # rejected mask
        ns = si[nf]
        ts = ti[nf]

        plt.xscale('log')
        plt.yscale('log')
        plt.yticks(fontsize=2.5*size)
        plt.xlabel(r'smoothness',fontsize=3*size)
        plt.ylabel(r'$\tau_{relax}$',fontsize=3*size)
        if title is None:
            plt.title('Pareto Front')
        else:
            plt.title(title)

        plt.plot(s,t,label='accepted',
                 ls='none',marker='o',color='green',markersize=1.7*size,fillstyle='none')

        pareto = []  # collect Pareto optimal indices
        for i,(si,ti) in enumerate(zip(s,t)):
            fs = si > s
            ft = ti > t
            f = np.logical_and(fs,ft)
            if f.any(): continue  # skip if dominated
            pareto.append(i)

        p = np.array(pareto,dtype=int)
        sp = s[p] ; tp = t[p]
        ser = sp.argsort()  # order by smoothness
        sp = sp[ser] ; tp = tp[ser]

        plt.plot(ns,ts,color='red',label='rejected',ls='none',
                 marker='o',fillstyle='none',markersize=1.7*size)
        plt.plot(sp,tp,ls='--',color='blue',lw=size/5,label='Opt. front')

        plt.plot([self.best_smoothness],[self.best_tau_relax],marker='o',
                 color='blue',markersize=1.7*size,label='selected')

        plt.xticks(fontsize=2.5*size)
        plt.legend(frameon=False,fontsize=1.5*size)
        if fname is not None:
            plt.savefig(fname,bbox_inches='tight')  # save if requested
        plt.show()
        return

    def eps_omega(self,omega=[]):
        '''Computes dielectric loss spectrum e'(ω) and e''(ω).
        omega: array-like, angular frequencies
        Returns: tuple of arrays (eps_real, eps_imag)
        '''
        n = len(omega)
        eps_real = np.empty(len(omega),dtype=float)
        eps_imag = np.empty(len(omega),dtype=float)
        w,f = self.get_wrm()  # weights and modes
        if self.mode != 'freq':
            f = 1/f  # convert if needed
        for i in range(n):
            eps_real[i] = np.sum(w*f/(omega[i]**2+f**2))
            eps_imag[i] = -np.sum(-w*omega[i]/(omega[i]**2+f**2))
        tr = self.trelax  # normalization by relaxation time
        eps_real /= tr
        eps_imag /= tr
        self.omega = omega
        self.eps_real = eps_real
        self.eps_imag = eps_imag
        return eps_real,eps_imag

    def omega_peak(self,omega):
        '''Finds peak frequency (or relaxation time) where derivative of e'' crosses zero.
        omega: array-like, angular frequencies
        Returns: float, peak location (omega or tau)
        '''
        eps_real, eps_imag = self.eps_omega(omega)  # compute dielectric spectrum
        der = np.empty_like(eps_imag)
        der[0] = eps_imag[1]-eps_imag[0]
        der[-1] = eps_imag[-2] - eps_imag[-1]
        der[1:] = eps_imag[1:]-eps_imag[:-1]

        sign_change = []  # detect derivative zero-crossings
        for i in range(1,der.size):
            if der[i-1]*der[i] < 0:
                sign_change.append(i)

        if self.mode =='freq': arg = 0
        else: arg = -1

        if len(sign_change)==0:
            return omega[0]  # fallback

        return 1/omega[sign_change[arg]]

    def show_eps_omega(self,omega,e='imag',size=3.5,units='ns',yscale=None,
                              title=None,color='red',fname=None,
                              prefix='best_'):
        '''Plots dielectric spectrum e'(ω) or e''(ω).
        omega: array-like, angular frequencies
        e: str, 'imag' or 'real' component to plot
        size: float, figure size
        units: str, displayed x-axis units
        yscale: str or None, linear or log scale
        title: str or None, optional title
        color: str, plot color
        fname: str or None, save figure filename
        prefix: str, parameter prefix
        Returns: None, displays plot
        '''
        eps_real,eps_imag = self.eps_omega(omega)
        if e=='imag':
            eps = eps_imag
        elif e=='real':
            eps = eps_real
            yscale=None
        else:
            raise ValueError('option e = "{:s}" not known'.format(e))

        figsize = (size,size)
        dpi = 300
        fig,ax=plt.subplots(figsize=figsize,dpi=dpi)
        plt.minorticks_on()
        plt.tick_params(direction='in', which='minor',length=size*1.5)
        plt.tick_params(direction='in', which='major',length=size*3)
        plt.xscale('log')
        if yscale is not None:
            plt.yscale(yscale)
        if yscale =='log':
            y0 = -5
            ym = int(np.log10(max(eps))+1)
            plt.yticks([10**y for y in range(y0,ym )])
            plt.ylim(10**y0,10**ym)
        plt.yticks(fontsize=2.5*size)

        locmin = matplotlib.ticker.LogLocator(base=10.0,subs=np.arange(0.1,1,0.1),numticks=12)
        ax.xaxis.set_minor_locator(locmin)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

        if e=='imag':
            ylabel=r'$e^{\prime\prime}(\omega)$'
        elif e =='real':
            ylabel = r"$e^{\prime}(\omega)$"
        plt.ylabel(ylabel,fontsize=3*size)

        if self.mode=='freq':
            units = r'${:s}^{:s}$'.format(units,'{-1}')
            lab = r'$f$ / {:s}'.format(units)
        elif self.mode =='tau':
            lab = r'$\tau$ / {:s}'.format(units)
        plt.xlabel(lab,fontsize=3*size)

        if title is not None:
            plt.title(title)

        plt.plot(omega,eps,
                 ls='-',marker='o',color=color,markersize=1.3*size,lw=0.2*size,fillstyle='none')

        xticks = [10**x for x in range(-10,20) if omega[0]<=10**x<=omega[-1] ]
        plt.xticks(xticks,fontsize=min(2.5*size,2.5*size*8/len(xticks)))

        if fname is not None:
            plt.savefig(fname,bbox_inches='tight')
        plt.show()
        return

    def show_fit(self,size=3.5,units='ns',yscale=None,
                              title=None,color='red',fname=None,
                              prefix='best_'):
        '''Plots fitted decay curve P1(t) against data.
        size: float, figure size
        units: str, time axis units
        yscale: str or None, scaling of y-axis
        title: str or None, optional title
        color: str, curve color
        fname: str or None, save filename
        prefix: str, parameter prefix
        Returns: None, shows plot
        '''
        xlim = 10
        xf = np.logspace(-4,xlim,base=10,num=10000)  # high-resolution x-grid
        yee = self.fitted_curve(xf)  # model curve

        figsize = (size,size)
        dpi = 300
        fig,ax=plt.subplots(figsize=figsize,dpi=dpi)
        plt.minorticks_on()
        plt.tick_params(direction='in', which='minor',length=size*1.5)
        plt.tick_params(direction='in', which='major',length=size*3)
        plt.xscale('log')

        xticks = [10**x for x in range(-4,xlim+1)]
        plt.xticks(xticks,fontsize=2.5*size)
        plt.yticks(fontsize=2.5*size)
        plt.xlabel(r'$t (ns)$',fontsize=3*size)
        plt.ylabel(r'$P_1(t)$',fontsize=3*size)

        locmin = matplotlib.ticker.LogLocator(base=10.0,subs=np.arange(0.1,1,0.1),numticks=12)
        ax.xaxis.set_minor_locator(locmin)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

        plt.plot(xf,yee,ls='-.',color=color,label='fit')
        plt.ylim((-0.05,1))

        plt.plot(self.xdata,self.ydata,ls='none',marker='o',
            markersize=size*0.8,fillstyle='none',color=color,label='data')

        plt.legend(frameon=False,bbox_to_anchor=(1,1),fontsize=2.3*size)

        if fname is not None:
            plt.savefig(fname,bbox_inches='tight')
        plt.show()
        return

    def show_relaxation_modes(self,size=3.5,units='ns',yscale=None,
                              title=None,color='red',fname=None,
                              show_contributions=False,prefix='best_'):
        '''Plots relaxation modes in either freq or tau representation.
        size: float, figure size
        units: str, x-axis unit string
        yscale: str or None, y-axis scaling
        title: str or None, optional title
        color: str, plot color
        fname: str or None, save filename
        show_contributions: bool, whether to plot weighted contributions
        prefix: str, parameter prefix
        Returns: None, displays relaxation mode distribution
        '''
        rm = getattr(self,prefix+'relaxation_modes')  # relaxation modes
        pars = getattr(self,prefix+'params')  # weights

        figsize = (size,size)
        dpi = 300
        fig,ax=plt.subplots(figsize=figsize,dpi=dpi)
        plt.minorticks_on()
        plt.tick_params(direction='in', which='minor',length=size*1.5)
        plt.tick_params(direction='in', which='major',length=size*3)
        plt.xscale('log')

        if yscale is not None:
            plt.yscale(yscale)

        if yscale =='log':
            y0 = -5
            if show_contributions:
                contr = pars/rm if self.mode=='freq' else pars*rm
                ym = int(np.log10(max(contr))+1)
            plt.yticks([10**y for y in range(y0,ym)])
            plt.ylim(10**y0,10**ym)

        plt.yticks(fontsize=2.5*size)

        locmin = matplotlib.ticker.LogLocator(base=10.0,subs=np.arange(0.1,1,0.1),numticks=12)
        ax.xaxis.set_minor_locator(locmin)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

        plt.ylabel('w',fontsize=3*size)

        if self.mode=='freq':
            units = r'${:s}^{:s}$'.format(units,'{-1}')
            lab = r'$f$ / {:s}'.format(units)
        elif self.mode =='tau':
            lab = r'$\tau$ / {:s}'.format(units)
        plt.xlabel(lab,fontsize=3*size)

        if title is None:
            plt.title('Relaxation times distribution')
        else:
            plt.title(title)

        plt.plot(rm,pars,
                 ls='-',marker='o',color=color,markersize=1.3*size,lw=0.2*size,fillstyle='none')

        if show_contributions:
            contr = pars/rm if self.mode == 'freq' else pars*rm
            plt.plot(rm,contr,label='contribution',color='k',
                     ls='-',lw=0.1*size,marker='.',fillstyle='none',markersize=1.5*size,
                     markeredgewidth=size*0.5)

        xticks = [10**x for x in range(-10,20) if self.bounds[0]<=10**x<=self.bounds[1]]
        plt.xticks(xticks,fontsize=min(2.5*size,2.5*size*8/len(xticks)))

        if fname is not None:
            plt.savefig(fname,bbox_inches='tight')
        plt.show()
        return

    def fitted_data(self):
        '''Returns fitted decay values at xdata positions.
        Returns: array-like, fitted P1(t) values
        '''
        return self.fitted_curve(self.xdata)

    def fitted_curve(self,x):
        '''Evaluates model curve at given x positions.
        x: array-like, evaluation points
        Returns: array-like, model values
        '''
        if self.method =='distribution':
            return self.func(x,self.bounds[0],self.bounds[1],self.params) + self.bias
        else:
            return self.func(x,*self.params)



class fitKernels():
	@staticmethod
	def freq(t,f):
		'''Compute frequency-domain exponential kernel
		Parameters
		t : array-like, time values
		f : array-like, frequency values
		Returns
		array-like, exp(-t ⊗ f) kernel'''
		return np.exp(-np.outer(t,f))   # outer product → kernel matrix

	@staticmethod
	def tau(t,tau):
		'''Compute relaxation-time kernel
		Parameters
		t : array-like, time values
		tau : array-like, relaxation times
		Returns
		array-like, exp(-t ⊗ 1/tau) kernel'''
		return np.exp(-np.outer(t,(1/tau)))   # convert τ to rate = 1/τ


class fitFuncs():
	@staticmethod
	def gauss(t,a,b,w):
		'''Compute Gaussian-distributed relaxation function
		Parameters
		t : array-like, time values
		a : float, lower log-bound for frequencies
		b : float, upper log-bound for frequencies
		w : array-like, weights for each mode
		Returns
		array-like, relaxation curve'''
		frqs = fitData.get_logtimes(a,b,len(w))   # log-spaced frequencies
		s=0
		for i,fr in enumerate(frqs):
			s+= w[i]*np.exp(-t*t*fr)   # Gaussian-type dependence
		return s

	@staticmethod
	def freq(t,a,b,w):
		'''Compute sum of exponentials in frequency domain
		Parameters
		t : array-like, time values
		a : float, lower log-bound for frequencies
		b : float, upper log-bound for frequencies
		w : array-like, weights for each mode
		Returns
		array-like, relaxation curve'''
		frqs = fitData.get_logtimes(a,b,len(w))
		s=0
		for i,fr in enumerate(frqs):
			s+= w[i]*np.exp(-t*fr)   # exp(-t f)
		return s

	@staticmethod
	def tau(t,a,b,w):
		'''Compute sum of exponentials in τ-domain
		Parameters
		t : array-like, time values
		a : float, lower log-bound for τ
		b : float, upper log-bound for τ
		w : array-like, weights for each mode
		Returns
		array-like, relaxation curve'''
		taus = fitData.get_logtimes(a,b,len(w))
		s=0
		for i,ta in enumerate(taus):
			s+= w[i]*np.exp(-t*ta)   # exp(-t / τ_effective)
		return s

	@staticmethod
	def KWW(t,tww,beta,A=1):
		'''Compute stretched-exponential (KWW) function
		Parameters
		t : array-like, time values
		tww : float, characteristic relaxation time
		beta : float, stretching exponent
		A : float, prefactor
		Returns
		array-like, KWW relaxation curve'''
		# beta controls curve shape; beta→1 is exponential; beta<1 stretches
		phi = A*np.exp( -(t/tww)**beta )
		return phi

	@staticmethod
	def KWW2(t,tw1,tw2,b1,b2,A1=1,A2=1):
		'''Compute two-component KWW relaxation function
		Parameters
		t : array-like, time values
		tw1 : float, first relaxation time
		tw2 : float, second relaxation time
		b1 : float, first stretching exponent
		b2 : float, second stretching exponent
		A1 : float, amplitude of first component
		A2 : float, amplitude of second component
		Returns
		array-like, sum of two KWW curves'''
		phi1 = fitFuncs.KWW(t,tw1,b1,A1)
		phi2 = fitFuncs.KWW(t,tw2,b2,A2)
		return phi1 + phi2   # superposition

	@staticmethod
	def exp(t,t0,A=1):
		'''Compute single exponential relaxation
		Parameters
		t : array-like, time values
		t0 : float, decay time constant
		A : float, amplitude
		Returns
		array-like, exponential decay'''
		# A shifts starting amplitude
		phi = A*np.exp(-t/t0)
		return phi


class Analytical_Expressions():

	@staticmethod
	def expDecay_sum(t,t0v):
		'''Compute average of multiple simple exponential decays
		Parameters
		t : array-like, time values
		t0v : array-like, decay constants
		Returns
		array-like, mean of exponentials'''
		s = np.zeros(t.shape[0])
		t0v = np.array(t0v)
		for i,t0 in enumerate(t0v):
			s+=Analytical_Expressions.expDecay_simple(t,t0)   # sum each decay
		return s/t0v.shape[0]   # average

	@staticmethod
	def expDecay_simple(t,t0):
		'''Compute single simple exponential decay
		Parameters
		t : array-like, time values
		t0 : float, decay constant
		Returns
		array-like, exp(-t/t0)'''
		phi =  np.exp(-t/t0)
		return phi

	@staticmethod
	def expDecay(t,A,t0):
		'''Exponential decay with offset for endpoint
		Parameters
		t : array-like, time values
		A : float, shift factor for endpoint
		t0 : float, decay constant
		Returns
		array-like, 1 + A*(exp(-t/t0)-1)'''
		phi = 1 + A*( np.exp(-t/t0) - 1 )   # shift endpoint
		return phi

	@staticmethod
	def expDecay2(t,A,t0):
		'''Exponential decay with starting amplitude shift
		Parameters
		t : array-like, time values
		A : float, starting amplitude
		t0 : float, decay constant
		Returns
		array-like, A*exp(-t/t0)'''
		phi = A*np.exp(-t/t0)
		return phi

	@staticmethod
	def expDecay3(t,A,t0):
		'''Exponential decay shifted to endpoint -A
		Parameters
		t : array-like, time values
		A : float, amplitude shift
		t0 : float, decay constant
		Returns
		array-like, A*(exp(-t/t0)-1)'''
		phi = A*(np.exp(-t/t0)-1)
		return phi

	@staticmethod
	def expDecay4(t,As,Ae,t0):
		'''Exponential decay with independent start and endpoint shifts
		Parameters
		t : array-like, time values
		As : float, starting amplitude shift
		Ae : float, endpoint shift
		t0 : float, decay constant
		Returns
		array-like, As*exp(-t/t0)-Ae'''
		phi = As*np.exp(-t/t0)-Ae
		return phi

	@staticmethod
	def expDecay_KWW(t,A1,A2,tc,t0,beta,tww):
		'''Combined exponential and KWW (stretched exponential) decay
		Parameters
		t : array-like, time values
		A1 : float, amplitude of initial exponential
		A2 : float, amplitude for KWW (updated for continuity)
		tc : float, crossover time
		t0 : float, decay constant for exponential
		beta : float, stretching exponent for KWW
		tww : float, characteristic KWW relaxation time
		Returns
		array-like, combined exponential + KWW decay curve'''
		tl =  t[t<tc]   # times before crossover
		tup = t[t>=tc]  # times after crossover
		phil = Analytical_Expressions.expDecay(tl,A1,t0)   # exponential part
		A2 = Analytical_Expressions.expDecay(tc,A1,t0)   # continuity at tc
		phiup = Analytical_Expressions.KWW(tup,A2,tc,beta,tww)   # KWW part
		return np.concatenate( (phil,phiup) )   # full curve
