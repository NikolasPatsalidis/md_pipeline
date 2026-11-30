"""General helpers: ass (files, dicts, pickles, timing), binning helpers, maps (element data).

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


class ass():
    """
    The ASSISTANT class
    Provides utility functions to assist in data analysis including:
    1) Dictionary manipulation functions
    2) Data wrapping and trajectory handling helpers
    3) Printing, logging, and time formatting
    4) Numerical and averaging utilities
    """

    @staticmethod
    def update_dict_in_object(obj,name,di):
        """Update an object's attribute dictionary or create it if it doesn't exist.
        Parameters
        ----------
        obj : object
            Target object
        name : str
            Attribute name to update or create
        di : dict
            Dictionary to merge
        """
        if not hasattr(obj,name):
            setattr(obj,name,di)  # create new attribute
        else:
            getattr(obj,name).update(di)  # merge into existing dict
        return

    @staticmethod
    def list_ifint(i):
        """Return [i] if i is int, else return i as is."""
        if type(i) is int:
            return [i,]
        else:
            return i

    @staticmethod
    def list_ifstr(i):
        """Return [i] if i is str, else return i as is."""
        if type(i) is str:
            return [i,]
        else:
            return i

    @staticmethod
    def list_iffloat(i):
        """Return [i] if i is float, else return i as is."""
        if type(i) is float:
            return [i,]
        else:
            return i

    @staticmethod
    def make_dir(name):
        """Create nested directories if they do not exist.
        Parameters
        ----------
        name : str
            Directory path
        Returns
        -------
        a : int
            System call result (0 if successful)
        """
        name = name.replace('\\','/')  # normalise separators
        n = name.split('/')
        lists = ['/'.join(n[:i+1]) for i in range(len(n))]  # incremental paths
        a = 0
        for l in lists:
            if not os.path.exists(l):
                # Try creating directory
                a = os.system('mkdir {:s}'.format(l))
                if a!=0:
                    # Fallback for Windows-style path
                    s = l.replace('/','\\')
                    a = os.system('mkdir {:s}'.format(s))
        return a

    @staticmethod
    def numerical_derivative(x,y):
        """Compute numerical derivative of y with respect to x using central differences.
        Parameters
        ----------
        x : array_like
        y : array_like
        Returns
        -------
        d : np.ndarray, same shape as x
        """
        d = np.empty_like(x)  # one derivative value per x
        # Central difference for inner points
        d[1:-1] = (y[2:] -y[:-2])/(x[2:]-x[:-2])
        # Forward difference for first point
        d[0] = (y[1] -y[0])/(x[1]-x[0])
        # Backward difference for last point
        d[-1] = (y[-1]-y[-2])/(x[-2]-x[-1])
        return d

    beebbeeb = True

    @staticmethod
    def is_tuple_of_samesized_tuples(x):
        """Check if input is a tuple of tuples of equal lengths."""
        if type(x) is not tuple:
            return False
        for i in x:
            if type(i) is not tuple:
                return False
        try:
            x[0]
        except IndexError:
            return False  # empty tuple
        else:
            l = len(x[0])
            for i in x:
                if l != len(i):  # length mismatch
                    return False
        return True

    @staticmethod
    def rename_key(d,oldname,newname):
        """Rename a dictionary key."""
        d[newname] = d[oldname]
        del d[oldname]
        return

    @staticmethod
    def rename_keys_via_keyvalue(new_names,data_dict):
        """Rename dictionary keys using a mapping dictionary {old:new}."""
        new_dict = dict()
        for k,v in new_names.items():  # k: old key, v: new key
            new_dict[v] = data_dict[k]
        return new_dict

    @staticmethod
    def rename_keys_via_enumeration(new_names,data_dict):
        """Rename dictionary keys via enumeration over a list of new keys."""
        new_dict = dict()
        l = list(data_dict.keys())  # original key order
        for i,k in enumerate(new_names):
            new_dict[k] = data_dict[l[i]]
        return new_dict

    @staticmethod
    def rename_keys(new_names,data_dict):
        """General function to rename dictionary keys using a mapping or a list."""
        if type(new_names) is dict:
            data_dict = ass.rename_keys_via_keyvalue(new_names,data_dict)
        elif type(new_names) is list or type(new_names) is tuple:
            data_dict = ass.rename_keys_via_enumeration(new_names,data_dict)
        else:
            raise ValueError('new_names must be dict,list or tuple ')
        return data_dict

    @staticmethod
    def write_pickle(data,data_file):
        """Save data to a pickle file."""
        with open(data_file,'wb') as handle:
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return

    @staticmethod
    def read_pickle(data_file):
        """Load data from a pickle file."""
        with open(data_file, 'rb') as handle:
            data = pickle.load(handle)
        return data

    @staticmethod
    def save_data(data,fname,method='pickle'):
        """Save data using specified method."""
        if not ass.iterable(method):
            methods = [method,]
        for m in methods:
            if m =='pickle':
                ass.write_pickle(data,fname)
            else:
                raise NotImplementedError
        return

    @staticmethod
    def try_beebbeeb():
        """Optional beep sound to notify user."""
        if ass.beebbeeb:
            try:
                import winsound
                winsound.Beep(500, 1000)
                import time
                time.sleep(0.5)
                winsound.Beep(500, 1000)
            except:
                pass
        return

    @staticmethod
    def change_key(d,keyold,keynew):
        """Rename a dictionary key with error handling."""
        try:
            value = d[keyold]
        except KeyError as e:
            raise Exception('{} This key "{}" does not belong to the dictionary'.format(e,keyold))
        d[keynew] = value
        del d[keyold]
        return

    @staticmethod
    def dict_slice(d,i1,i2):
        """Slice a dictionary by index range."""
        return {k:v for i,(k,v) in enumerate(d.items()) if i1<=i<i2 }

    @staticmethod
    def numpy_keys(d):
        """Return dictionary keys as a numpy array."""
        return np.array(list(d.keys()))

    @staticmethod
    def numpy_values(d):
        """Return dictionary values as a numpy array."""
        return np.array(list(d.values()))

    @staticmethod
    def common_keys(d1,d2):
        """Return common keys between two dictionaries."""
        k1 = ass.numpy_keys(d1) ; k2 = ass.numpy_keys(d2)
        return np.intersect1d(k1,k2)

    @staticmethod
    def trunc_at(dold,dnew):
        """Return index in old dictionary before first key in new dictionary."""
        new_key_first = list(dnew.keys())[1]
        dko = ass.numpy_keys(dold)
        if len(dold) ==0:
            return 0
        try:
            fa = dko< new_key_first  # mask for keys strictly before new first key
        except:
            return 0
        else:
            dl = dko[fa]
            itrunc = np.where(dl[-1] == dko)[0][0]  # index of last old key to keep
            return itrunc

    @staticmethod
    def is_dict_of_dicts(data):
        """Check if a dictionary contains dictionaries as values."""
        ks = list(data.keys())
        try:
            v0 = data[ks[0]]
            return isinstance(v0, dict)
        except IndexError:
            return False

    @staticmethod
    def print_time(tf,name,nf=None):
        """Print formatted elapsed time for a function.
        Parameters
        ----------
        tf : float, total time in seconds
        name : str, function name
        nf : int, optional number of frames for average
        """
        s1 = ass.readable_time(tf)
        if nf is None:
            s2 =''
        else:
            s2 = ' Time/frame --> {:s}\n'.format( ass.readable_time(tf/nf))
        logger.info('Function "{:s}"\n{:s} Total time --> {:s}'.format(name,s2,s1))
        return

    @staticmethod
    def print_stats(stats):
        """Print percentages of chain types from stats dictionary."""
        print('ads chains  = {:4.4f} %'.format(stats['adschains_perc']*100))
        x = [stats[k] for k in stats if '_perc' in k and k.split('_')[0] in ['train','tail','loop','bridge'] ]
        tot = np.sum(x)
        for k in ['train','loop','tail','bridge']:
            print('{:s} = {:4.2f}%'.format(k,stats[k+'_perc']/tot*100))
        return

    @staticmethod
    def stay_True(dic):
        """Return cumulative logical AND across dictionary values (True accumulation)."""
        keys = list(dic.keys())
        stayTrue = {keys[0]:dic[keys[0]]}
        for i in range(1,len(dic)):
            stayTrue[keys[i]] = np.logical_and(stayTrue[keys[i-1]],dic[keys[i]])
        return stayTrue

    @staticmethod
    def become_False(dic):
        """Return cumulative logical AND of first value with NOT of subsequent values."""
        keys = list(dic.keys())
        bFalse = {keys[0]:dic[keys[0]]}
        for i in range(1,len(dic)):
            bFalse[keys[i]] = np.logical_and(bFalse[keys[0]],np.logical_not(dic[keys[i]]))
        return bFalse

    @staticmethod
    def iterable(arg):
        """Check if object is list, tuple, or dict."""
        return type(arg) is list or type(arg) is tuple or type(arg) is dict

    @staticmethod
    def readable_time(tf):
        """Convert seconds to human-readable h:m:s format."""
        hours = int(tf/3600)
        minutes = int((tf-3600*hours)/60)
        sec = tf-3600*hours - 60*minutes
        dec = sec - int(sec)
        sec = int(sec)
        return '{:d}h : {:d}\' : {:d}" : {:0.3f}"\''.format(hours,minutes,sec,dec)

    @staticmethod
    def rearrange_dict_keys(dictionary):
        """Swap levels of a dict-of-dict structure.
        Parameters
        ----------
        dictionary : dict of dicts
        Returns
        -------
        x : dict of dicts with swapped keys
        """
        x = {k2 : {k1:None for k1 in dictionary} for k2 in dictionary[list(dictionary.keys())[0]]}
        for k1 in dictionary:
            for k2 in dictionary[k1]:
                x[k2][k1] = dictionary[k1][k2]
        return x

    @staticmethod
    def check_occurances(a):
        """Check that all elements occur only once in an iterable."""
        x = set()
        for i in a:
            if i not in x:
                x.add(i)
            else:
                raise Exception('{} is more than once in the array'.format(i))
        return

    @jit(nopython=True,fastmath=True)
    def running_average(X,every=1):
        """Compute running average over array X."""
        n = X.shape[0]
        xrun_mean = np.zeros(n)  # running mean sampled every ``every`` steps
        for j in range(0,len(X),every):  # grow window from start up to j
            y = X[:j+1]
            n = y.shape[0]
            xrun_mean[j] = np.sum(y)/n
        return xrun_mean

    def moving_average(a, n=10) :
        """Compute moving average with window size n."""
        mov = np.empty_like(a)
        n2 = int(n/2)
        if n2%2 ==1: n2+=1
        up = a.shape[0]-n2  # last index where a full symmetric window fits
        for i in range(n2):
            mov[i] = a[:2*i+1].mean()  # grow window near the left boundary
        for i in range(n2,up):
            mov[i] = a[i-n2:i+n2+1].mean()  # full-width window in the bulk
        for i in range(up,a.shape[0]):
            j = (a.shape[0]-i)-1
            mov[i] = a[up-j:].mean()  # shrink window near the right boundary
        return mov

    def block_average(a, n=100) :
        """Compute block average with block size n."""
        bv = np.empty(int(a.shape[0]/n)+1,dtype=float)  # final block may be shorter
        for i in range(bv.shape[0]):
            x = a[i*n:(i+1)*n]
            bv[i] = x.mean()
        return bv

    def block_std(a, n=100) :
        """Compute block standard deviation with block size n."""
        bstd = np.empty(int(a.shape[0]/n),dtype=float)  # discard any leftover tail
        for i in range(bstd.shape[0]):
            x = a[i*n:(i+1)*n]
            bstd[i] = x.std()
        return bstd


def center_of_bins(bins):
    """Return geometric centres of 1D bins.

    Parameters
    ----------
    bins : ndarray
        Array of bin edges of length ``nbins + 1``.

    Returns
    -------
    ndarray
        Array of length ``nbins`` with ``0.5 * (bins[i] + bins[i+1])``.
    """
    nbins = bins.shape[0] - 1
    r = [0.5*(bins[i]+bins[i+1]) for i in range(nbins)]
    return np.array(r)

def filt_uplow(x,yl,yup):
    """Return mask for values strictly between lower and upper bounds.

    Parameters
    ----------
    x : ndarray
        Input data.
    yl, yup : float
        Lower and upper bounds; the mask is ``(yl < x) & (x <= yup)``.
    """

    return np.logical_and(np.greater(x,yl),np.less_equal(x,yup))


def binning(x,bins):
    """Count how many values of ``x`` fall into each 1D bin.

    Parameters
    ----------
    x : ndarray
        Input data to bin.
    bins : ndarray
        Bin edges of length ``nbins + 1``.

    Returns
    -------
    ndarray of int
        Counts per bin, where bin ``i`` corresponds to
        ``(bins[i], bins[i+1]]``.
    """
    nbins = bins.shape[0]-1
    n_in_bins = np.empty(nbins,dtype=int)
    for i in np.arange(0,nbins,1,dtype=int):
        filt = filt_uplow(x,bins[i],bins[i+1])
        n_in_bins[i] = np.count_nonzero(filt)
    return n_in_bins





class maps:
    charge_map = {'CD':-0.266,'C':0.154,'CE':0.164,
                  'hC':-0.01,'hCD':0.132,'hCE':-0.01
                      }

    elements_mass = {'H' : 1.008,'He' : 4.003, 'Li' : 6.941, 'Be' : 9.012,\
                 'B' : 10.811, 'C' : 12.011, 'N' : 14.007, 'O' : 15.999,\
                 'F' : 18.998, 'Ne' : 20.180, 'Na' : 22.990, 'Mg' : 24.305,\
                 'Al' : 26.982, 'Si' : 28.086, 'P' : 30.974, 'S' : 32.066,\
                 'Cl' : 35.453, 'Ar' : 39.948, 'K' : 39.098, 'Ca' : 40.078,\
                 'Sc' : 44.956, 'Ti' : 47.867, 'V' : 50.942, 'Cr' : 51.996,\
                 'Mn' : 54.938, 'Fe' : 55.845, 'Co' : 58.933, 'Ni' : 58.693,\
                 'Cu' : 63.546, 'Zn' : 65.38, 'Ga' : 69.723, 'Ge' : 72.631,\
                 'As' : 74.922, 'Se' : 78.971, 'Br' : 79.904, 'Kr' : 84.798,\
                 'Rb' : 84.468, 'Sr' : 87.62, 'Y' : 88.906, 'Zr' : 91.224,\
                 'Nb' : 92.906, 'Mo' : 95.95, 'Tc' : 98.907, 'Ru' : 101.07,\
                 'Rh' : 102.906, 'Pd' : 106.42, 'Ag' : 107.868, 'Cd' : 112.414,\
                 'In' : 114.818, 'Sn' : 118.711, 'Sb' : 121.760, 'Te' : 126.7,\
                 'I' : 126.904, 'Xe' : 131.294, 'Cs' : 132.905, 'Ba' : 137.328,\
                 'La' : 138.905, 'Ce' : 140.116, 'Pr' : 140.908, 'Nd' : 144.243,\
                 'Pm' : 144.913, 'Sm' : 150.36, 'Eu' : 151.964, 'Gd' : 157.25,\
                 'Tb' : 158.925, 'Dy': 162.500, 'Ho' : 164.930, 'Er' : 167.259,\
                 'Tm' : 168.934, 'Yb' : 173.055, 'Lu' : 174.967, 'Hf' : 178.49,\
                 'Ta' : 180.948, 'W' : 183.84, 'Re' : 186.207, 'Os' : 190.23,\
                 'Ir' : 192.217, 'Pt' : 195.085, 'Au' : 196.967, 'Hg' : 200.592,\
                 'Tl' : 204.383, 'Pb' : 207.2, 'Bi' : 208.980, 'Po' : 208.982,\
                 'At' : 209.987, 'Rn' : 222.081, 'Fr' : 223.020, 'Ra' : 226.025,\
                 'Ac' : 227.028, 'Th' : 232.038, 'Pa' : 231.036, 'U' : 238.029,\
                 'Np' : 237, 'Pu' : 244, 'Am' : 243, 'Cm' : 247, 'Bk' : 247,\
                 'Ct' : 251, 'Es' : 252, 'Fm' : 257, 'Md' : 258, 'No' : 259,\
                 'Lr' : 262, 'Rf' : 261, 'Db' : 262, 'Sg' : 266, 'Bh' : 264,\
                 'Hs' : 269, 'Mt' : 268, 'Ds' : 271, 'Rg' : 272, 'Cn' : 285,\
                 'Nh' : 284, 'Fl' : 289, 'Mc' : 288, 'Lv' : 292, 'Ts' : 294,\
                 'Og' : 294}
