"""Energy (.xvg) analysis, XPCS readers, plotter, inverse Fourier.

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





class Energetic_Analysis():
    '''
    Class to analyze GROMACS energy files (.xvg format).
    Currently supports basic reading and plotting; needs improvement for more formats.
    '''
    def __init__(self,file):
        """
        Initialize the Energetic_Analysis object and read the data file.
        Parameters
        ----------
        file : str, path to the .xvg energy file
        """
        self.data_file = file
        if self.data_file[-4:] == '.xvg':
            self.xvg_reader()
        else:
            raise NotImplementedError('Currently only accepting xvg files')

    def xvg_reader(self):
        """
        Read an .xvg GROMACS energy file and store it as a pandas DataFrame.
        Attributes
        ----------
        self.data : pd.DataFrame, columns are 'time' + legends extracted from the file
        """
        with open(self.data_file) as f:
            lines = f.readlines()

        columns = ['time']  # initialize columns with 'time'
        rows = []
        for line in lines:
            l = line.split()
            if len(l) == 0 or line[0] == '#':
                continue
            if line[0] == '@':
                # e.g. @ s1 legend "Kinetic En." -> the full quoted name, spaces included
                if len(l) > 2 and l[1][0] == 's' and l[2] == 'legend':
                    columns.append(line.split('"')[1])
                continue
            rows.append(l)

        data = np.array(rows, dtype=float)
        self.data = pd.DataFrame(data, columns=columns)
        return

    # units of the common gmx energy terms, used for the y labels
    units = {'Potential':'kJ/mol', 'Kinetic En.':'kJ/mol', 'Total Energy':'kJ/mol',
             'Conserved En.':'kJ/mol', 'Enthalpy':'kJ/mol', 'Temperature':'K',
             'Pressure':'bar', 'Volume':r'nm$^3$', 'Density':r'kg/m$^3$',
             'Box-X':'nm', 'Box-Y':'nm', 'Box-Z':'nm', 'pV':'kJ/mol'}

    def multi_plot(self,groups=None,size=3.5,dpi=300,time_units='ns',
                   title=None,fname=None,cmap=None):
        """
        Plot the energy terms versus time, one subplot per group of columns.
        Parameters
        ----------
        groups : list of lists of str, columns drawn together in each subplot.
            Default: Potential, Kinetic and Total energy in the first subplot,
            every other column in its own subplot.
        size : float, figure width in inches; fonts, line widths and ticks scale with it
        dpi : int, figure resolution in dots per inch
        time_units : str, 'ps' (as in the file) or 'ns'
        title : str or None, title of the figure
        fname : str or None, filename for saving
        cmap : dict or None, colors for each column
        """
        if groups is None:
            energies = [c for c in ['Potential','Kinetic En.','Total Energy']
                        if c in self.data.columns]
            groups = [energies] if energies else []
            groups += [[c] for c in self.data.columns
                       if c != 'time' and c not in energies]
        if cmap is None:
            c = plotter.colors.semisafe
            cols = [col for g in groups for col in g]
            cmap = {col: c[i % len(c)] for i,col in enumerate(cols)}

        x = self.data['time'].to_numpy()
        if time_units == 'ns':
            x = x/1000

        n = len(groups)
        figsize = (size, 0.45*size*n)
        fs = 2.5*size/3  # base font size
        # constrained layout keeps room for every label, including the x label
        fig,axes = plt.subplots(n,1,figsize=figsize,dpi=dpi,sharex=True,squeeze=False,
                                layout='constrained')
        axes = axes[:,0]
        if title is not None:
            fig.suptitle(title, fontsize=1.2*fs)
        for ax,group in zip(axes,groups):
            ax.minorticks_on()
            ax.tick_params(direction='in', which='minor', length=size*0.5,
                           width=size*0.1, labelsize=fs)
            ax.tick_params(direction='in', which='major', length=size*1.0,
                           width=size*0.15, labelsize=fs)
            for spine in ax.spines.values():
                spine.set_linewidth(size*0.15)
            ax.yaxis.get_offset_text().set_fontsize(fs)  # the "1e6" multiplier
            for col in group:
                ax.plot(x, self.data[col].to_numpy(), lw=0.15*size,
                        color=cmap[col], label=col)
            unit = self.units.get(group[0], '')
            name = 'Energy' if len(group) > 1 else group[0]
            ax.set_ylabel('{:s} ({:s})'.format(name,unit) if unit else name,
                          fontsize=fs)
            if len(group) > 1:
                ax.legend(frameon=False, fontsize=0.92*fs, ncol=len(group))
        axes[-1].set_xlabel('time ({:s})'.format(time_units), fontsize=1.2*fs)
        axes[-1].set_xlim(x[0], x[-1])
        fig.align_ylabels(axes)
        if fname is not None:
            plt.savefig(fname, bbox_inches='tight')
        plt.show()
        return

    def simple_plot(self,ycols,xcol='time',size=3.5,dpi=300,
                    title='',func=None,
                    xlabel=['time (ps)'],save_figs=False,fname=None,path=None):
        """
        Plot selected columns from the energy data.
        Parameters
        ----------
        ycols : list of str, columns to plot on y-axis
        xcol : str, column to plot on x-axis (default 'time')
        size : float, figure size multiplier
        dpi : int, figure resolution in dots per inch
        title : str, title of the plot
        func : str, name of function to apply to y values before plotting
        xlabel : list of str, x-axis labels
        save_figs : bool, whether to save figure
        fname : str, filename for saving
        path : str, directory path to save figure
        """
        figsize = (size,size)
        plt.figure(figsize=figsize,dpi=dpi)
        plt.minorticks_on()
        plt.tick_params(direction='in', which='minor', length=1.5*size)
        plt.tick_params(direction='in', which='major', length=1.5*size)
        plt.xlabel('time (ps)', fontsize=size*3)
        x = self.data[xcol].to_numpy()
        funcs = globals()[func] if func is not None else None  # get function from globals

        # loop over y columns and plot
        for ycol in ycols:
            y = self.data[ycol].to_numpy()
            plt.plot(x, y, label=ycol)
            if funcs is not None:
                plt.plot(x, funcs(y), label='{} - {}'.format(ycol, func))
        plt.legend(frameon=False)

        # save figure if requested
        if fname is not None:
            if path is not None:
                plt.savefig('{}\{}'.format(path, fname), bbox_inches='tight')
            else:
                plt.savefig('{}'.format(fname), bbox_inches='tight')
        plt.show()


class XPCS_communicator():
    '''
    Static methods for handling XPCS relaxation data.
    Includes reading multiple XPCS files, plotting distributions, and saving data for XPCS analysis.
    '''
    @staticmethod
    def ReadPlot_XPCSdistribution(files,**plot_kwargs):
        """
        Read multiple XPCS output files, plot distributions, and return dictionary of data.
        Parameters
        ----------
        files : list of str, paths to XPCS batch files
        plot_kwargs : dict, additional plotting keyword arguments
        Returns
        -------
        datadict : dict, keys are file identifiers, values are XPCS_Reader objects
        """
        datadict = dict()
        for file in files:
            key = file.split('/')[-1].split('.XPCSCONTINbatch')[0].replace('xpcs_','')
            datadict[key] = XPCS_Reader(file)
        plotter.relaxation_time_distributions(datadict,**plot_kwargs)
        return datadict

    @staticmethod
    def write_xy_forXPCS(fname,x,y):
        """
        Write x-y data to a file in XPCS-compatible format with tiny random noise on y.
        Parameters
        ----------
        fname : str, output filename
        x : np.ndarray, x values
        y : np.ndarray, y values
        """
        data = np.zeros((x.shape[0],3),dtype=float)
        data[:,0] = x
        data[:,1] = y
        data[:,2] += np.random.uniform(0,1e-9,x.shape[0])
        np.savetxt(fname,data)
        return

    @staticmethod
    def write_data_forXPCS(datadict,path='XPCS_data',cutf=None,midtime=None,num=100):
        """
        Save XPCS data dictionary to files, optionally applying cutoffs and logarithmic sampling.
        Parameters
        ----------
        datadict : dict, XPCS_Reader data
        path : str, directory to save files
        cutf : dict or None, maximum x value for each dataset
        midtime : float or None, middle time for logarithmic sampling
        num : int, number of points to sample
        """
        if cutf is None:
            cutf = {k:10**10 for k in datadict}
        for k, dy in datadict.items():
            fn = '{:s}\\xpcs_{:}.txt'.format(path,k)
            x = ass.numpy_keys(dy)/1000
            y = ass.numpy_values(dy)
            t = x <= cutf[k]
            x = x[t]
            y = y[t]
            args = plotter.sample_logarithmically_array(x, midtime=midtime, num=num)
            xw = x[args]
            yw = y[args]
            XPCS_communicator.write_xy_forXPCS(fn, xw, yw+1)
        return


class XPCS_Reader():
    '''
    Class to read and process individual XPCS relaxation data files.
    Stores relaxation modes, parameters, fitted curves, and contributions.
    '''
    def __init__(self,fname,fitfunc='freq'):
        """
        Initialize XPCS_Reader and read data from a file.
        Parameters
        ----------
        fname : str, path to XPCS file
        fitfunc : str, fitting function name to use (default 'freq')
        """
        self.relaxation_modes = []
        self.params = []
        self.params_std = []
        self.func = getattr(fitFuncs, fitfunc)

        with open(fname,'r') as f:
            lines = f.readlines()
            f.closed

        # Parse metadata
        for i,line in enumerate(lines):
            l = line.strip()
            if 'Background' in l: self.background = float(l.split(':')[1])
            if 'log Lagrange Multiplier' in l: self.reg = float(l.split(':')[1])
            if 'log(Upsilon)' in line: linum = i+2
            if 'Kohlrausch Exponent' in l: self.ke = float(l.split(':')[1])

        # Read relaxation modes and parameters
        for i,line in enumerate(lines[linum:]):
            l = line.strip().split()
            if '----' in line: break
            self.relaxation_modes.append(float(l[0]))
            self.params.append(float(l[1]))
            self.params_std.append(float(l[2]))

        self.params = np.array(self.params)
        self.params_std = np.array(self.params_std)

        # Compute smoothness and relaxation times
        dlogtau = self.relaxation_modes[1] - self.relaxation_modes[0]
        self.smoothness = smoothness(self.params,dlogtau)
        self.relaxation_modes = 10**np.array(self.relaxation_modes)
        w = self.params
        f = self.relaxation_modes
        self.taus = self.relax()
        self.bounds = (f[0], f[-1])
        self.contributions = w * self.taus
        self.taur = self.tau_relax()
        self.t = np.logspace(-4, np.log10(self.taur)+2, num=10000)
        self.curve = self.fitted_curve(self.t)
        return

    def tau_relax(self):
        """
        Compute total relaxation time as the sum of contributions.
        Returns
        -------
        float, total relaxation time
        """
        return np.sum(self.contributions)

    def relax(self):
        """
        Compute relaxation times for each mode based on Kohlrausch exponent.
        Returns
        -------
        np.ndarray, relaxation times
        """
        if self.ke == 1.0:
            return 1.0/self.relaxation_modes
        elif self.ke == 2.0:
            return 0.5*np.sqrt(np.pi)/np.sqrt(self.relaxation_modes)

    def plot_distribution(self,size=3.5,xlim=(-6,8),title=None):
        """
        Plot relaxation mode distribution (weights and contributions) in log-log scale.
        Parameters
        ----------
        size : float, figure size multiplier
        xlim : tuple of int, x-axis limits for log scale
        title : str or None, plot title
        """
        fig,ax = plt.subplots(figsize=(size,size),dpi=300)
        plt.minorticks_on()
        plt.tick_params(direction='in', which='minor', length=size*1.5)
        plt.tick_params(direction='in', which='major', length=size*3)
        plt.yscale('log')
        plt.xscale('log')
        if title is not None: plt.title(title)
        xticks = [10**x for x in range(xlim[0], xlim[1]+1)]
        plt.xticks(xticks, fontsize=min(2.5*size, 2.5*size*8/len(xticks)))
        plt.yticks(fontsize=2.5*size)
        plt.xlabel(r'$f$ / $ns^{-1}$', fontsize=2*size)

        locmin = matplotlib.ticker.LogLocator(base=10.0, subs=np.arange(0.1,1,0.1), numticks=12)
        ax.xaxis.set_minor_locator(locmin)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

        x = self.relaxation_modes
        w = self.params
        c = self.contributions

        # Plot weights and contributions
        plt.plot(x, w, ls='--', lw=0.25*size, marker='o', markersize=size*1.2, markeredgewidth=0.15*size, fillstyle='none', label='w')
        plt.plot(x, c, ls='--', lw=0.25*size, marker='s', markersize=size*1.2, markeredgewidth=0.15*size, fillstyle='none', label='c')
        plt.legend(frameon=False, fontsize=2.3*size)
        plt.show()
        return

    def fitted_curve(self,x):
        """
        Compute the fitted relaxation curve at given x values using the assigned fitting function.
        Parameters
        ----------
        x : np.ndarray, x values at which to evaluate the curve
        Returns
        -------
        np.ndarray, fitted curve values
        """
        fc = self.func(x, self.bounds[0], self.bounds[1], self.params)
        try: fc += self.background
        except AttributeError: pass
        return fc

class plotter():
    '''
    Class for plotting XPCS and dynamics data.
    Contains color palettes, linestyles, and static methods for various plotting routines.
    '''
    def __init__(self):
        return

    class colors():
        qualitative = ['#e41a1c','#377eb8','#4daf4a','#984ea3','#ff7f00','#ffff33','#a65628','#f781bf','#999999']
        diverging = ['#d73027','#f46d43','#fdae61','#fee08b','#ffffbf','#d9ef8b','#a6d96a','#66bd63','#1a9850']
        div6 = ['#d73027','#fc8d59','#fee090','#e0f3f8','#91bfdb','#4575b4']
        sequential = ['#fee0d2','#fc9272','#de2d26']
        safe = ['#1b9e77','#d95f02','#7570b3']
        semisafe = ['#1b9e77','#d95f02','#7570b3','#e7298a','#66a61e','#e6ab02','#a6761d','#666666']
        safe2 = ['#a6cee3','#1f78b4','#b2df8a']
        qual6 = ['#1b9e77','#d95f02','#7570b3','#e7298a','#66a61e','#e6ab02']

    class linestyles():
        lst_map = {
            'loosely dotted': (0, (1, 3)), 'dotted': (0, (1, 1)), 'densely dotted': (0, (2, 1)),
            'loosely dashed': (0, (5, 3)), 'dashed': (0, (4, 2)), 'densely dashed': (0, (3, 1)),
            'loosely dashdotted': (0, (5, 3, 1, 3)), 'dashdotted': (0, (4, 2, 1, 2)), 'densely dashdotted': (0, (3, 1, 1, 1)),
            'dashdotdotted': (0, (5, 2, 1, 2, 1, 2)), 'loosely dashdotdotted': (0, (4, 3, 1, 3, 1, 3)), 'densely dashdotdotted': (0, (3, 1, 1, 1, 1, 1))
        }
        lst3 = [lst_map['densely dotted'], lst_map['loosely dashed'], lst_map['densely dashed']]
        lst4 = [lst_map['densely dotted'], lst_map['loosely dotted'], lst_map['densely dashed'], lst_map['loosely dashed']]
        lst6 = [lst_map['loosely dotted'], lst_map['dotted'], lst_map['dashed'], lst_map['loosely dashdotted'], lst_map['dashdotted'], lst_map['densely dashdotted']]
        lst7 = ['-', '-.', '--', lst_map['loosely dotted'], lst_map['dotted'], lst_map['dashed'], lst_map['loosely dashdotted'], lst_map['dashdotted'], lst_map['densely dashdotted'], lst_map['densely dotted']]

    @staticmethod
    def boldlabel(label):
        """
        Make each word in a label bold using LaTeX formatting.
        Parameters
        ----------
        label : str, input label
        Returns
        -------
        str, bolded label
        """
        label = label.split(' ')
        boldl = ' '.join([r'$\mathbf{'+l+'}$' for l in label])
        return boldl

    @staticmethod
    def relaxation_time_distributions(datadict,fitobject='params',yscale=None,size=3.5,fname=None,title=None,
                                      cmap=None,xlim=(-6,6),pmap=None,ylim=(1e-6,1.0),units='ns',mode='tau'):
        """
        Plot relaxation time distributions from XPCS data.
        Parameters
        ----------
        datadict : dict, keys are identifiers, values are XPCS_Reader objects
        fitobject : str, 'params' or 'eps_imag' for plotting
        yscale : str or None, y-axis scale
        size : float, figure size multiplier
        fname : str or None, save filename
        title : str or None, plot title
        cmap : dict or None, colors for each dataset
        xlim : tuple, x-axis limits in log scale
        pmap : dict or None, marker styles
        ylim : tuple, y-axis limits
        units : str, time units
        mode : str, 'tau' or 'freq' for x-axis label
        """
        if cmap is None:
            c = plotter.colors.semisafe
            try: cmap = {k: c[i] for i,k in enumerate(datadict.keys())}
            except IndexError:
                color_map = matplotlib.cm.get_cmap('viridis')
                cmap = {k: color_map(i/len(datadict)) for i,k in enumerate(datadict.keys())}
        if pmap is None:
            pmap = {k:'o' for k in datadict}
        figsize = (size,size)
        dpi = 300
        fig,ax = plt.subplots(figsize=figsize,dpi=dpi)
        plt.minorticks_on()
        plt.tick_params(direction='in', which='minor', length=size*1.5)
        plt.tick_params(direction='in', which='major', length=size*3)
        plt.xscale('log')
        if yscale is not None:
            plt.yscale(yscale)
            plt.ylim(ylim)
        if title is not None: plt.title(title)
        xticks = [10**x for x in range(xlim[0], xlim[1]+1)]
        plt.xticks(xticks, fontsize=min(2.5*size, 2.5*size*8/len(xticks)))
        plt.yticks(fontsize=2.5*size)
        lab = 'freq' if mode=='freq' else r'\tau'
        units_label = '{:s}^{-1}'.format(units) if mode=='freq' else units
        plt.xlabel(r'${:s}$ / ${:s}$'.format(lab,units_label), fontsize=2*size)
        locmin = matplotlib.ticker.LogLocator(base=10.0, subs=np.arange(0.1,1,0.1), numticks=12)
        ax.xaxis.set_minor_locator(locmin)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for i,(k,f) in enumerate(datadict.items()):
            if fitobject=='params': x, y = f.relaxation_modes, f.params
            elif fitobject=='eps_imag': x, y = f.omega, f.eps_imag
            plt.plot(x, y, ls='--', lw=0.25*size, marker=pmap[k], markeredgewidth=0.15*size,
                     fillstyle='none', color=cmap[k], label=k)
        plt.legend(frameon=False, fontsize=2.3*size)
        if fname is not None: plt.savefig(fname,bbox_inches='tight')
        plt.show()
        return

    @staticmethod
    def sample_logarithmically_array(x, midtime=None, num=100, first_ten=True):
        """
        Generate indices to sample an array logarithmically.
        Parameters
        ----------
        x : np.ndarray, array to sample
        midtime : float or iterable of floats, optional intermediate times
        num : int, number of samples
        first_ten : bool, whether to include first 10 points
        Returns
        -------
        np.ndarray, indices of sampled points
        """
        if midtime is not None:
            if not ass.iterable(midtime):
                midtime = [float(midtime)]
            else:
                midtime = [float(m) for m in midtime]
            midtime.append(float(x[-1]))
        else:
            midtime = [float(x[-1])]

        nm = len(midtime)
        args = np.array([0])
        if first_ten: num -= nm*10
        num = int(num/nm)
        i = 0
        for midt in midtime:
            mid = x[x<=midt].shape[0]
            if first_ten:
                fj = int(round(10**i,0))
                args = np.concatenate((args, [j for j in range(fj,fj+10)]+[fj-1]))
            try:
                lgsample = np.logspace(i, np.log10(mid), num=num).round(0)
                args = np.concatenate((args, np.array(lgsample, dtype=int)))
            except ValueError as e:
                logger.warning('Expected ValueError{}\nConsider increasing number of sampling points'.format(e))
            i = np.log10(mid)
        args = np.unique(args[args<x.shape[0]])
        return np.array(args,dtype=int)


class inverseFourier():
    '''
    Class to perform inverse Fourier transforms on a given function.
    Stores time array, Fourier-transformed function, and angular frequencies.
    '''
    def __init__(self, t, ft, omega, omega_0=1e-16, omega_oo=1e16):
        """
        Initialize the inverseFourier object.
        Parameters
        ----------
        t : np.ndarray, time array
        ft : np.ndarray, Fourier-transformed function values
        omega : float or np.ndarray, angular frequency/frequencies
        omega_0 : float, lower reference frequency for normalization
        omega_oo : float, upper reference frequency for normalization
        """
        self.t = t
        self.ft = ft
        self.omega = omega
        self.omega_0 = omega_0
        self.omega_oo = omega_oo
        return

    @staticmethod
    def derft(ft, t):
        """
        Numerical derivative of a function with respect to time.
        Parameters
        ----------
        ft : np.ndarray, function values
        t : np.ndarray, time array
        Returns
        -------
        np.ndarray, derivative of ft with respect to t
        """
        d = np.empty(ft.shape[0], dtype=float)
        d[0] = (ft[1]-ft[0])/(t[1]-t[0])
        d[-1] = (ft[-2]-ft[-1])/(t[-1]-t[-2])
        for i in range(1, ft.shape[0]-1):
            d[i] = (ft[i+1]-ft[i-1])/(t[i+1]-t[i-1])
        return d

    def find_epsilon(self, normalize=True):
        """
        Compute epsilon (inverse Fourier transform) from the derivative of ft.
        Parameters
        ----------
        normalize : bool, whether to normalize the result using omega_0 and omega_oo
        Returns
        -------
        np.ndarray or complex, epsilon values at self.omega
        """
        def ep_epp(t, dft, o):
            I = -simpson(dft * np.exp(-1j*o*t), x=t)
            return I

        dft = self.derft(self.ft, self.t)
        if ass.iterable(self.omega):
            eps = np.array([ep_epp(self.t, dft, o) for o in self.omega])
        else:
            eps = ep_epp(self.t, dft, self.omega)

        if normalize:
            eps0 = ep_epp(self.t, dft, self.omega_0)
            epsoo = ep_epp(self.t, dft, self.omega_oo)
            eps = eps * (eps0 - epsoo) + epsoo
        return eps
