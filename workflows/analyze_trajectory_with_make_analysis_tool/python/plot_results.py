"""
Plot the pickles written by make_analysis_tool.py:
  density profiles  {'d': distances, 'rho': total, <molecule>: profile, ...}  -> rho(z), linear and log
  dynamics          {<population>: {'time': ..., <property>: ...}, ...}       -> property(t), log-log
Usage: python plot_results.py output/*.pickle      (writes <pickle>.png next to each pickle)
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import md_pipeline as mdp

size = 3.3


def axes(ncols=1):
    fig, ax = plt.subplots(1, ncols, figsize=(size * ncols, 0.8 * size), dpi=300, constrained_layout=True)
    for a in np.atleast_1d(ax):
        a.minorticks_on()
        a.tick_params(direction='in', which='both')
    return fig, ax


for path in sys.argv[1:]:
    data = mdp.ass.read_pickle(path)
    out = os.path.splitext(path)[0] + '.png'
    if isinstance(data, dict) and 'd' in data and 'rho' in data:          # density profile
        fig, (a1, a2) = axes(2)
        d = np.asarray(data['d'])
        for a in (a1, a2):
            a.plot(d, data['rho'], color='k', lw=0.8, label='total')
            for k, rho in data.items():
                if k not in ('d', 'rho') and np.shape(rho) == d.shape:
                    a.plot(d, rho, lw=0.8, ls='--', label=k)
            a.set_xlabel('z (nm)')
            a.set_ylabel(r'$\rho$ (g/cm$^3$)')
        a2.set_yscale('log')
        a2.set_ylim(1e-3, None)
        a1.legend(frameon=False, fontsize=6)
    else:                                                                 # dynamics per population
        fig, ax = axes()
        for k, v in data.items():
            if not isinstance(v, dict) or 'time' not in v:
                continue
            prop = next(p for p in v if p != 'time' and np.shape(v[p]) == np.shape(v['time']))
            t, y = np.asarray(v['time'])[1:], np.asarray(v[prop])[1:]
            ax.plot(t, y, lw=0.8, label=k)
            ax.set_ylabel(prop)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('t (ps)')
        ax.legend(frameon=False, fontsize=6)
    fig.savefig(out)
    plt.close(fig)
    print(f'{path} -> {out}')
