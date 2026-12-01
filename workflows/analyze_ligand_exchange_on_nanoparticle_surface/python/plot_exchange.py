"""
Ligand-exchange plot from compute_exchange.py's pickle:
  (a) surface coverage: fraction of the adsorbed mass (atoms within dads of the surface)
      that belongs to each species, theta_i(t) = m_i,ads / sum_j m_j,ads
  (b) adsorbed amount Gamma (mg/m^2) of each species: full mass of the molecules with
      >= 1 atom within dads per particle surface; right axis: the same mass in 10^3 g/mol.
      Without an area in the pickle, only the mass (10^3 g/mol) is plotted.

Usage:
    python plot_exchange.py output/exchange_dads0.4.pickle [--species S1P1=PVP,DEA=DEA,TIP3=water]
                            [--smooth 1] [--show]
    --species: order and legend labels (moleculetype=label, comma separated);
               default: every species in the pickle, labelled by its moleculetype name
    --smooth:  running-average window in frames (default 1 = raw)
Writes: <pickle>.png
"""
import argparse
import os
import pickle

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('pickle')
p.add_argument('--species', default='', help='e.g. S1P1=PVP,DEA=DEA,TIP3=water')
p.add_argument('--smooth', type=int, default=1)
p.add_argument('--show', action='store_true', help='open a window after saving')
args = p.parse_args()
if not args.show:
    matplotlib.use('Agg')

PKL, SMOOTH = args.pickle, args.smooth
with open(PKL, 'rb') as f:
    data = pickle.load(f)
info = data['info']

label = dict(s.split('=') for s in args.species.split(',') if s) if args.species else {}
species = [s for s in label if s in data['atoms']] + [s for s in data['atoms'] if s not in label]
palette = ['#1f77b4', '#d62728', '#7f7f7f'] + list(plt.get_cmap('tab10').colors[1:])
color = {s: palette[i % len(palette)] for i, s in enumerate(species)}

t = np.array(sorted(data['atoms'][species[0]]))
ads = {s: np.array([data['atoms'][s][k] for k in t]) for s in species}
mol = {s: np.array([data['molecules'][s][k] for k in t]) for s in species}
total = np.sum([ads[s] for s in species], axis=0)
theta = {s: ads[s] / total for s in species}
mads = {s: mol[s] / 1000 for s in species}                     # adsorbed-molecule mass, 10^3 g/mol
AREA = info.get('area_nm2')                                    # nm^2, set by compute_exchange.py
k_gamma = 1.66054 / AREA if AREA else None                     # 10^3 g/mol -> mg/m^2
nads = {s: mol[s] / (info['total_mass'][s] / info['nmol'][s]) for s in species}  # for the printout


def smooth(y):
    if SMOOTH <= 1 or len(y) < SMOOTH:
        return y
    return np.convolve(y, np.ones(SMOOTH) / SMOOTH, mode='valid')


ts = smooth(t) / 1000  # ns

# figure width in inches; fonts, line widths and ticks scale with it
size = 3.3
fs = 1.7 * size
lw = 0.35 * size
plt.rcParams.update({
    'font.size': fs, 'axes.labelsize': 1.3 * fs, 'axes.titlesize': fs,
    'xtick.labelsize': 1.2 * 0.9 * fs, 'ytick.labelsize': 1.2 * 0.9 * fs, 'legend.fontsize': 1.3 * 0.8 * fs,
    'axes.linewidth': 0.5 * lw,
    'xtick.direction': 'in', 'ytick.direction': 'in',          # ticks inside the axes
    'xtick.major.width': 1.2 * 0.5 * lw, 'ytick.major.width': 1.2 * 0.5 * lw,
    'xtick.minor.width': 1.2 * 0.35 * lw, 'ytick.minor.width': 1.2 * 0.35 * lw,
    'xtick.major.size': 1.2 * 0.9 * size, 'ytick.major.size': 1.2 * 0.9 * size,
    'xtick.minor.size': 1.2 * 0.5 * size, 'ytick.minor.size': 1.2 * 0.5 * size,
})

fig, (a1, a2) = plt.subplots(2, 1, figsize=(size, 1.3 * size), dpi=300, sharex=True,
                             constrained_layout=True)
for s in species:
    kw = dict(color=color[s], lw=lw, label=label.get(s, s))
    a1.plot(ts, smooth(theta[s]), **kw)
    a2.plot(ts, smooth(mads[s] * k_gamma if AREA else mads[s]), **kw)

a1.set_ylabel(r'coverage $\theta_i$ (mass fraction)')
a1.set_ylim(-0.05, 1.05)
if AREA:
    a2.set_ylabel(r'$\Gamma$ (mg/m$^2$)')
    sec = a2.secondary_yaxis('right', functions=(lambda g: g / k_gamma, lambda m: m * k_gamma))
    sec.set_ylabel(r'adsorbed mass (10$^3$ g/mol)')
else:
    a2.set_ylabel(r'adsorbed mass (10$^3$ g/mol)')
a2.set_xlabel('time (ns)')
a1.axhline(0.0, color='k', ls='--', lw=0.35 * lw, zorder=0)   # empty surface
a1.axhline(1.0, color='k', ls='--', lw=0.35 * lw, zorder=0)   # full coverage
if a2.get_yscale() == 'linear':                                # denser ticks on the bottom panel
    a2.yaxis.set_major_locator(MaxNLocator(nbins=13, steps=[1, 2, 5, 10]))   # round steps (10, 20, ...)
    a2.yaxis.set_minor_locator(AutoMinorLocator(2))
    if AREA:                                                   # secondary axis (adsorbed mass)
        sec.yaxis.set_major_locator(MaxNLocator(nbins=13, steps=[1, 2, 5, 10]))
        sec.yaxis.set_minor_locator(AutoMinorLocator(2))
a2.xaxis.set_minor_locator(AutoMinorLocator(5))                # shared x: minor ticks on both panels
for a in (a1, a2):
    a.grid(alpha=0.3, lw=0.3 * lw)
a1.legend(frameon=False, ncol=len(species), loc='lower center', bbox_to_anchor=(0.5, 1.0),
          handlelength=0.5 * size, columnspacing=0.4 * size)

out = os.path.splitext(PKL)[0] + '.png'
fig.savefig(out, bbox_inches='tight', dpi=300)
print(f'{len(t)} frames, t = {t[0]/1000:g}-{t[-1]/1000:g} ns -> {out}')
for s in species:
    print(f'{label.get(s, s):6s} theta {theta[s][0]:.3f} -> {theta[s][-1]:.3f}, '
          f'adsorbed molecules {nads[s][0]:.0f} -> {nads[s][-1]:.0f} '
          f'({mads[s][0]:.1f} -> {mads[s][-1]:.1f} 10^3 g/mol'
          + (f', Gamma {mads[s][0]*k_gamma:.2f} -> {mads[s][-1]*k_gamma:.2f} mg/m^2)' if AREA else ')'))
if args.show:
    plt.show()
