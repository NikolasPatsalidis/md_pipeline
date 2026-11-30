"""
Segmental and chain dynamics of a bulk polymer (Tutorial 2, sections 1.1 and 1.2):
  1. P1(t) = <u(0).u(t)> of segment vectors of increasing length and of the end-to-end vector
     (calc_vectors_t + Dynamics('P1')), from the whole trajectory;
  2. MSD(t) of segment and chain centres of mass (calc_segCM_t + Dynamics('MSD')), from the
     no-jump trajectory;
  3. P1(t) of one vector type in z layers: filters={'z': [...]} gives, per layer and frame, the
     vectors that belong to it; Dynamics(..., filt_t=...) averages over each population.
Settings come from config.sh (exported by run.sh). Results: output/*.pickle and output/*.png.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import md_pipeline as mdp


def cfg(name, default=None, cast=str):
    v = os.environ.get(name, '').strip()
    return cast(v) if v else default


def need(*paths):
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        sys.exit('missing input: ' + ', '.join(missing) + ' (run: bash get_test_data.sh, or edit config.sh)')


def selectors(s):
    """'4;PB 10;PB' -> [4, 'PB 10', 'PB']"""
    return [int(x) if x.strip().isdigit() else x.strip() for x in s.split(';') if x.strip()]


def plot(curves, fname, ylabel, logy=False, ylim=None):
    """curves: {label: (time_ps, values)}; skips t = 0 on the log time axis"""
    size = 3.3
    fig, ax = plt.subplots(figsize=(size, 0.8 * size), dpi=300, constrained_layout=True)
    for label, (t, y) in curves.items():
        ax.plot(t[1:], y[1:], lw=1, label=label)
    ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel('t (ps)')
    ax.set_ylabel(ylabel)
    ax.minorticks_on()
    ax.tick_params(direction='in', which='both')
    ax.legend(frameon=False, ncol=2, fontsize=7)
    fig.savefig(fname)
    plt.close(fig)
    print(f'  -> {fname}')


GRO, TOP, ITPS = cfg('GRO'), cfg('TOP'), cfg('ITPS', '').split()
TRR_W, TRR_NJ = cfg('TRR_WHOLE'), cfg('TRR_NOJUMP')
MAX_FRAMES = cfg('MAX_FRAMES', int(1e16), int)
need(GRO, TOP, TRR_W, TRR_NJ, *ITPS)
os.makedirs('output', exist_ok=True)
itps = ITPS if len(ITPS) > 1 else ITPS[0]

# 1. P1 of segments and chains (whole trajectory)
obj = mdp.Analysis(GRO, itps, fftop=TOP)
obj.read_file(TRR_W, num_end=MAX_FRAMES)
print(f'{TRR_W}: {obj.nframes} frames')
p1 = {}
for sel in selectors(cfg('P1_SEGMENTS', '4')):
    xt, _ = obj.calc_vectors_t(sel)
    d = obj.Dynamics('P1', xt)
    label = f'1-{sel}' if isinstance(sel, int) else str(sel)
    p1[label] = d
    print(f'P1 {label}: P1(t1) = {d["P1"][1]:.4f}, P1(t_end) = {d["P1"][-1]:.4f}')
mdp.ass.save_data(p1, 'output/P1_segments.pickle')
plot({k: (d['time'], d['P1']) for k, d in p1.items()}, 'output/P1_segments.png', r'$P_1$(t)', ylim=(1e-3, 1))
del obj

# 2. MSD of segment / chain centres of mass (no-jump trajectory)
obj = mdp.Analysis(GRO, itps, fftop=TOP)
obj.read_file(TRR_NJ, num_end=MAX_FRAMES)
print(f'{TRR_NJ}: {obj.nframes} frames')
msd = {}
for sel in selectors(cfg('MSD_SEGMENTS', '4')):
    xt, _ = obj.calc_segCM_t(sel)
    d = obj.Dynamics('MSD', xt)
    label = f'seg 1-{sel}' if isinstance(sel, int) else str(sel)
    msd[label] = d
    print(f'MSD {label}: MSD(t_end) = {d["MSD"][-1]:.3f} nm^2')
mdp.ass.save_data(msd, 'output/MSD_segments.pickle')
plot({k: (d['time'], d['MSD']) for k, d in msd.items()}, 'output/MSD_segments.png', r'MSD(t) (nm$^2$)', logy=True)

# 3. P1 per z layer (filters)
layers = [tuple(float(v) for v in l.split()) for l in cfg('Z_LAYERS', '').split(',') if l.strip()]
if layers:
    vec_t, filt_t = obj.calc_vectors_t(cfg('LAYER_VECTOR', 'C CD CD C').split(), filters={'z': layers})
    print(f'populations: {list(filt_t)}')
    p1z = {k: obj.Dynamics('P1', vec_t, filt_t=fs) for k, fs in filt_t.items()}
    mdp.ass.save_data(p1z, 'output/P1_z_layers.pickle')
    plot({f'{k} {layers[i]}': (d['time'], d['P1']) for i, (k, d) in enumerate(p1z.items())},
         'output/P1_z_layers.png', r'$P_1$(t)', logy=True, ylim=(1e-3, 1))
print('done')
