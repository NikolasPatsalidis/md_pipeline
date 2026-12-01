"""
Dynamics of a confined polymer resolved by md_pipeline's population filters
(Tutorial 2: filters in a confined system, adsorption filter, dynOptions):
  conformations  P1(t) of a segment vector per conformation (train/tail/loop/bridge/free)
                 and per z layer
  msd            MSD(t) of segment centres of mass per conformation, layer and bond distance
                 to (non-)train segments
  adsorption     chain adsorption filter: desorption kinetics (plain and weighted by the
                 adsorbed fraction of each chain) and chain P1 with filters and weights
  tacf           torsion autocorrelation (TACF) of train dihedrals for the four filt_options
  filt_options   chain P1 with the four filt_options (simple, strict, const, change)
  fs             self-intermediate scattering function Fs(q,t) per z layer, four filt_options
Settings come from config.sh (exported by run.sh). Results: output/<analysis>.pickle/.png.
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


def intervals(s):
    """'0.7 1.1, 1.1 1.5' -> [(0.7, 1.1), (1.1, 1.5)]"""
    return [tuple(float(v) for v in x.split()) for x in s.split(',') if x.strip()]


def plot(curves, name, ylabel, logy=False):
    """curves: {label: (time_ps, values)}; writes output/<name>.png"""
    size = 3.3
    fig, ax = plt.subplots(figsize=(size, 0.8 * size), dpi=300, constrained_layout=True)
    for label, (t, y) in curves.items():
        ax.plot(t[1:], y[1:], lw=0.9, label=label)
    ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
    ax.set_xlabel('t (ps)')
    ax.set_ylabel(ylabel)
    ax.minorticks_on()
    ax.tick_params(direction='in', which='both')
    ax.legend(frameon=False, ncol=2, fontsize=6)
    fig.savefig(f'output/{name}.png')
    plt.close(fig)


def save(data, name):
    mdp.ass.save_data(data, f'output/{name}.pickle')
    print(f'  -> output/{name}.pickle, output/{name}.png')


GRO, TOP, TRR, ITPS = cfg('GRO'), cfg('TOP'), cfg('TRR'), cfg('ITPS', '').split()
MAX_FRAMES = cfg('MAX_FRAMES', int(1e16), int)
ANALYSES = cfg('ANALYSES', '').split()
VECTOR = cfg('VECTOR', 'C CD CD C').split()
OPTIONS = ['simple', 'strict', 'const', 'change']
need(GRO, TOP, TRR, *ITPS)
os.makedirs('output', exist_ok=True)

obj = mdp.Analysis_Confined(GRO, ITPS, fftop=TOP, conftype=cfg('CONFTYPE', 'zdir'),
                            polymer=cfg('POLYMER'), particle=cfg('PARTICLE'),
                            adsorption_interval=tuple(float(x) for x in cfg('ADSORPTION_INTERVAL').split()),
                            reference_point_method=cfg('REFERENCE'))
obj.read_file(TRR, num_end=MAX_FRAMES)
print(f'{TRR}: {obj.nframes} frames; adsorption interval {obj.adsorption_interval} nm; '
      f'reference point (frame 0) {obj.get_reference_point(0)}')

if 'conformations' in ANALYSES:
    print('== P1 per conformation and z layer')
    filters = {'conformations': cfg('CONFORMATIONS', 'train').split(), 'z': intervals(cfg('Z_LAYERS', ''))}
    xt, filt_t = obj.calc_vectors_t(VECTOR, filters=filters)
    dyn = {k: obj.Dynamics('P1', xt, filt_t=fs) for k, fs in filt_t.items()}
    plot({k: (d['time'], d['P1']) for k, d in dyn.items()}, 'P1_conformations_layers', r'$P_1$(t)')
    save(dyn, 'P1_conformations_layers')

if 'msd' in ANALYSES:
    print('== MSD per conformation, layer and bond distance to trains')
    filters = {'conformations': cfg('CONFORMATIONS', 'train').split(), 'z': intervals(cfg('Z_LAYERS', '')),
               'bonds_to_non_train': [(0, 3), (4, 10)], 'bonds_to_train': [(0, 4), (4, 10)]}
    xt, filt_t = obj.calc_segCM_t(cfg('MSD_SEGMENT', 24, int), filters=filters)
    msd = {k: obj.Dynamics('MSD', xt, filt_t=fs) for k, fs in filt_t.items()}
    plot({k: (d['time'], d['MSD']) for k, d in msd.items()}, 'MSD_filters', r'MSD(t) (nm$^2$)', logy=True)
    save(msd, 'MSD_filters')

if 'adsorption' in ANALYSES:
    print('== adsorption filter: desorption kinetics and chain dynamics')
    xt, filt_t = obj.calc_vectors_t(cfg('POLYMER'), filters={'adsorption': intervals(cfg('ADSORPTION_LAYERS', '0 1.0'))})
    print(f'  filter keys: {list(filt_t)}; mean adsorbed fraction (frame 0) {filt_t["degree"][0].mean():.3f}')
    k = obj.Kinetics(filt_t['ads'])
    kw = obj.Kinetics(filt_t['ads'], wt=filt_t['degree'])
    dyn = {'ads, weighted': obj.Dynamics('P1', xt, filt_t['ads'], weights_t=filt_t['degree']),
           'all, weighted': obj.Dynamics('P1', xt, weights_t=filt_t['degree']),
           'ads': obj.Dynamics('P1', xt, filt_t['ads'])}
    plot({'desorption': (k['time'], k['K']), 'desorption, weighted': (kw['time'], kw['K'])},
         'desorption_kinetics', 'K(t)')
    plot({k_: (d['time'], d['P1']) for k_, d in dyn.items()}, 'P1_chains_adsorption', r'$P_1$(t)')
    save({'kinetics': k, 'kinetics_weighted': kw}, 'desorption_kinetics')
    save(dyn, 'P1_chains_adsorption')

if 'tacf' in ANALYSES:
    print('== torsion autocorrelation of train dihedrals, four filt_options')
    dih_t, filt_t = obj.calc_dihedrals_t(tuple(VECTOR), filters={'conformations': ['train']})
    tacf = {f'train-{fo}': obj.TACF('sin', filt_t['train'], filt_option=fo) for fo in OPTIONS}
    plot({k: (d['time'], d['tacf']) for k, d in tacf.items()}, 'TACF_train', 'TACF(t)')
    save(tacf, 'TACF_train')

if 'filt_options' in ANALYSES:
    print('== chain P1 with the four filt_options')
    vec_t, filt_t = obj.calc_vectors_t(cfg('POLYMER'), filters={'adsorption': (0, 1.0)})
    dyn = {f'chain-{fo}': obj.Dynamics('P1', vec_t, filt_t=filt_t['ads'].copy(), weights_t=filt_t['degree'],
                                       filt_option=fo) for fo in OPTIONS}
    plot({k: (d['time'], d['P1']) for k, d in dyn.items()}, 'P1_chains_filt_options', r'$P_1$(t)')
    save(dyn, 'P1_chains_filt_options')

if 'fs' in ANALYSES:
    print('== self-intermediate scattering function per z layer')
    layers = intervals(cfg('FS_LAYERS', '0.7 1.1'))
    coords_t, filt_t = obj.calc_coords_t(obj.at_ids[obj.polymer_filt], filters={'z': layers})
    fs = {f'{lay}-{fo}': obj.Dynamics('fs', coords_t, filt_t=filt_t[lay], q=cfg('FS_Q', 0.13, float), filt_option=fo)
          for lay in filt_t for fo in OPTIONS}
    plot({k: (d['time'], d['fs']) for k, d in fs.items()}, 'Fs_layers', r'$F_s$(q,t)')
    save(fs, 'Fs_layers')
print('done')
