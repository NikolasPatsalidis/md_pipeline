"""
Properties through md_pipeline.supraClass, the high-level driver that builds the right
Analysis object and loops over one or several trajectories (Tutorial 2, sections 2.1-2.2):
  segmental  segmental_dynamics of a confined polymer per conformation (P1, dynOptions)
  residence  residence_dynamics of gas molecules in z layers of a membrane: residence ('-res'),
             joining ('-nonres') and fraction-in-layer ('-fraction') functions
  multiple   the same with several trajectories: consecutive parts are joined in time,
             replicas ("+") are averaged (keys '<key>_std', '<key>(rawlist)' added)
Settings come from config.sh (exported by run.sh). Results: output/<part>_*.pickle/.png.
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
    return [tuple(float(v) for v in x.split()) for x in s.split(',') if x.strip()]


def plot(curves, name, ylabel, smooth=1):
    size = 3.3
    fig, ax = plt.subplots(figsize=(size, 0.8 * size), dpi=300, constrained_layout=True)
    for label, (t, y) in curves.items():
        y = np.asarray(y)[1:]
        if smooth > 1:
            y = mdp.ass.moving_average(y, smooth)
        ax.plot(np.asarray(t)[1:1 + len(y)], y, lw=0.9, label=label)
    ax.set_xscale('log')
    ax.set_xlabel('t (ps)')
    ax.set_ylabel(ylabel)
    ax.minorticks_on()
    ax.tick_params(direction='in', which='both')
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(f'output/{name}.png')
    plt.close(fig)


def layer_label(key, names):
    """'z layer 2-res' -> 'PVDF phase'"""
    for i, n in enumerate(names):
        if f'layer {i}' in key:
            return n
    return key


MAX_FRAMES = cfg('MAX_FRAMES', None, int)
KEEP = (None, MAX_FRAMES)
EXAMPLES = cfg('EXAMPLES', '').split()
os.makedirs('output', exist_ok=True)

if 'segmental' in EXAMPLES:
    print('== segmental dynamics of a confined polymer (supraClass)')
    gro, trr, itps = cfg('SEG_GRO'), cfg('SEG_TRR'), cfg('SEG_ITPS', '').split()
    need(gro, trr, *itps)
    supra = mdp.supraClass(gro, itps, keep_frames=KEEP, conftype=cfg('SEG_CONFTYPE', 'zdir'),
                           polymer=cfg('SEG_POLYMER'), particle=cfg('SEG_PARTICLE'),
                           adsorption_interval=tuple(float(x) for x in cfg('SEG_ADSORPTION_INTERVAL').split()),
                           reference_point_method=cfg('SEG_REFERENCE'))
    print(f'  backend: {type(supra.mdobj).__name__}')
    vec = cfg('SEG_VECTOR', '4')
    vec = int(vec) if vec.isdigit() else vec
    prop = cfg('SEG_PROP', 'P1')
    dyn_options = dict(filt_option=cfg('SEG_FILT_OPTION', 'strict'), block_average=True, every=cfg('SEG_EVERY', 10, int))
    data = supra.get_property(trr, 'segmental_dynamics', vec,
                              dict(conformations=cfg('SEG_CONFORMATIONS', 'train').split()), prop, dyn_options)
    mdp.ass.save_data(data, 'output/segmental_dynamics.pickle')
    plot({k: (d['time'], d[prop]) for k, d in data.items()}, 'segmental_dynamics', prop)
    print(f'  populations: {list(data)} -> output/segmental_dynamics.pickle/.png')

gas_parts = [p for p in ('residence', 'multiple') if p in EXAMPLES]
if gas_parts:
    gro, itps = cfg('GAS_GRO'), cfg('GAS_ITPS', '').split()
    need(gro, *itps)
    supra = mdp.supraClass(gro, itps, keep_frames=KEEP)
    filters = {'z': intervals(cfg('GAS_LAYERS', ''))}
    names = cfg('GAS_LAYER_NAMES', '').split(';')
    for part in gas_parts:
        if part == 'residence':
            trajf = cfg('GAS_TRR')
            need(trajf)
        else:   # "a+b+c d": [{a, b, c}, d] -> replicas averaged, parts joined in time
            groups = [g.split('+') for g in cfg('GAS_MULTI', '').split()]
            need(*[f for g in groups for f in g])
            trajf = [set(g) if len(g) > 1 else g[0] for g in groups]
        print(f'== {part}: residence dynamics in layers, trajectories {trajf}')
        for mol in cfg('GAS_MOLECULES', 'CO2').split():
            data = supra.get_property(trajf, 'residence_dynamics', mol, filters)
            mdp.ass.save_data(data, f'output/{part}_{mol}.pickle')
            for kind, ylabel, smooth in (('-res', 'residence K(t)', 1), ('-nonres', 'joining K(t)', 1),
                                         ('-fraction', 'fraction in layer', 10)):
                curves = {layer_label(k, names): (data['time'], v) for k, v in data.items()
                          if k.endswith(kind)}
                if curves:
                    plot(curves, f'{part}_{mol}{kind}', f'{mol}: {ylabel}', smooth)
            print(f'  {mol}: keys {sorted(data)[:8]}... -> output/{part}_{mol}.pickle and png')
print('done')
