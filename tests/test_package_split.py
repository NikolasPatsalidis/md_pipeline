"""Checks that the md_pipeline package exposes what the former single file md_pipeline.py did.

Run from the repository root:  python -m pytest tests
"""
import itertools
import os

import pytest

import md_pipeline as mdp
from md_pipeline import analysis, energy_xpcs_plotting, kernels

HERE = os.path.dirname(os.path.abspath(__file__))


def public_names_of_old_module():
    with open(os.path.join(HERE, 'public_names.txt')) as f:
        return [line.strip() for line in f if line.strip()]


@pytest.mark.parametrize('name', public_names_of_old_module())
def test_old_public_name_still_available(name):
    """Every class/function/global of md_pipeline.py is reachable as md_pipeline.<name>."""
    assert hasattr(mdp, name)


def test_common_entry_points():
    assert callable(mdp.ass.make_dir)
    assert callable(mdp.CM)
    assert callable(mdp.minimum_image_distance)
    assert hasattr(mdp.lammpsreader, 'LammpsTrajReader')
    assert issubclass(mdp.Analysis_Confined, mdp.Analysis)
    assert issubclass(mdp.Analysis, mdp.Topology)


@pytest.mark.parametrize('module', [analysis, energy_xpcs_plotting])
def test_kernels_visible_to_globals_lookups(module):
    """Analysis and Energetic_Analysis find kernels by name through globals()."""
    missing = [n for n in dir(kernels) if not n.startswith('_') and n not in vars(module)]
    assert not missing


def _resolve_or_original_gap(fn):
    """Call a lookup; a KeyError is accepted only for a name that never existed."""
    try:
        return fn()
    except KeyError as e:
        name = e.args[0]
        assert not hasattr(mdp, name), f'{name} exists in the package but is not visible to the lookup'
        return None


FILT = [None, 'simple', 'strict', 'change', 'const']
WEIGHTS = [None, {}]


@pytest.mark.parametrize('prop,filt,w', list(itertools.product(['P1', 'P2', 'MSD', 'scalar', 'Fs'], FILT, WEIGHTS)))
def test_dynamics_kernel_lookup(prop, filt, w):
    funcs = _resolve_or_original_gap(
        lambda: mdp.Analysis.get_Dynamics_inner_kernel_functions(None, prop, filt, w))
    if funcs is not None:
        assert all(callable(f) for f in funcs)


@pytest.mark.parametrize('prop,filt,w', list(itertools.product(['cos', 'sin'], FILT, WEIGHTS)))
def test_tacf_kernel_lookup(prop, filt, w):
    funcs = _resolve_or_original_gap(
        lambda: mdp.Analysis.get_TACF_inner_kernel_functions(None, prop, filt, w))
    if funcs is not None:
        assert all(callable(f) for f in funcs)


@pytest.mark.parametrize('w', [None, {}])
def test_kinetics_kernel_lookup(w):
    funcs = mdp.Analysis.get_Kinetics_inner_kernel_functions(None, w)
    assert all(callable(f) for f in funcs)
