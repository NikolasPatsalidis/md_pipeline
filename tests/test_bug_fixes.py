"""Regression tests for library bugs fixed on 2026-12-01 (no data files needed).

Run from the repository root:  python -m pytest tests
"""
import inspect
import os
import sys
import types

import numpy as np
import pytest

import md_pipeline as mdp


def test_minimum_distance_matches_numpy_no_race():
    """smaller_distance_kernel shared a workspace between threads (wrong results for many points)."""
    rng = np.random.default_rng(0)
    box = np.array([5.0, 6.0, 7.0])
    c1, c2 = rng.random((3000, 3)) * box, rng.random((2000, 3)) * box
    ref = np.sqrt(((c1[:, None, :] - c2[None, :, :]) ** 2).sum(-1)).min(1)
    for _ in range(3):
        assert np.allclose(mdp.Distance_Functions.minimum_distance(c1, c2), ref)


def test_minimum_distance_with_box_uses_minimum_image():
    rng = np.random.default_rng(1)
    box = np.array([5.0, 6.0, 7.0])
    c1, c2 = rng.random((500, 3)) * box, rng.random((400, 3)) * box
    r = c1[:, None, :] - c2[None, :, :]
    r -= box * np.round(r / box)
    ref = np.sqrt((r ** 2).sum(-1)).min(1)
    assert np.allclose(mdp.Distance_Functions.minimum_distance(c1, c2, box), ref)


@pytest.mark.parametrize('method,expected_z', [('origin', [9.5, 0.5]), ('ALU', [-0.5, 0.5])])
def test_reference_displacement(method, expected_z):
    """'origin': wrapped into the box; any other reference: minimum image (independent of unwrapping)."""
    obj = types.SimpleNamespace(reference_point_method=method)
    box = np.array([10.0, 10.0, 10.0])
    coords = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 20.5]])     # e.g. no-jump coordinates outside the box
    r = mdp.Analysis.reference_displacement(obj, coords, np.zeros(3), box)
    assert np.allclose(r[:, 2], expected_z)


def test_spatial_filters_with_and_without_pbc():
    """'z' uses the coordinates as given (no-jump, diffusion), 'z_pbc' the periodic positions."""
    info = {'relative_coords': np.array([[0, 0, 0.5], [0, 0, 9.5]]),        # continuous (unwrapped) positions
            'relative_coords_pbc': np.array([[0, 0, 0.5], [0, 0, -0.5]])}   # nearest image of the reference
    layers = [(0.0, 1.0), (1.0, 100.0)]
    f = mdp.Filter_Operations.calc_filters({'z': layers, 'z_pbc': layers}, info)
    assert f['z_pbc layer 0'].tolist() == [True, True]
    assert f['z layer 0'].tolist() == [True, False]
    assert f['z layer 1'].tolist() == [False, True]


def test_supraclass_passes_memory_demanding_by_keyword():
    """memory_demanding used to land in Analysis' reference_point_method slot."""
    src = inspect.getsource(mdp.supraClass.__init__)
    assert 'memory_demanding=memory_demanding' in src


def _molid_object(mol_names, counts):
    obj = types.SimpleNamespace(mol_names=np.array(mol_names, dtype=object), natoms=len(mol_names),
                                mol_ids=np.ones(len(mol_names), dtype=int), topol_file='x.gro',
                                molecule_map={n: {'at_ids': np.arange(c)} for n, c in counts.items()},
                                find_locGlob=lambda: None)
    return obj


def test_molecule_ids_from_itp_counts():
    """Molecules from itp atom counts, not gro residue numbers (multi-residue chains)."""
    obj = _molid_object(['P'] * 6 + ['W'] * 6 + ['P'] * 3, {'P': 3, 'W': 3})
    mdp.Topology.assign_molecule_ids_from_itps(obj)
    assert obj.mol_ids.tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]


def test_molecule_ids_incomplete_molecule_raises():
    obj = _molid_object(['P'] * 4 + ['W'] * 3, {'P': 3, 'W': 3})
    with pytest.raises(ValueError):
        mdp.Topology.assign_molecule_ids_from_itps(obj)


def test_make_analysis_tool_str2bool():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
    import make_analysis_tool
    assert [make_analysis_tool.str2bool(v) for v in ('True', 'False', 'yes', '0')] == [True, False, True, False]
