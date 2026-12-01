# md_pipeline

Python library and workflows for building, running and analysing molecular dynamics
systems (GROMACS, LAMMPS): reading topologies and trajectories, building new systems
from existing ones, and structural/dynamical analysis (density profiles, segmental and
chain dynamics, adsorption, kinetics, conductivity, ...).

## Install

```bash
git clone https://github.com/NikolasPatsalidis/md_pipeline.git
cd md_pipeline
pip install -e .            # editable: changes in md_pipeline/ apply immediately
# optional extras: pip install -e ".[fit,build,test]"
```

```python
import md_pipeline as mdp
obj = mdp.Analysis('confout.gro', 'topol.itp', fftop='topol.top')
obj.read_file('traj.trr')
```

## Repository layout

| folder | what | in git |
|---|---|---|
| `md_pipeline/` | the library (`import md_pipeline as mdp`) | yes |
| `tools/` | command-line tools (`make_analysis_tool.py`, `make_nanoshape_tool.py`, ...) | yes |
| `workflows/` | ready-to-run workflows, one folder each with a README | yes |
| `tutorials/` | three Jupyter notebooks that teach the library (`bash tutorials/start_tutorials.sh`) | yes (data on the drive) |
| `tests/` | `python -m pytest` | yes |
| `local_runs/` | **where you run workflows**; contents ignored by git | folder + README only |
| `local_files/` | your personal scripts, data and notes; contents ignored by git | folder + README only |

MD data (trajectories, coordinates, topologies, pickles, images) is never committed;
each workflow downloads its test data from the shared drive.

## Run a workflow

```bash
bash workflows/start_run.sh <workflow_name> my_run     # copy to local_runs/ + test data
cd local_runs/<workflow_name>/my_run                    # then follow its README
```

See [workflows/README.md](workflows/README.md) for the list of workflows and
[CONTRIBUTING.md](CONTRIBUTING.md) to add your own.

### Library modules

| module | contents |
|---|---|
| `topology` | `Topology`: GROMACS/LAMMPS readers and writers, merging, filtering |
| `analysis` | `Analysis`, `Analysis_Confined`: structure, dynamics, kinetics, density profiles |
| `supra` | `supraClass`: high-level driver, multiple trajectories |
| `filters` | `Filters`, `Filter_Operations`, `coreFunctions` |
| `builders` | adding atoms, reacting/merging systems, rotations |
| `fitting` | relaxation-time distributions, fit functions |
| `energy_xpcs_plotting` | `.xvg` energies, XPCS readers, plotting |
| `kernels` | numba kernels (distances, minimum image, dynamics) |
| `utilities`, `logs` | `ass` helpers, element data (`maps`), logger |
| `lammpsreader` | LAMMPS trajectory reader |

All names are also available directly as `md_pipeline.<name>`.
