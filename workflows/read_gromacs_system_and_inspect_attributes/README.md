# read_gromacs_system_and_inspect_attributes

## 1. Purpose
Reads a GROMACS system (gro + itp + top) and a trajectory with `md_pipeline.Analysis` and
prints everything the object holds: topology (bonds, angles, dihedrals, per-type arrays,
per-atom arrays), force field (`obj.ff`) and frames (`obj.timeframes`). The starting point
for every analysis. From Tutorial 0, sections 0.1–0.3.

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`).
- Test data: bulk cis-1,4 polybutadiene, 200 chains × 30 monomers, 24 000 united atoms;
  a few seconds plus the trajectory reading time.

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh read_gromacs_system_and_inspect_attributes my_run
cd local_runs/read_gromacs_system_and_inspect_attributes/my_run
bash run.sh
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `confout.gro` | one frame: atom order and names |
| `topol_UA_PB30.itp` | molecule itp (several: space separated in `ITPS`) |
| `cisPB-UA.top` | topology with the force field (optional, `TOP=` empty skips it) |
| `twh.trr` | trajectory (whole molecules) |

## 5. Steps (`python/run.py`)
1. `mdp.Analysis(GRO, ITPS, fftop=TOP)`.
2. Topology: `natoms`, `nbonds`, ...; `connectivity`, `angles`, `dihedrals`;
   `*_per_type`; `at_types`, `mol_ids`, `mol_names`, `atom_mass`, `atom_charge`;
   `inspect_system`.
3. Force field: `obj.ff.atomtypes`, `bondtypes`, `angletypes`, `dihedraltypes`.
4. Frames: `read_file(TRR)`, `timeframes[i]['time'|'boxsize'|'coords']`, `get_box`,
   `get_coords`; then a gro read into empty `timeframes` gives one frame.

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `run.log` | everything printed |
| `inspect_system.csv` | one row per atom (ids, types, molecule, mass, charge) |
| `frames.csv` | frame, time (ps), box |

## 7. Using your own system
Set `GRO`, `ITPS`, `TOP`, `TRR` in `config.sh`. `MAX_FRAMES` limits the frames read,
`NPRINT` the entries printed.
