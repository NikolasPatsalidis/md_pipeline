# add_position_restrained_walls_to_liquid

## 1. Purpose
Confines a liquid between two flat walls: the box is made taller, the liquid is centred in
z, and two planes of wall atoms (periodic x/y grids) are added. The wall atoms have their own
atom type with weak, mostly repulsive Lennard-Jones parameters and strong position
restraints, so they stay in place. From Tutorial 1, section 1.6.

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`). Seconds.
- To simulate: GROMACS with `-r <gro>` in `grompp` (reference positions for the restraints).

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh add_position_restrained_walls_to_liquid my_run
cd local_runs/add_position_restrained_walls_to_liquid/my_run
bash run.sh
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `IL.gro`, `bmim+.itp`, `tf2N-.itp`, `IL.top` | the liquid ([bmim][Tf2N], 40 960 atoms) |

## 5. Steps (`python/run.py`)
1. Read the liquid; box height `BOX_Z`; liquid centred in z (a warning is printed if
   liquid atoms lie beyond the walls).
2. Wall atoms: grids with spacing ≈ `SPACING` (adjusted to be periodic in x/y) at every z in
   `WALL_Z`, as an `mdp.Topology` with atom type `WALL_TYPE` (mass, σ, ε from `config.sh`)
   and position restraints `WALL_K` (`ff.posres`).
3. `merge_system`, write gro + top + itps.

With the test data the result is identical to the tutorial's stored
`builded_tut_1/wall_system`.

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `wall_system.gro` | liquid + walls (41 410 atoms with the test data) |
| `wall_system.top`, `bmim+.itp`, `tf2N-.itp` | topology and liquid itps |
| `WM.itp` | the walls with `[ position_restraints ]` |
| `run.log` | printout |

## 7. Using your own system
Set `GRO`, `ITPS`, `TOP`, the box height `BOX_Z`, the wall heights `WALL_Z`, the spacing and
the wall atom parameters (`WALL_*`) and `NAME` in `config.sh`.
