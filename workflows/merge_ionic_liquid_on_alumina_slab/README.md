# merge_ionic_liquid_on_alumina_slab

## 1. Purpose
Builds a new system from two existing ones: a liquid box (here the ionic liquid
[bmim][Tf2N]) is placed above a slab (here alumina) and both are merged into one GROMACS
system (gro + top + itps), ready for energy minimisation. From Tutorial 1, section 1.1.

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`). Seconds.
- To simulate the result: GROMACS (see `equilibrate_system_with_gromacs_em_npt`).

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh merge_ionic_liquid_on_alumina_slab my_run
cd local_runs/merge_ionic_liquid_on_alumina_slab/my_run
bash run.sh
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `ALU.gro`, `ALU.itp`, `ALU.top` | the slab (alumina, 9 720 atoms) |
| `IL.gro`, `bmim+.itp`, `tf2N-.itp`, `IL.top` | the liquid (40 960 atoms) |

## 5. Steps (`python/run.py`)
1. Read both systems (`mdp.Analysis` + `read_file(gro)`, one frame).
2. Optional periodic replication of both boxes (`multiply_periodic(REPLICATE)`).
3. Centre the liquid in x/y over the slab; put its lowest atom `GAP` nm above the
   highest slab atom; new box height = top of the liquid + `SPACE_ABOVE`.
4. `merge_system` (the liquid's atom types get the suffix `TYPE_SUFFIX`), write
   `output/<NAME>.gro` and `write_topfile` (top + itps).

`TYPE_SUFFIX=w` (default, as in the tutorial code) keeps atom types distinct when both
systems use the same type name (alumina and Tf2N⁻ both have `O`). With an empty suffix
the output is identical to the stored tutorial result `builded_tut_1/merged-0`.

Next: minimise and equilibrate — first press along z so the liquid wets the slab, then
NPT; the GROMACS workflow `equilibrate_system_with_gromacs_em_npt` does this.

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `ALU-IL.gro` | merged coordinates (50 680 atoms with the test data) |
| `ALU-IL.top`, `ALU.itp`, `bmim+.itp`, `tf2N-.itp` | topology and molecule itps |
| `run.log` | printout |

## 7. Using your own system
Set the slab and liquid files, `REPLICATE`, `GAP`, `SPACE_ABOVE`, `TYPE_SUFFIX` and `NAME`
in `config.sh`. The liquid should not be wider than the slab in x/y (a warning is printed).
