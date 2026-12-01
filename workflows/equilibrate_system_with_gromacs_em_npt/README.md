# equilibrate_system_with_gromacs_em_npt

## 1. Purpose
Equilibrates a freshly built system with GROMACS in three stages: energy minimisation,
pressing along z only (the box keeps its x/y size, a high pressure on z pushes a liquid onto
a surface and closes the gap left when building), and NPT. Made for the slab + liquid systems
of `merge_ionic_liquid_on_alumina_slab`; works for any system (`NPT_COUPLING=isotropic` for
bulk). From the equilibration protocol of Tutorial 1 and its mdp templates.

## 2. Requirements
- GROMACS (2021 or newer for the C-rescale barostat; set `BAROSTAT=Berendsen` for older).
- Slurm or similar for the MD stages (hours to days, depending on size).

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh equilibrate_system_with_gromacs_em_npt my_run
cd local_runs/equilibrate_system_with_gromacs_em_npt/my_run
bash   steps/01_em.sh
sbatch steps/02_press_z.sh       # fill in the ##SBATCH lines first; wait for each job
sbatch steps/03_npt.sh
```
Each MD step runs `grompp` once (when `md.tpr` is missing) and then `mdrun -cpi md.cpt`:
submit it again after a wall-time stop and it continues. To redo a step, delete its folder.

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `ALU-IL.gro` | start configuration (the test data: output of `merge_ionic_liquid_on_alumina_slab`) |
| `ALU-IL.top`, `ALU.itp`, `bmim+.itp`, `tf2N-.itp` | topology; the itps it includes must be next to it |

## 5. Steps
| step | script | what it does | default | output |
|---|---|---|---|---|
| 01 | `steps/01_em.sh` | steepest descent | 10 000 steps | `01_em/md.gro` |
| 02 | `steps/02_press_z.sh` | NPT, `PRESS_Z` bar on z only (semi-isotropic coupling, x/y compressibility 0), new velocities | 1 ns, 1000 bar, 413 K | `02_press_z/md.*` |
| 03 | `steps/03_npt.sh` | NPT at `NPT_PRESS`, continuing from 02 (`NPT_NS=-1`: until stopped) | 10 ns, 1 bar, semi-isotropic | `03_npt/md.*` |

The mdp files are rendered from `mdp/*.template` with the settings of `config.sh`
(time step, output frequency, cut-offs, `periodic_molecules`, constraints, `define`,
temperature, barostat). `grompp` gets `-r <start>` so position restraints (e.g. walls, or
nanoshape springs with `DEFINE="-DPOSRES"`) work. Differences from the tutorial templates: z is
the only coupled direction in step 02 (the template also coupled x and y), the default
barostat is C-rescale (Berendsen in the tutorial), `nstcomm` is 100.

## 6. Outputs
`01_em/`, `02_press_z/`, `03_npt/`: each with the rendered `.mdp`, `md.tpr`, `md.gro`,
`md.trr`, `md.edr`, `md.log`, `md.cpt`.

## 7. Using your own system
Put your gro/top/itps in `data/` and set `GRO`, `TOP`, `TEMP`, the pressing (`PRESS_NS`,
`PRESS_Z`) and NPT settings, and `GMX`/`MDRUN_FLAGS` in `config.sh`.
