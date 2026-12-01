# restart_short_runs_from_long_trajectory

## 1. Purpose
Starts short MD runs with dense output from frames of a long, sparsely saved run. A long run
saved every nanosecond misses the fast dynamics; short runs from frames at 0, 75, 150, … ns,
saved every picosecond, resolve them. Averaged over the replicas and joined with the long run
they give dynamics from ps to µs (see `compute_properties_with_supraclass`, multiple
trajectories). From the helper scripts of the tutorials (`make_short.sh`, `submit_short.sh`),
with the missing `run_short.sh` added.

## 2. Requirements
- GROMACS (`gmx trjconv`, `grompp`, `mdrun`); Slurm or similar for the short runs.

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh restart_short_runs_from_long_trajectory my_run
cd local_runs/restart_short_runs_from_long_trajectory/my_run
bash steps/01_prepare.sh          # one folder per restart time
bash steps/02_submit.sh           # sbatch run_short.sh in each folder
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `tp.tpr` | run input of the long run |
| `traj.trr` | its trajectory (with velocities if the short runs should keep them) |
| `full.top` + its itps | topology |

## 5. Steps
| step | script | what it does | output |
|---|---|---|---|
| 01 | `steps/01_prepare.sh` | for t = `START_NS`, `START_NS+STRIDE_NS`, … < `END_NS`: frame at t (`gmx trjconv -dump t -tu ns`), mdp for `SHORT_NS` ns with output every `NSTXOUT` steps, and a self-contained `run_short.sh` | `sh<t>/start.gro`, `short.mdp`, `run_short.sh` |
| 02 | `steps/02_submit.sh` | `$SUBMIT run_short.sh` in every `sh<t>/` (`SUBMIT=sbatch`, or `bash` to run them here one after the other); `SKIP_FIRST=yes` leaves out `sh<START_NS>` | `sh<t>/md.*` |

`run_short.sh` runs `grompp` once and `mdrun -cpi md.cpt`, so a stopped run continues when
submitted again. `GEN_VEL=no` keeps the velocities of the frame (needs velocities in the trr),
`yes` draws new ones at `TEMP`.

## 6. Outputs
`sh<t>/` per restart time: `start.gro`, `short.mdp`, `run_short.sh`, and after the run
`md.trr`, `md.edr`, `md.log`, `md.gro`, `md.cpt`. Make them no-jump for dynamics
(`gmx trjconv -pbc nojump`).

## 7. Using your own system
Set the long run (`TPR`, `TRR`, `TOP`), the restart times (`START_NS`, `STRIDE_NS`,
`END_NS`, `SKIP_FIRST`), the short-run settings (`SHORT_NS`, `NSTXOUT`, `TEMP`, barostat,
`GEN_VEL`) and `SUBMIT` in `config.sh`.
