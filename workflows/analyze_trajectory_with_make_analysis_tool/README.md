# analyze_trajectory_with_make_analysis_tool

## 1. Purpose
Runs trajectory analyses from the command line with `tools/make_analysis_tool.py`, without
writing Python: any `supraClass` property (`density_profile`, `segmental_msd`,
`segmental_dynamics`, `residence_dynamics`, ...) on one or several trajectories, then plots
the results. Examples: in-plane MSD of CO₂ per z layer of a PVDF / ionic-liquid membrane
(replicas averaged and joined with the long run), and the mass density profile along z per
molecule type. From Tutorial 2, section 3.

## 2. Requirements
- Python with `md_pipeline`; the repository folder (`MDP_ROOT`, filled in by `start_run.sh`),
  which holds `tools/`.
- Memory and time grow with the trajectories (0.5–0.9 GB each); `MAX_FRAMES` for a test
  (`MAX_FRAMES=50`: under a minute).

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh analyze_trajectory_with_make_analysis_tool my_run
cd local_runs/analyze_trajectory_with_make_analysis_tool/my_run
bash run.sh                     # or: sbatch run.sh (uncomment the ##SBATCH lines)
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `confout.gro`, `CO2.itp`, `N2.itp`, `bmim+.itp`, `tf2N-.itp`, `PVDF.itp`, `WM.itp` | gas / PVDF / ionic liquid membrane |
| `tnj.trr` | long run (no-jump) |
| `tnj0.trr`, `tnj75.trr`, `tnj150.trr`, `tnj225.trr` | short replicas started at 0, 75, 150, 225 ns |

## 5. Steps (`run.sh`)
For each analysis in `ANALYSES`, one tool call, run inside `output/`:
```
python tools/make_analysis_tool.py -p <property> -pargs '<tuple>' -pkwargs '<dict>' \
    -t <gro> -c "[<itps>]" -f "<trajectories>" -rf <result prefix> [-kf 0 MAX_FRAMES] [extra]
```
| analysis | property | arguments |
|---|---|---|
| `msd` | `segmental_msd` | `("CO2",)`, `dict(direction=[1,1,0], filters=dict(z=[...]))`; trajectories `"a+b+c+d e"` → `[{a,b,c,d}, e]`: replicas averaged, then joined with the long run |
| `density` | `density_profile` | `(0.03, 40)` (bin width, range in nm), `dict(option="bymol")`; `-ct zdir -polymer PVDF -particle PVDF` for distances along z |

Then `python/plot_results.py` plots every pickle (dynamics: log–log per population; density:
linear and log).

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `CO2-segmental_msd.pickle/.png` | {'z layer i': {'time', 'MSD'}} |
| `N2-density_profile.pickle/.png` | {'d', 'rho', <molecule>: profile} (g/cm³) |
| `msd.log`, `density.log` | the tool's printout |

## 7. Using your own system
Set `GRO`, `ITPS` and, per analysis, the property, its arguments (`*_ARGS` as a Python tuple,
`*_KWARGS` as a Python dict), the trajectories, extra tool arguments and the result prefix in
`config.sh`. `python tools/make_analysis_tool.py -h` lists all tool options.
