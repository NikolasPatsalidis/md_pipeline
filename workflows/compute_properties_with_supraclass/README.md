# compute_properties_with_supraclass

## 1. Purpose
Computes properties through `md_pipeline.supraClass`, the high-level driver: it creates the
right analysis object (`Analysis` or `Analysis_Confined`), runs a named property function and
handles several trajectories — consecutive parts are joined in time, replicas are averaged.
Examples: segmental dynamics of a confined polymer per conformation, and residence/joining
dynamics of CO₂ and N₂ in the layers of a PVDF/ionic-liquid membrane. From Tutorial 2,
sections 2.1–2.2.

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`).
- Memory and time grow with the trajectories (the membrane runs are 0.5–0.9 GB each); use a
  cluster node (`sbatch run.sh`), or `MAX_FRAMES` for a test.

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh compute_properties_with_supraclass my_run
cd local_runs/compute_properties_with_supraclass/my_run
bash run.sh                     # or: sbatch run.sh (uncomment the ##SBATCH lines)
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `system1/confout.gro`, `topol_UA_PB30.itp`, `alu_to.itp`, `tnj.trr` | polybutadiene on alumina (example `segmental`) |
| `system5/confout.gro`, `CO2.itp`, `N2.itp`, `bmim+.itp`, `tf2N-.itp`, `PVDF.itp`, `WM.itp` | gas / PVDF / ionic liquid membrane |
| `system5/tnj.trr` | long run (examples `residence`, `multiple`) |
| `system5/tnj0.trr`, `tnj75.trr`, `tnj150.trr` | short replicas (example `multiple`) |

## 5. Steps (`python/run.py`, parts chosen with `EXAMPLES`)
1. `segmental`: `supra = mdp.supraClass(gro, itps, conftype=..., polymer=..., particle=...,
   adsorption_interval=..., reference_point_method=...)` (confined backend), then
   `supra.get_property(trr, 'segmental_dynamics', SEG_VECTOR, {'conformations': [...]},
   SEG_PROP, dynOptions)`.
2. `residence`: `supra = mdp.supraClass(gro, itps)` (bulk backend), then for each molecule
   `supra.get_property(trr, 'residence_dynamics', mol, {'z': GAS_LAYERS})` → per layer
   `-res` (still in the layer), `-nonres` (joined the layer) and `-fraction`.
3. `multiple`: same, with `GAS_MULTI`: `"a+b+c d"` becomes `[{a, b, c}, d]` — a set of
   replicas is averaged (adds `<key>_std` and `<key>(rawlist)`), list items are joined in time.

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `segmental_dynamics.pickle/.png` | {conformation: {'time', 'P1'}} |
| `residence_<mol>.pickle`, `residence_<mol>-res/-nonres/-fraction.png` | layer functions of each gas |
| `multiple_<mol>.pickle` and png | the same from the joined/averaged trajectories |
| `run.log` | printout |

## 7. Using your own system
Set the files, the `SEG_*` settings (confinement, vector, conformations, `dynOptions`), the
gas settings (`GAS_MOLECULES`, `GAS_LAYERS`, `GAS_LAYER_NAMES`, `GAS_MULTI`) and `EXAMPLES` in
`config.sh`. Any supraClass property function can be called the same way
(`get_property(trajf, '<function>', *args)`), e.g. `density_profile`, `segmental_msd`.
