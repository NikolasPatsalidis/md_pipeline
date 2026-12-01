# compute_segmental_dynamics_of_bulk_polymer

## 1. Purpose
Segmental and chain dynamics of a bulk polymer from an MD trajectory:
- orientational relaxation P1(t) = ⟨u(0)·u(t)⟩ of backbone segments of increasing length
  (1–4, 1–8, … bonds apart) and of the end-to-end vector;
- mean-squared displacement MSD(t) of segment and chain centres of mass;
- P1(t) resolved in z layers, as an example of md_pipeline's time-dependent population
  filters.

From Tutorial 2, sections 1.1–1.2 (bulk part).

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`).
- Time: about 2 min per curve for 1000 frames of 24 000 atoms (14 curves); `MAX_FRAMES=100`
  runs the whole workflow in about 5 min (numba compilation included).

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh compute_segmental_dynamics_of_bulk_polymer my_run
cd local_runs/compute_segmental_dynamics_of_bulk_polymer/my_run
bash run.sh                     # or: sbatch run.sh (uncomment the ##SBATCH lines)
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `confout.gro`, `topol_UA_PB30.itp`, `cisPB-UA.top` | bulk cis-1,4 polybutadiene, 200 × 30-mers (united atom) |
| `twh.trr` | trajectory with whole molecules (`gmx trjconv -pbc whole`) — orientations |
| `tnj.trr` | no-jump trajectory (`gmx trjconv -pbc nojump`) — displacements |

## 5. Steps (`python/run.py`)
1. **P1 of segments** (`TRR_WHOLE`): for every selector in `P1_SEGMENTS`,
   `xt, _ = obj.calc_vectors_t(sel)` then `obj.Dynamics('P1', xt)`.
   Selector `n`: vector between backbone atoms n−1 bonds apart; molecule name: end-to-end
   vector.
2. **MSD of centres of mass** (`TRR_NOJUMP`): for every selector in `MSD_SEGMENTS`,
   `obj.calc_segCM_t(sel)` then `obj.Dynamics('MSD', xt)`; `'PB 10'` = 1–10 segments of
   molecule PB only, `PB` = whole chains.
3. **P1 per z layer**: `obj.calc_vectors_t(LAYER_VECTOR, filters={'z': Z_LAYERS})` returns,
   for each layer, which vectors are in it at every frame; `Dynamics('P1', vec_t, filt_t=...)`
   averages each population. In the bulk all layers relax alike (statistical differences only).

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `P1_segments.pickle/.png` | {label: {'time', 'P1'}} per segment length and chain |
| `MSD_segments.pickle/.png` | {label: {'time', 'MSD'}} (nm²) |
| `P1_z_layers.pickle/.png` | {'z layer i': {'time', 'P1'}} |
| `run.log` | printout |

Read a pickle with `md_pipeline.ass.read_pickle(path)` or `pickle.load`.

## 7. Using your own system
Set the files, `MAX_FRAMES`, and the selectors `P1_SEGMENTS`, `MSD_SEGMENTS` (entries separated
by `;`), `LAYER_VECTOR` (bond-type sequence) and `Z_LAYERS` (`"z0 z1, z1 z2, ..."` in nm) in
`config.sh`.
