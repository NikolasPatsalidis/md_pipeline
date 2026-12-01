# compute_filtered_dynamics_of_confined_polymer

## 1. Purpose
Dynamics of a polymer next to a surface, resolved by md_pipeline's population filters: by
conformation (train, tail, loop, bridge, free), distance layer, bond distance to adsorbed
segments, and chain adsorption. It covers orientational relaxation P1(t), centre-of-mass MSD,
desorption kinetics, torsion autocorrelation (TACF) and the self-intermediate scattering
function Fs(q,t), and shows the four `filt_option` modes for populations that change over
time. From Tutorial 2, section 1.2 (confined system, adsorption filter) and 1.3 (dynOptions).

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`).
- Time: minutes per curve for 1000 frames of 34 000 atoms, about 50 curves in all; run it on
  a cluster node (`sbatch run.sh`), or select fewer `ANALYSES` / set `MAX_FRAMES` for a test.

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh compute_filtered_dynamics_of_confined_polymer my_run
cd local_runs/compute_filtered_dynamics_of_confined_polymer/my_run
bash run.sh                     # or: sbatch run.sh (uncomment the ##SBATCH lines)
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `confout.gro` | cis-1,4 polybutadiene (24 000 united atoms) on an alumina slab (9 730 atoms) |
| `topol_UA_PB30.itp`, `alu_to.itp`, `cisPB_ALU.top` | polymer and alumina topology |
| `tnj.trr` | no-jump trajectory (`gmx trjconv -pbc nojump`) |

## 5. Steps (`python/run.py`, parts chosen with `ANALYSES`)
The system is read with `mdp.Analysis_Confined(..., conftype, polymer, particle,
adsorption_interval, reference_point_method)`. Every filtered calculation returns, per
population and frame, a boolean array saying which entities belong to it; `Dynamics`,
`TACF` and `Kinetics` then average over each population.

| part | calls | output |
|---|---|---|
| `conformations` | `calc_vectors_t(VECTOR, filters={'conformations', 'z'})`, `Dynamics('P1', filt_t=)` | `P1_conformations_layers` |
| `msd` | `calc_segCM_t(MSD_SEGMENT, filters={conformations, z, bonds_to_non_train, bonds_to_train})`, `Dynamics('MSD')` | `MSD_filters` |
| `adsorption` | `calc_vectors_t(POLYMER, filters={'adsorption'})` → `'ads'`, `'degree'`; `Kinetics` (plain/weighted); `Dynamics('P1')` with filter and/or weights | `desorption_kinetics`, `P1_chains_adsorption` |
| `tacf` | `calc_dihedrals_t(VECTOR, filters={'conformations': ['train']})`, `TACF('sin', filt_option=...)` | `TACF_train` |
| `filt_options` | chain P1 with `filt_option` = simple, strict, const, change | `P1_chains_filt_options` |
| `fs` | `calc_coords_t(polymer atoms, filters={'z'})`, `Dynamics('fs', q=FS_Q, filt_option=...)` | `Fs_layers` |

**Layers with or without periodic boundaries.** The correlated data (vectors, coordinates,
centres of mass) are always taken as given — pass a no-jump trajectory for diffusion (MSD, Fs).
Only the population membership depends on the filter: `x`, `y`, `z`, `space` use the coordinates
exactly as given (position minus reference, no periodic boundaries): with no-jump coordinates an
entity keeps the layer of its continuous trajectory. `x_pbc`, `y_pbc`, `z_pbc`, `space_pbc` place
each entity where it is in the box (nearest periodic image of the reference; wrapped into the box
for reference `origin`), so a segment next to the periodic image of the surface counts as close to
it. Use them as `filters={'z_pbc': [(0.7, 1.1), ...]}`; populations are named `'z_pbc layer i'`.

`filt_option`: how an entity that leaves its population is counted — `simple` (population
at the time origin), `strict` (only while it stays in), `const`/`change` (only entities
whose membership stays the same / changes between origin and t).

## 6. Outputs (`output/`)
One `<name>.pickle` ({population: {'time', property}}) and `<name>.png` per row of the table
above, plus `run.log`.

## 7. Using your own system
Set the files, the confinement (`CONFTYPE`, `POLYMER`, `PARTICLE`, `REFERENCE`,
`ADSORPTION_INTERVAL`), `ANALYSES`, and the filter settings (`VECTOR`, `CONFORMATIONS`,
`Z_LAYERS`, `MSD_SEGMENT`, `ADSORPTION_LAYERS`, `FS_Q`, `FS_LAYERS`) in `config.sh`.
