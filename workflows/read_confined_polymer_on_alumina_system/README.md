# read_confined_polymer_on_alumina_system

## 1. Purpose
Reads a confined system — a polymer next to a particle or surface — with
`md_pipeline.Analysis_Confined` and shows what it adds to `Analysis`: the confinement type,
and the boolean atom filters `polymer_filt` and `particle_filt` used by every confined
analysis (density profiles, adsorption, conformations). From Tutorial 0, section 0.4.

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`).
- Test data: 200 cis-1,4 polybutadiene 30-mers (24 000 united atoms) on an alumina slab
  (9 730 atoms); seconds plus trajectory reading.

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh read_confined_polymer_on_alumina_system my_run
cd local_runs/read_confined_polymer_on_alumina_system/my_run
bash run.sh
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `confout.gro` | one frame |
| `topol_UA_PB30.itp`, `alu_to.itp` | polymer and alumina itps (polymer first) |
| `twh.trr` | trajectory |

## 5. Steps (`python/run.py`)
1. `mdp.Analysis_Confined(GRO, ITPS, conftype=CONFTYPE, particle=PARTICLE, polymer=POLYMER)`,
   `read_file(TRR)`.
2. Topology sizes and atom types.
3. `polymer_filt`, `particle_filt`: counts, checks, coordinates of each group in frame 0.
4. `inspect_system`; the (empty) force-field dictionaries — no `.top` is needed for analysis.

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `run.log` | everything printed |
| `inspect_system.csv` | one row per atom |
| `polymer_coords_frame0.csv`, `particle_coords_frame0.csv` | x, y, z of each group in frame 0 |

## 7. Using your own system
Set `GRO`, `ITPS` (polymer first, particle last), `TRR`, and `CONFTYPE`, `PARTICLE`,
`POLYMER` (molecule names as in the itps) in `config.sh`.
