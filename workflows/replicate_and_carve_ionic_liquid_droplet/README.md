# replicate_and_carve_ionic_liquid_droplet

## 1. Purpose
Builds a liquid droplet on a slab for wetting studies: slab and liquid are replicated
periodically in x/y, the liquid is placed above the slab and merged, then a spherical
droplet is carved out of the liquid (whole molecules only). From Tutorial 1, sections 1.3
and 1.4.1.

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`). About 1–2 minutes (200 000 atoms
  after replication).

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh replicate_and_carve_ionic_liquid_droplet my_run
cd local_runs/replicate_and_carve_ionic_liquid_droplet/my_run
bash run.sh
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `ALU.gro`, `ALU.itp`, `ALU.top` | the slab (alumina) |
| `IL.gro`, `bmim+.itp`, `tf2N-.itp`, `IL.top` | the liquid ([bmim][Tf2N]) |

## 5. Steps (`python/run.py`)
1. Read both systems; `multiply_periodic(REPLICATE)` on both (default 2×2 in x/y).
2. Place the liquid above the slab (centred in x/y, `GAP` above, `SPACE_ABOVE` on top),
   `merge_system`, write the replicated system.
3. Droplet: liquid centre = mean position of the liquid atoms; every liquid molecule with an
   atom farther than `RADIUS` is removed (`filter_system`); the slab is kept.

Compared with the tutorial notebook, step 3 keeps the slab: the notebook applied the
distance criterion to all atoms, so it also removed the alumina (its stored result
`merged-2` holds only the liquid). The liquid atoms of the droplet are identical to the
notebook's; with `TYPE_SUFFIX=` empty, the replicated system is identical to its
`merged-1`.

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `ALU-IL_replicated.gro/.top` | slab + liquid after replication (202 720 atoms with the test data) |
| `ALU-IL_droplet.gro/.top` | slab + droplet (76 845 atoms) |
| `ALU.itp`, `bmim+.itp`, `tf2N-.itp` | molecule itps |
| `run.log` | printout |

The droplet is not at equilibrium: minimise and equilibrate it with GROMACS
(`equilibrate_system_with_gromacs_em_npt`, without the z-pressing step, NVT for wetting).

## 7. Using your own system
Set the slab/liquid files, `SLAB_MOLECULE` (molecule name of the slab), `REPLICATE`, `GAP`,
`SPACE_ABOVE`, `RADIUS`, `TYPE_SUFFIX` and `NAME` in `config.sh`.
