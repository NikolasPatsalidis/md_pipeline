# cut_cylindrical_pore_from_bulk_alumina

## 1. Purpose
Builds a nanopore: a bulk crystal (here α-alumina) is replicated periodically and every atom
within a radius of the z axis is removed, giving a cylindrical pore along z. From Tutorial 1,
section 1.4.2 (filtering by atoms).

Atoms are removed one by one, so the pore wall may end up non-stoichiometric or charged (the
charge and the atoms per type are printed). For stoichiometry-corrected pores, spheres, tubes
and wrapped sheets use `make_nanoshapes_with_nanoshape_tool`.

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`). About 30 s (466 560 atoms before cutting).

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh cut_cylindrical_pore_from_bulk_alumina my_run
cd local_runs/cut_cylindrical_pore_from_bulk_alumina/my_run
bash run.sh
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `ALUbulk.gro`, `ALUbulk.itp`, `ALU.top` | bulk alumina (29 160 atoms) |

## 5. Steps (`python/run.py`)
1. Read the crystal; apply each replication in `REPLICATE` in order (`multiply_periodic`;
   default 1×1×2, then 2×2×2 → 2×2×4 of the bulk box).
2. Distance of every atom from the z axis through the x/y centre of all atoms; atoms closer
   than `RADIUS` are removed (`filter_system`).
3. Write gro, top and itp.

With the test data the result is identical to the tutorial's stored `builded_tut_1/pore-0`.

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `ALU_pore.gro`, `ALU_pore.top`, `ALU.itp` | the pore system (318 900 atoms with the test data) |
| `run.log` | printout, including net charge and atoms per type |

## 7. Using your own system
Set `GRO`, `ITPS`, `TOP`, `REPLICATE` (e.g. `"1 1 1"` or `"0 0 1, 1 1 1"`), `RADIUS` and
`NAME` in `config.sh`.
