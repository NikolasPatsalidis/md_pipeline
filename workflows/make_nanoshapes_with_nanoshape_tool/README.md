# make_nanoshapes_with_nanoshape_tool

## 1. Purpose
Cuts nano-objects out of a crystalline material with the command-line tool
`tools/make_nanoshape_tool.py`: cylindrical pores, spheres, tubes, solid shafts and sheets
wrapped into tubes (finite or infinite along z). The surface is made stoichiometric and
charge-neutral, and the atoms can be held by stabilising springs (position restraints) for a
gradual release during equilibration. From Tutorial 1, section 1.5.

## 2. Requirements
- Python with `md_pipeline`; the repository folder (`MDP_ROOT`, filled in by `start_run.sh`),
  which holds `tools/`.
- Seconds to minutes per shape (the large pore `p2`: 169 000 atoms).

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh make_nanoshapes_with_nanoshape_tool my_run
cd local_runs/make_nanoshapes_with_nanoshape_tool/my_run
bash run.sh              # all shapes;  bash run.sh p1 s1  for selected ones
```

## 4. Inputs (in `data/`, names set in `config.sh`)
| set | files | what |
|---|---|---|
| `BULK` | `ALUbulk.gro`, `ALUbulk.itp`, `ALU.top` | bulk α-alumina (pores, spheres, tubes) |
| `SLAB` | `ALU.gro`, `ALU.itp`, `ALU.top` | alumina slab (wrapping into tubes) |

## 5. Steps (`run.sh`)
One call of `make_nanoshape_tool.py` per line of `SHAPES` in `config.sh`
(`<prefix> | <input set> | <tool arguments>`), run inside `output/`:

| prefix | shape | arguments |
|---|---|---|
| `p1` | pore, diameter 6 nm, length 10 nm, surface thickness 0.35 nm | `-s pore -d 6.0 -b 7 7 11 -l 10.0 -sth 0.35` |
| `p2` | larger pore with springs | `-s pore -d 7.0 -b 14 13 12 -l 10.0 -k 10000` |
| `s1` | sphere, diameter 5 nm | `-s sphere -d 5.0 -b 10 10 10 -k 10000` |
| `t1` | tube, inner 5 nm, outer 10 nm | `-s tube -d 5.0 -od 10 -b 12 12 8 -l 5 -k 10000` |
| `t2` | solid shaft (tube with inner diameter 0) | `-s tube -d 0 -od 8 -b 12 12 12 -l 9 -k 10000` |
| `w1` | slab wrapped into a tube | `-s wrap -d 10 -b 15 15 15 -l 10 -k 10000` |
| `w2` | wrapped tube, infinite along z | `-s wrap -d 10 -b 18 18 18 -l 8 -nocut 1 -k 10000` |

`python tools/make_nanoshape_tool.py -h` lists all options (`-stoich`, `-t` types for the
stoichiometry, ...). The stoichiometry correction removes randomly chosen surface atoms, so
repeated runs give the same atom counts and charge but not the same files.

Equilibrate with the springs on, then release them gradually (smaller `-k`, or a `define`
switch in GROMACS), see `equilibrate_system_with_gromacs_em_npt`.

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `<prefix>_<shape>/<prefix>_<shape>.gro`, `.top`, `ALU.itp` | each shape (with `[ position_restraints ]` when `-k` is given) |
| `<prefix>.log` | the tool's printout |

## 7. Using your own system
Define your material sets (`"gro itp top"`) in `config.sh` and list the shapes in `SHAPES`; for
another material set the stoichiometry types with `-t` (default `Alt-Alo:2,O:3`).
