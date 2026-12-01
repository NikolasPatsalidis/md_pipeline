# analyze_ligand_exchange_on_nanoparticle_surface

## 1. Purpose
Follows the exchange of adsorbed species (e.g. a polymer such as PVP replaced by a ligand such
as DEA in water) on a nanoparticle along an MD trajectory. For every saved frame it computes,
per molecule type:

| quantity | definition |
|---|---|
| coverage θ_i | mass of the atoms of *i* within `DADS` of any particle atom / total such mass |
| adsorbed amount Γ_i (mg/m²) | full mass of the molecules of *i* with ≥ 1 atom within `DADS`, per particle surface `A` |
| adsorbed molecules N_i | number of those molecules |

`A` is the convex hull of the particle atoms expanded outward by the atomic radius
(`python/estimate_np_area.py`). Distances use the minimum image, so wrapped, whole or
no-jump trajectories give the same result.

Output: a pickle with all data and a two-panel figure (θ_i(t) on top, Γ_i(t) with the
adsorbed mass on the right axis below).

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`), numpy, scipy, matplotlib.
- Linux/cluster or Git Bash on Windows. No GROMACS needed.
- Time: the trajectory is streamed frame by frame, so memory stays low; ~1000 frames of a
  ~100k-atom system take tens of minutes.

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh analyze_ligand_exchange_on_nanoparticle_surface my_run
cd local_runs/analyze_ligand_exchange_on_nanoparticle_surface/my_run
bash run.sh
```
Manual alternative (same result):
```bash
mkdir -p local_runs/analyze_ligand_exchange_on_nanoparticle_surface
cp -r workflows/analyze_ligand_exchange_on_nanoparticle_surface \
      local_runs/analyze_ligand_exchange_on_nanoparticle_surface/my_run
cd local_runs/analyze_ligand_exchange_on_nanoparticle_surface/my_run
bash get_test_data.sh          # test data -> data/
bash run.sh
```
On a cluster: uncomment the `##SBATCH` lines in `run.sh` and `sbatch run.sh`.

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `em.gro` | start configuration of the trajectory (same atoms and order) |
| `npt.trr` | trajectory |
| `P1_AL.itp`, `DEA_AL.itp`, `TIP3_AL.itp` | itps of the adsorbing molecules |
| `AUNP.itp` | itp of the particle — **must be the last in `ITPS`** |

Residue names in the gro must equal the moleculetype names of the itps (GROMACS default when
the gro comes from `grompp`/`mdrun` with those itps). Multi-residue molecules are handled: the
gro is renumbered to one residue number per molecule (`output/<gro>_molnum.gro`).

## 5. Steps (`run.sh`)
1. **Area** — `estimate_np_area.py` on the particle in `GRO` (skipped if `AREA` is set).
2. **Adsorbed masses** — `compute_exchange.py` streams `TRR` and calls
   `md_pipeline.Analysis.calc_adsorbed_mass_t(SURFACE, DADS)`.
3. **Plot** — `plot_exchange.py`; `bash run.sh plot` repeats only this step
   (e.g. after changing `SPECIES` or `SMOOTH`).

## 6. Outputs (`output/`)
| file | content |
|---|---|
| `exchange_dads<DADS>.pickle` | dict: `atoms`, `molecules`, `nmolecules`, `gamma_atoms`, `gamma_molecules` → {moleculetype: {time_ps: value}}; `info` (inputs, area, masses, units) |
| `exchange_dads<DADS>.png` | the figure |
| `<gro>_molnum.gro` | gro with one residue number per molecule |

Read the pickle with `md_pipeline.ass.read_pickle` or `pickle.load`.

## 7. Using your own system
Edit `config.sh` in your run folder: `GRO`, `TRR`, `ITPS` (particle last), `SURFACE`
(particle moleculetype), `ATOM_RADIUS` (metal radius: Au 0.1442 nm, Ag 0.1445 nm),
`DADS`, and `SPECIES` (order and legend labels, e.g. `S1P1=PVP,DEA=DEA,TIP3=water`).
