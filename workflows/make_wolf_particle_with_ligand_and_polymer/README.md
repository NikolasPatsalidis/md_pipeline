# make_wolf_particle_with_ligand_and_polymer

## 1. Purpose

Builds and equilibrates a metal (Wulff-shaped Au or Ag) nanoparticle covered by an
adsorbed polymer layer, then puts it in a ligand/solvent mixture for an exchange run.
Defaults: Au, PVP chains (CHARMM-GUI), diethylamine (DEA) and TIP3 water.

```
particle + polymer chains → compress → anneal → equilibrate → keep adsorbed chains
  → NVT → fill with ligand/solvent → NPT (exchange run)
```

The metal–molecule interactions are chosen with `SURFACE_INTERACTIONS` in `config.sh`:

| mode | what | needs |
|---|---|---|
| `fitted` (default) | atom types of polymer, ligand and solvent are split by molecule and chemical environment (element + bonded neighbours); every new type gets its own fitted metal–X Lennard-Jones pair. Captures strong, localised adsorption (e.g. N of DEA on Au). | `data/surface_table.txt` |
| `lb` | CHARMM types unchanged; GROMACS mixes the metal atom type with every other type by Lorentz–Berthelot. Optionally set the metal σ/ε with `METAL_SIGMA`, `METAL_EPSILON`. | nothing extra |

Every MD stage is its own script, because the runs are longer than a scheduler wall
time. A stopped script continues from its checkpoint when you submit it again.

Analyse the exchange run with the workflow
`analyze_ligand_exchange_on_nanoparticle_surface`.

## 2. Start a run (never run inside `workflows/`)

From the repository root:

```bash
bash workflows/start_run.sh make_wolf_particle_with_ligand_and_polymer my_run
cd local_runs/make_wolf_particle_with_ligand_and_polymer/my_run
```

This copies the workflow to `local_runs/` (git ignores it), sets `MDP_ROOT` in
`config.sh`, and downloads the test inputs into `data/` (`get_test_data.sh`).
Without a download link, put your own input files in `data/`:

| file in `data/` (name set in `config.sh`) | what |
|---|---|
| `AUNP.gro`, `AUNP.itp` | the particle. Step 00a writes these, or bring your own: residue/moleculetype `$PARTICLE`, atom type `$NP_ELEMENT` |
| `polymer.gro` | one polymer chain, atoms in the order of the polymer itp |
| `S1P1.itp` | polymer chain topology, CHARMM types (moleculetype `$POLYMER`) |
| `forcefield.itp` | CHARMM forcefield of polymer + solvent, **with the metal atom type** (`Au`/`Ag` line in `[ atomtypes ]`) |
| `TIP3.itp` | solvent topology (with `settles`) |
| `charmm-gui-ligand/` | CHARMM-GUI Ligand Reader & Modeler output of the ligand: `gromacs/DEA.itp`, `gromacs/charmm36.itp`, `dea/dea.prm`, `ligandrm.pdb` |
| `surface_table.txt` | `fitted` mode only: the fitted metal–X table (below) |

**Surface table** (one line per pair, `#` comments allowed):
```
Au/DEA    Au-N_CCH     1.888   12.008      # group  pair  sigma(Å)  epsilon(kcal/mol)
Au/water  Au-O         3.268    0.537
```
- group `<metal>/<moleculetype>`; `TABLE_ALIASES` maps other group names
  (default: `water` → `$SOLVENT`, `PVPm` → `$POLYMER`).
- pair `<metal>-<element>_<bonded elements, sorted>` (`Au-O`: no bonded suffix).
- Every atom of the polymer, ligand and solvent must find its entry, and every entry
  must be used; step 00b stops otherwise and lists the missing ones.

To update the scripts of an existing run (keeps `config.sh`, `data/` and results):
`bash workflows/start_run.sh make_wolf_particle_with_ligand_and_polymer my_run --update`

## 3. Set `config.sh`

- **Particle:** `NP_ELEMENT` (Au/Ag), `NP_DIAMETER` (nm) or `NP_NATOMS` (3101 gives a
  5.2 nm Au particle), `PARTICLE` (name, e.g. AUNP/AGNP).
- **Molecules:** `POLYMER`, `LIGAND`, `SOLVENT` (moleculetype = residue names),
  `SOLVENT_ATOMS`, labels for printouts, bulk densities.
- **Interactions:** `SURFACE_INTERACTIONS` (`fitted`/`lb`), `SURFACE_TABLE`,
  `TABLE_ALIASES`, `METAL_SIGMA`/`METAL_EPSILON` (lb).
- **System:** `NPOLYMER` (chains), `BOX0`, `DCRITS` (adsorption cutoffs, one system per
  value), `BOX_FINAL`, `W_LIGAND` (ligand weight fraction of the ligand/solvent mixture).
- **Stages:** temperature, pressure and duration of every stage.
- **Software:** `GMX`, `MDRUN_FLAGS`, `MDP_ROOT`.

## 4. Steps

Run every step from the run folder. Each script starts with commented `##SBATCH` lines
and `module load` / `source venv` lines: fill them in for your cluster (remove one `#`
to activate an `#SBATCH` line), then `sbatch steps/<script>`, or `bash` for short ones.

| step | script | what it does | default | output |
|---|---|---|---|---|
| 00a | `steps/00a_particle.sh` | Wulff particle by diameter or atom count (skip if you bring your own) | seconds, python + ase | `data/$PARTICLE.gro/.itp` |
| 00b | `steps/00b_forcefield.sh` | force field (below) | minutes, python | `ff/` |
| 01 | `steps/01_build.sh` | particle in the middle of a `BOX0` box, `NPOLYMER` chains with `gmx insert-molecules`, energy minimisation | short | `01_build/md.gro` |
| 02 | `steps/02_compress.sh` | NPT compression | 550 K, 1000 bar, 50 ns | `02_compress/md.*` |
| 03 | `steps/03_anneal.sh` | NPT annealing; the ramp starts at the end time of 02 | 550 → 300 K in 20 ns, 1 bar | `03_anneal/md.*` |
| 04 | `steps/04_equil.sh` | NPT equilibration | 300 K, 1 bar, 30 ns | `04_equil/md.*` |
| 05 | `steps/05_select.sh` | keeps the adsorbed chains per `dcrit`, makes molecules whole, centres in a `BOX_FINAL` box | minutes, python | `ads_<dcrit>/start.gro` |
| 06 | `steps/06_nvt.sh <dcrit>` | NVT in the fixed box | 300 K, 10 ns | `ads_<dcrit>/06_nvt/md.*` |
| 07 | `steps/07_fill.sh <dcrit>` | centres, adds the ligand (`insert-molecules`) and solvent (`solvate`), energy minimisation | short | `ads_<dcrit>/07_fill/md.gro` |
| 08 | `steps/08_npt.sh <dcrit>` | NPT of the filled system (the exchange run) | 300 K, 1 bar, until stopped | `ads_<dcrit>/08_npt/md.*` |
| 09 | `steps/09_methods.sh` | methods paragraph (below) | seconds | `METHODS.md` |

Example for two cutoffs:
```bash
bash   steps/00a_particle.sh
bash   steps/00b_forcefield.sh
sbatch steps/01_build.sh          # wait for each job to finish before the next
sbatch steps/02_compress.sh       # submit again if it hits the wall time
sbatch steps/03_anneal.sh
sbatch steps/04_equil.sh
bash   steps/05_select.sh
sbatch steps/06_nvt.sh 0.5 ;  sbatch steps/06_nvt.sh 1.0
sbatch steps/07_fill.sh 0.5 ; sbatch steps/07_fill.sh 1.0
sbatch steps/08_npt.sh 0.5 ;  sbatch steps/08_npt.sh 1.0
```
Jobs can be chained with `sbatch --dependency=afterok:<jobid> ...`.

**Continuation:** each MD step runs `grompp` once (when `md.tpr` is missing) and then
`mdrun -cpi md.cpt`; submitting it again continues. To redo a step, delete its folder.

### Step 00a (the particle)
`python/build_particle.py`: ASE `wulff_construction` (fcc) and a gro/itp writer.
- Au: a = 4.078 Å, facets {111}, {100}, {110}, {210}, surface energies 1.00 / 1.23 / 1.29 / 1.33.
- Ag: a = 4.060 Å, facets {111}, {100}, {110}, surface energies 1.16 / 1.18 / 1.33.
- Diameter = 2 × the largest distance from the centre. With `NP_DIAMETER`, the atom
  counts around the fcc-density estimate are scanned and the closest particle is kept
  (Wulff particles come in closed shells).
- Non-bonded model: one residue, atom type = element, charge 0.

### Step 00b (the force field)
1. **Residue names** of the polymer itp/gro set to `$POLYMER`, so residue numbers can
   follow molecules.
2. **Merge** (`python/merge_ff.py`): polymer/solvent forcefield + the ligand's
   CHARMM-GUI `charmm36.itp`. Shared entries must be identical, otherwise it stops.
3. **Ligand torsions** (`python/fix_dihedrals_from_prm.py`): CHARMM-GUI writes every
   definition of a torsion it read; CHARMM keeps the last one (the ligand `.prm`),
   GROMACS would add them up. The ligand torsions are set to the `.prm` values.
4. `fitted` only — **surface atom types**
   (`surface_ff/match_atom_types_for_surface_interactions.py` + `grotop.py`): splits
   the CHARMM types by molecule and element + bonded neighbours, writes the metal–X
   `[ nonbond_params ]` from the table (Å → nm, kcal/mol → kJ/mol), copies bonded and
   pair types to the new types. **Checks** (`python/verify_ff.py`): every new type has
   its table pair; molecules keep atoms, charges, masses and bonded terms; every bonded
   term finds the same parameters as before; no torsion defined twice.
5. `lb` only: sets the metal σ/ε if given, reports the combination rule and any
   `[ nonbond_params ]` metal pairs (those override mixing).
6. **Output** `ff/`: `forcefield.itp`, `$POLYMER.itp`, `$LIGAND.itp`, `$SOLVENT.itp`,
   `particle.itp`, templates `polymer.gro`, `ligand.gro`, `particle.gro` (atom names
   and order checked against the itps).

### Step 09 (methods paragraph)
`METHODS.md`: one paragraph for a methods section, no references. Settings from
`config.sh` (including the interaction mode); results from the run folder where they
exist (particle atoms and diameter, chain length, chains kept, molecules inserted, NPT
time). Unknown values are written as `$X$`, so it can be run at any point.

## 5. Notes

- **Distances:** steps 05 and 07 use md_pipeline with minimum-image atom–atom
  distances and a PBC-aware particle centre of mass. Chains are made whole along their
  bonds next to the particle; checks without PBC: longest bond, chain–particle
  distance, atoms inside the box.
- **Composition** (step 07): ligand and solvent counts fill the free volume
  (box − particle − polymer) with an ideal mixture of the bulk densities in
  `config.sh`. `insert-molecules` may place fewer ligands than requested; the step
  prints the number inserted, and the topology always follows the actual `.gro`.
- **Solvent:** `gmx solvate` uses `spc216.gro` (3-site water); its atoms are renamed to
  `SOLVENT_ATOMS`, so `SOLVENT` must be a 3-site water model.
- **Python:** numpy, numba, scipy, pandas, matplotlib, pytrr, coloredlogs (md_pipeline),
  plus ase for step 00a.
