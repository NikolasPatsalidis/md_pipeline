# Workflows

Each folder is a self-contained workflow: scripts, settings (`config.sh`), a README, and a
command that downloads its test data. **Workflows are never run here** — they are copied to
`local_runs/` (ignored by git) and run there, so the repository stays clean.

## Run a workflow in 3 commands

From the repository root:

```bash
bash workflows/start_run.sh <workflow_name> my_run      # 1. copy to local_runs/ + download test data
cd local_runs/<workflow_name>/my_run                    # 2. go to the run folder
bash run.sh                                              # 3. run (or the steps in its README)
```

What `start_run.sh` does:

1. copies `workflows/<workflow_name>/` to `local_runs/<workflow_name>/my_run/`
   (run name default: today's date);
2. sets `MDP_ROOT` in the copy's `config.sh` to this repository (only needed if
   `md_pipeline` is not pip-installed);
3. runs `get_test_data.sh` there, which downloads the test data into `data/`
   (the link is in `data_url.txt`; until it is set, put your own files in `data/`).

To run on **your own system**: start a run, put your files in its `data/` folder (or point
`config.sh` to them) and edit `config.sh`. To get newer scripts into an existing run, keeping
its `config.sh`, `data/` and results:
`bash workflows/start_run.sh <workflow_name> my_run --update`.

On a cluster: uncomment the `##SBATCH` lines at the top of the scripts and `sbatch` them.

## Available workflows

**Reading systems** (start here if you are new to md_pipeline)

| workflow | what it does | engine |
|---|---|---|
| [read_gromacs_system_and_inspect_attributes](read_gromacs_system_and_inspect_attributes/) | read gro/itp/top + trajectory; topology, force-field and frame attributes | python |
| [read_confined_polymer_on_alumina_system](read_confined_polymer_on_alumina_system/) | confined system (`Analysis_Confined`): polymer and particle filters | python |

**Building systems**

| workflow | what it does | engine |
|---|---|---|
| [merge_ionic_liquid_on_alumina_slab](merge_ionic_liquid_on_alumina_slab/) | liquid box placed above a slab and merged into one GROMACS system | python |
| [replicate_and_carve_ionic_liquid_droplet](replicate_and_carve_ionic_liquid_droplet/) | periodic replication, merge, spherical liquid droplet on a slab | python |
| [cut_cylindrical_pore_from_bulk_alumina](cut_cylindrical_pore_from_bulk_alumina/) | replicate a bulk crystal and cut a cylindrical pore along z | python |
| [add_position_restrained_walls_to_liquid](add_position_restrained_walls_to_liquid/) | liquid between two position-restrained repulsive walls | python |
| [make_nanoshapes_with_nanoshape_tool](make_nanoshapes_with_nanoshape_tool/) | pores, spheres, tubes, shafts, wrapped sheets from a crystal, stoichiometric, with springs | bash + tool |
| [make_wolf_particle_with_ligand_and_polymer](make_wolf_particle_with_ligand_and_polymer/) | Wulff metal particle + adsorbed polymer layer in a ligand/solvent mixture; fitted or Lorentz–Berthelot metal–molecule interactions | GROMACS + python |

**Running simulations**

| workflow | what it does | engine |
|---|---|---|
| [equilibrate_system_with_gromacs_em_npt](equilibrate_system_with_gromacs_em_npt/) | energy minimisation, pressing along z, NPT; restartable steps | GROMACS |
| [restart_short_runs_from_long_trajectory](restart_short_runs_from_long_trajectory/) | short runs with dense output from frames of a long run (ps-to-µs dynamics) | GROMACS |

**Analysing trajectories**

| workflow | what it does | engine |
|---|---|---|
| [compute_segmental_dynamics_of_bulk_polymer](compute_segmental_dynamics_of_bulk_polymer/) | P1(t) of segments and chains, MSD, z-layer filters in a bulk polymer | python |
| [compute_filtered_dynamics_of_confined_polymer](compute_filtered_dynamics_of_confined_polymer/) | confined polymer: dynamics per conformation/layer/adsorption, kinetics, TACF, Fs | python |
| [compute_properties_with_supraclass](compute_properties_with_supraclass/) | supraClass driver: segmental and residence dynamics, multiple trajectories | python |
| [analyze_trajectory_with_make_analysis_tool](analyze_trajectory_with_make_analysis_tool/) | command-line analyses (MSD per layer, density profiles) without writing python, with plots | bash + tool |
| [analyze_ligand_exchange_on_nanoparticle_surface](analyze_ligand_exchange_on_nanoparticle_surface/) | coverage θ, adsorbed amount Γ and adsorbed molecules per species vs time on a nanoparticle | python |

## Add your own workflow

See [CONTRIBUTING.md](../CONTRIBUTING.md). In short: copy
[_template_new_workflow/](_template_new_workflow/) to `workflows/<your_workflow_name>/`, fill
it in, test it with `start_run.sh`, add a line to the table above, and open a pull request.

## Rules for every workflow folder

- **Name:** lowercase words joined by `_`, at most 7 words, starting with a verb
  (`compute_…`, `make_…`, `analyze_…`).
- **Files:** `README.md` (sections as in the template), `config.sh` (all settings),
  `run.sh` or `steps/NN_*.sh`, `python/` helpers, `get_test_data.sh`, `data_url.txt`.
- **No data in git:** no trajectories, coordinates, topologies, pickles or images
  (`.gitignore` blocks them). Test data goes to the shared drive; its link goes in
  `data_url.txt`.
- **Paths relative to the run folder**, outputs in `output/` (or one folder per step).
- `md_pipeline` is imported as a package (`import md_pipeline as mdp`), never by
  inserting a fixed path into `sys.path`.
