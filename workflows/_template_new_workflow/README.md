# <workflow_name>

<!-- Copy this folder to workflows/<workflow_name>/ and replace every <...>.
     Name: lowercase words joined by _, at most 7 words, starting with a verb,
     e.g. compute_density_profile_around_nanoparticle. Delete these comments. -->

## 1. Purpose
<2–3 lines: what the workflow produces and for which kind of system.
If it comes from a tutorial, say which section.>

## 2. Requirements
- Python with `md_pipeline` (`pip install -e <repo>`) <+ other packages>
- <GROMACS version / LAMMPS / Slurm, if needed>
- <time and memory for the test data>

## 3. Start a run (never run inside `workflows/`)
From the repository root:
```bash
bash workflows/start_run.sh <workflow_name> my_run
cd local_runs/<workflow_name>/my_run
bash run.sh
```
`start_run.sh` copies the workflow to `local_runs/` (ignored by git) and downloads the
test data into `data/`.

## 4. Inputs (in `data/`, names set in `config.sh`)
| file | what |
|---|---|
| `<file>` | <description> |

## 5. Steps
<What run.sh does, step by step. For long GROMACS stages use steps/NN_<name>.sh,
one script per stage, with a table: step | script | what | default | output.>

## 6. Outputs (in `output/`)
| file | content |
|---|---|
| `<file>` | <description> |

## 7. Using your own system
<Which config.sh settings to change; any naming rules for the input files.>
