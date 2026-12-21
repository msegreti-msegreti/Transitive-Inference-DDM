# Transitive-Inference-DDM

Drift diffusion model (DDM) fitting code associated with the following article:

Segreti, M., Dal Sasso, S., Di Bello, F., Bardella, G., Paul, A., Ramawat, S., Menghini, D., Ferraina, S., Pani, P., & Brunamonti, E. (2026). Decision strategies appear similar across species and development, but differences emerge in the speed-accuracy relationship. *Scientific Reports*. https://doi.org/10.1038/s41598-026-84867-4

## Models

The script implements only the DDM variants reported in the article (Figures 2 and 5). Models are fitted separately for each human participant and each monkey session using trial-level reaction times (RTs), response correctness, and symbolic distance (SD). FE denotes children with fast errors; NFE denotes children without fast errors.

| Model | Drift | Boundary | Fast-guess mixture | Free parameters | Groups |
| --- | --- | --- | --- | ---: | --- |
| Null | Constant | Constant | No | 3 | All |
| SD-dependent drift | Linear in SD | Constant | No | 4 | All |
| SD-dependent drift and collapsing | Linear in SD | Exponentially collapsing | No | 5 | All |
| SD-dependent drift, collapsing, and fast guesses | Linear in SD | Exponentially collapsing | Yes | 8 | Children FE only |

The SD-dependent drift is `intercept + slope * SD`, and the collapsing boundary is `B0 * exp(-t / tau)`. The starting point is fixed at the center, noise is fixed at 1, and non-decision time is estimated. The fast-guess mixture assigns probability `pguess` to an unbiased random response with normally distributed total RT (mean `mu_guess`, standard deviation `sd_guess`), independent of SD. Its time distribution is normalized over the model's discrete time grid. Its subject-specific mean bounds depend on the minimum and 20th percentile of retained RTs, as implemented in the script.

The original model parameter bounds, grid spacing (`dt = dx = 0.01`), maximum duration (2.5 s), IQR rule (1.5 times the IQR), robust likelihood loss and AIC calculation are retained. The model with the lowest AIC is selected for each participant/session. Fast-guess fitting is restricted to the preclassified FE subgroup; the script does not perform FE/NFE classification.

## Requirements

The article reports Python 3.13 and PyDDM. Install the dependencies in a dedicated Python environment, for example:

```bash
python -m venv .venv
```

Activate the environment (Windows: `.venv\\Scripts\\activate`; macOS/Linux: `source .venv/bin/activate`), then run:

```bash
python -m pip install -r requirements.txt
```

Use the same package versions as the original analysis when available. The dependency list does not assert the exact historical package versions, which are not specified in the article. The script records the versions actually used in `run_metadata.json`.

## Data availability and input format

Original trial-level data are not included in this repository. They are available upon reasonable request, as stated in the article. Only authorized data should be used.

The script expects the following directory structure, with Excel files (`.xlsx` or `.xls`) containing test-phase trials:

```text
DATA_FIRST_ARTICLE/
    adults/
        all_subjects_behavioral/
            <participant>.xlsx
    children/
        all_subjects_behavioral/
            fast errors subjects or session/
                <participant>.xlsx
            non fast errors subjects or session/
                <participant>.xlsx
    monkeys/
        monkey1/
            <condition>/
                <session>.xlsx
        monkey2/
            <condition>/
                <session>.xlsx
```

Only folders for the selected group(s) are required. The monkey directories should contain only the sessions/conditions intended for this analysis. Each spreadsheet corresponds to one participant or one monkey session; filenames serve as identifiers. The child spreadsheets must already be separated into FE and NFE groups.

Required columns after renaming:

| Column | Meaning |
| --- | --- |
| `symbolic_distance` | Integer symbolic distance, 1 to 5 |
| `rt` | Reaction time |
| `correct` | 1 for a correct response, 0 for an error |

Legacy spreadsheet headers are supported through `HUMAN_COLUMNS` and `MONKEY_COLUMNS`. For compatibility with the original code, human RT values are assumed to be in seconds, even if a legacy column label contains “ms”. The monkey RT values are assumed to be milliseconds and converted to seconds. For monkey sessions with a minimum SD of zero, the script adds one to the SD values, as in the original loader. Check the actual units and coding before fitting.

## Usage

Run all five groups:

```bash
python complete_ddm_script.py --data-root "path/to/DATA_FIRST_ARTICLE" --group all
```

Run only children with fast errors (useful for an initial check):

```bash
python complete_ddm_script.py --data-root "path/to/DATA_FIRST_ARTICLE" --group children-fe
```

Available groups: `all`, `adults`, `children` (FE and NFE), `children-fe`, `children-nfe`, `monkeys` (both monkeys), `monkey1`, `monkey2`. Use `--jobs 1` for sequential fitting or a different number for parallel fitting (default: 10 workers).

By default, every run creates a new timestamped directory named `ddm_replication_YYYYMMDD_HHMMSS_microseconds` inside the data root, beside the original group folders. To specify another empty directory, use:

```bash
python complete_ddm_script.py --data-root "path/to/DATA_FIRST_ARTICLE" --group children-fe --output-dir "path/to/replication_check"
```

The program refuses an existing nonempty output directory and does not write into the original adult, child or monkey input folders.

## Outputs and replication checks

Each selected group receives its own output subfolder. Outputs include:

- `retained_trial_counts.csv`: number of trials retained after filtering for each participant/session.
- Individual Excel files: estimated parameters and AIC for every fitted model.
- `excels_all_subjects/`: individual AIC comparisons, best-fitting parameters, group-level AIC summaries, and observed/simulated 10-bin conditional accuracy function (CAF) tables.
- `figure/`: observed and simulated RT distributions, accuracy by SD, mean RT by SD, diagnostic CAF figures, and JSON files for recreating the individual figures. The diagnostic plots retain the original six-bin CAF visualization; the separate CAF10 Excel tables use ten observed RT bins and weight the simulated data to the observed SD distribution.
- `run_metadata.json` in the run directory: Python and dependency versions, model settings and selected group.

Stochastic model optimization and simulations may yield small differences between runs, particularly if package versions differ. The diagnostic plots are not the complete publication figure-generation pipeline.

## License and citation

The code is distributed under the MIT license; see the repository's `LICENSE` file. If you use this code in your research, please cite the article above.
