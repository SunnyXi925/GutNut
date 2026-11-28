# GutNut

Code repository for **A microbiome-informed Bayesian adaptation framework for personalized nutrient profiling**.

## Overview

**GutNut** (Gut Microbiome-informed Nutrient Profiling System) is a hierarchical Bayesian adaptation framework that connects population-level nutritional standards with individual postprandial glycaemic responses. It decouples expressive population modelling from low-dimensional personal calibration:

- **Fixed nonlinear shared predictor ($g_\theta$)**: captures population-level relationships across meal nutrient composition, host phenotypes, and meal context using histogram-based gradient boosting and remains frozen during personal onboarding.
- **Two-level microbiome grounding**:
  1. **Structural coordinate space**: restricts composition-dependent personal adaptation to a baseline offset ($\hat{\beta}_{i0}$) and two microbiota-accessible nutrient channels—microbiota-accessible carbohydrate-related (**MAC**, parameterized by total dietary fibre, $u_{\mathrm{MAC}} = 5\text{ g}$) and lipid-related (**LIPID**, parameterized by total fat, $u_{\mathrm{LIPID}} = 20\text{ g}$)—entering via a bounded Michaelis–Menten-like saturating transformation $\phi_k(x) = x / (u_k + x)$. Channel definitions are grounded in microbiome–nutrient metabolism associations (short-chain fatty acid fermentation and secondary bile-acid/TMAO pathways) and audited across two blinded rounds by six independent clinical and nutrition experts.
  2. **Cold-start empirical Bayes prior ($\mathcal{N}(\mu_i, \Sigma_i)$)**: initializes personal parameters from biological similarity across training participants and updates them in closed form via conjugate linear-Gaussian inference from few-shot calibration meals.

Because personal adjustments live on nutrient coordinates shared across all foods, profiles calibrated from as few as three meals generalize to unseen food compositions and scale across a 1,226-food library (FNDDS 2017–18) without retraining the shared predictor.

This repository contains the core modelling, validation, and plotting code required to reproduce the reported analyses. Raw study data, trained model binaries, manuscript text, and generated outputs are excluded.

## Key Methodological Components

- **Few-shot calibration and cross-cohort transport** (`validation/reproduce_headline.py`, `validation/decomposition.py`, `validation/external_replication.py`): evaluates out-of-fold postprandial two-hour glucose iAUC prediction across free-living (CGMacros, $n = 44$, 1,122 meals) and standardized-meal (PREDICT 1 UK, $n = 998$, 6,981 responses) cohorts, as well as locked zero-retraining transport to an independent external cohort (PREDICT 1 US, $n = 100$).
- **Correlated shrinkage geometry** (`validation/fair_baselines.py`, `baselines.py`): compares nine personal adaptation rules on identical shared-predictor residuals, calibration histories, design matrices, and residual variance, isolating correlated three-coordinate shrinkage as the driver of few-shot accuracy over unregularized least squares and isotropic shrinkage.
- **Prospective experimental design** (`validation/calibration_design.py`, `design.py`): evaluates eight composition-only pre-meal selection rules (two convenience protocols and six composition-based design criteria) against a retrospective oracle to eliminate ill-conditioned calibration histories before glucose measurement.
- **Prior-arm equivalence and exchangeability negative controls** (`validation/arm_contrasts.py`, `validation/permutation_control.py`, `validation/permutation_nulls.py`, `arms.py`): benchmarks strictly non-overlapping prior arms (unconditional population, host-only, microbiome-only, and combined host–microbiome) and tests microbiome-to-participant correspondence across five exchangeability null structures.
- **Uncertainty calibration, identifiability, and food-library profiling** (`validation/uncertainty_calibration.py`, `validation/identifiability_simulation.py`, `validation/food_scores.py`): evaluates empirical posterior predictive coverage, factorial synthetic identifiability simulations, within-participant response-ordering concordance against Food Compass 2.0, and 1,226-food atlas projections.
- **Uniform statistical inference** (`stats.py`): implements grouped participant/family bootstrap confidence intervals, exact two-sided binomial sign tests under a unified numerical tie tolerance (`COMPARISON_TOLERANCE = 1e-10`, verified across `1e-12`, `1e-10`, and `1e-8`), Monte Carlo permutation tests, and Holm step-down multiplicity adjustment.

## Repository Structure

```text
env.py               Input path resolution, cohort loading, and SHA-256 input manifests
stats.py             Grouped bootstrap CIs, exact binomial sign tests, and permutation inference
protocols.py         Common-query, deployment, and randomized calibration protocols
arms.py              Non-overlapping empirical Bayes prior-conditioning arms
runner.py            Closed-form conjugate posterior updates and matched coordinate ablations
baselines.py         Nine adaptation rules under a fixed nonlinear shared predictor
design.py            Prospective composition-only calibration-meal selection criteria
model/               Core model modules (masked_operator, conditional_adapter, functional_operator, masks)
validation/          Standalone analysis scripts reproducing each reported benchmark
figures/             R scripts for rendering main and supplementary figures
requirements.txt     Pinned Python package versions
```

## Installation

Python 3.11 is recommended with the pinned dependencies in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Figure rendering requires R with `ggplot2`, `patchwork`, `ggbeeswarm`, and `RColorBrewer`.

## Input Data and Environment Variables

No local or machine-specific paths are hardcoded. Configure the input directories via environment variables before running the validation scripts (each script validates required files upfront and reports any missing inputs):

| Environment Variable | Expected Files | Default |
|---|---|---|
| `GUTNUT_COHORT_DATA` | `cgmacros_functional.parquet`, `predict.parquet` | `GUTNUT_SOURCE_DATA` |
| `GUTNUT_SOURCE_DATA` | `module_predictions.csv`, `CG_future_predictions.csv`, `microbial_history_predictions.csv`, `microbial_history_coefficients.csv` | `./source_data` |
| `GUTNUT_FOOD_LIBRARY` | `metadata.parquet`, `food_exposures.parquet` | `./food_library` |
| `GUTNUT_MODEL_ROOT` | Core modules (`masked_operator.py`, `conditional_adapter.py`, `functional_operator.py`, `masks.py`) | `./model` |

**Data access**: All analysed human-participant datasets are previously published. The free-living CGMacros dataset is publicly available via PhysioNet; FNDDS 2017–18 and Food Compass 2.0 are publicly available; and the standardized-meal PREDICT 1 UK and US cohort datasets are available under controlled access through the original study custodians.

## Reproducing the Analyses

```bash
export GUTNUT_COHORT_DATA=/path/to/cohorts
export GUTNUT_SOURCE_DATA=/path/to/source_data
export GUTNUT_FOOD_LIBRARY=/path/to/food_library

# 1. Verify primary headline metrics and input integrity
python validation/reproduce_headline.py

# 2. Core decomposition, external transport, and ablation analyses
python validation/decomposition.py
python validation/runner_check.py
python validation/external_replication.py
python validation/arm_contrasts.py

# 3. Adaptation-rule benchmark and prospective calibration design
python validation/fair_baselines.py
python validation/calibration_design.py

# 4. Negative controls, identifiability, food-library projection, and robustness
python validation/permutation_control.py
python validation/permutation_nulls.py
python validation/channel_instantiation.py
python validation/evaluation_protocols.py
python validation/classical_baselines.py
python validation/uncertainty_calibration.py
python validation/identifiability_simulation.py
python validation/cohort_description.py
python validation/food_scores.py
python validation/calibration_curve.py
python validation/captured_fraction.py
python validation/robustness.py
python validation/representativeness.py
```

Each script uses fixed random seeds and writes JSON/CSV summaries to `results/` along with an input SHA-256 manifest to `provenance/`.

## Generating Figures

Once the figure source tables are exported to `figure_data/`, render the figures in R:

```bash
GUTNUT_FIGURE_DATA=figure_data GUTNUT_FIGURE_OUT=figure Rscript figures/make_figures.R
GUTNUT_FIGURE_DATA=figure_data GUTNUT_FIGURE_OUT=figure Rscript figures/make_figure6.R
```

## Citation

If you use this code, please cite the accompanying manuscript:

> Feng, X., Jin, Y., Huang, M., Jia, G., Ma, P., Fang, Y., Min, W. & Jiang, S. A microbiome-informed Bayesian adaptation framework for personalized nutrient profiling.
