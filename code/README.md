 # Analysis Code for "The influence of prior knowledge on emotion perception follows a U-shaped function across levels of facial ambiguity"
 
 This repository contains the analysis code for all experiments reported in the manuscript, organized into behavioral experiments, contrast analysis, hierarchical drift-diffusion modeling (HDDM), and deep-learning simulations.
 
 ### Contents
 
 - `Experiment1/`: preprocessing, descriptive plots, and Bayesian multilevel modeling for Experiment 1.
 - `Experiment2/`: preprocessing, descriptive plots, and Bayesian multilevel modeling for Experiment 2.
 - `Experiment3/`: preprocessing, descriptive plots, and Bayesian multilevel modeling for Experiment 3.
 - `Contrast analysis/`: planned contrast analysis testing quadratic vs. linear trends across noise levels.
 - `HDDM/`: hierarchical drift-diffusion modeling (model fitting, diagnosis, comparison, posterior predictive checks, and plots).
 - `DeepLearning/`: deep-learning simulations including Phase 1 emotion classifier training, prototype computation, and Phase 2 odd-one-out simulations.
 
 ### Data Availability Statement
 
 The raw behavioral data and stimulus materials are not included in this repository. 
 The deep-learning stimulus materials used to run the Phase 1 training are also not redistributable.
 
 ## Software Requirements
 
 The analysis was conducted with the following software and key packages:
 
 **R (version 4.5.1):**
 - `brms` (2.22.0): Bayesian multilevel modeling with Stan
 - `rstan` (2.32.7): MCMC sampling backend
 - `bayesplot`(1.13.0)`: posterior extraction and visualization
 
 **Python (3.12.11):**
 - `torch` / `torchvision`: deep learning (Phase 1 classifier and Phase 2 simulations)
 - `numpy`, `PIL`: image processing
 - `hddm` (1.0.1RC): hierarchical drift-diffusion modeling
 - `pymc`: MCMC backend for HDDM posterior sampling
 - `arviz`: model diagnosis and PPC
 - `pandas`, `matplotlib`, `seaborn`: data handling and plotting
 
 ## Directory Structure
 
 The scripts reference a fixed project root (`projectDir`) via individual `setwd()` calls. To reproduce the analysis, set up your directory structure as follows:
 
 ```
 <projectDir>/
 ├── Data/
 │   └── Raw_Data/
 │       ├── Experiment1/formal data/     # Raw CSV trial files (one per participant)
 │       ├── Experiment2/formal data/     # Raw CSV trial files
 │       └── Experiment3/formal data/     # Raw CSV trial files
 ├── Analysis/                            # Created automatically by scripts
 │   ├── Experiment1/                     # Preprocessed data, fitted models, plots
 │   ├── Experiment2/
 │   ├── Experiment3/
 │   ├── HDDM/
 │   └── DeepLearning/
 └── Scripts/
 │   ├── Experiment1/                     # Preprocessed data, fitted models, plots
 │   ├── Experiment2/
 │   ├── Experiment3/
 │   ├── HDDM/
 │   └── DeepLearning/    
 ```
 
 Change `projectDir` to your local path in each script before running.
 
 ## Analysis Workflow
 
 The analyses should be executed in the following order:
 
 1. **Experiment 1 — Behavioral analysis:**
    1. `data analysis/Analysis_1_preprocess.R` — Read raw CSVs, filter RT outliers, export cleaned data
    2. `data analysis/Analysis_2_plot.R` — Descriptive accuracy plots
    3. `data analysis/BayesianMLM_Step1_ModelFitting.R` — Fit Bayesian multilevel model
    4. `data analysis/BayesianMLM_Step2_ModelConvergence.R` — Convergence diagnostics
    5. `data analysis/BayesianMLM_Step3_PosteriorPredictiveCheck.R` — Posterior predictive checks
    6. `data analysis/BayesianMLM_Step4_HDI_ROPE.R` — HDI + ROPE inference
 
 2. **Experiment 2 — Behavioral analysis:**
    1. `Analysis_1_preprocess.R`
    2. `Analysis_2_plot.R`
    3. `BayesianMLM_Step1_ModelFitting.R`
    4. `BayesianMLM_Step2_ModelConvergence.R`
    5. `BayesianMLM_Step3_PosteriorPredictiveCheck.R`
    6. `BayesianMLM_Step4_HDI_ROPE.R`
 
 3. **Experiment 3 — Behavioral analysis:**
    (Same step order as Experiment 2.)
 
 4. **Contrast analysis** (requires preprocessed data from Experiments 1-3):
    - `Contrast analysis/Quadratic vs Linear（Bayes）.R`
    - `Contrast analysis/Quadratic vs Linear（frequenist）.R`
 
 5. **HDDM** (requires preprocessed data from Experiments 2 and 3):
    1. `analysis/data_hddm.R` — Combine and prepare data from Exp2 and Exp3
    2. `analysis/HDDM_Step1_modelfitting.ipynb` — Fit candidate models
    3. `analysis/HDDM_Step2_modeldiagnosis.ipynb` — Parameter diagnosis
    4. `analysis/HDDM_Step3_modelcomparison.ipynb` — DIC-based model comparison
    5. `analysis/HDDM_Step4_ppc.ipynb` — Posterior predictive checks
    6. R plotting scripts (`plot/*.R`)
 
 6. **DeepLearning** (standalone):
    Run Phase 1 training/evaluation to prototype computation to Phase 2 simulations in numerical order (see the `DeepLearning/` section below for details).
 
 ---
 
 ## Experiment 1
 
 **Design:** `cue_type` (Emotion vs. Control) x `noise_level` (None, Medium, High) -- 2 x 3 within-subjects design.
 
 **Scripts** (all under `data analysis/`):
 - `Analysis_1_preprocess.R`: reads raw CSV trial data, removes practice trials, filters RT outliers (NA, < 200 ms, or +/- 2.5 SD), recodes variables, and exports cleaned trial-level and subject-level data.
 - `Analysis_2_plot.R`: produces descriptive accuracy bar plots with within-subject error bars (Morey, 2008 correction) using `summarySEwithin`, faceted by noise level and cue type.
 - `BayesianMLM_Step1_ModelFitting.R`: fits a Bayesian multilevel logistic regression model (`brms`) with formula `correctness ~ noise_level * cue_type + (noise_level * cue_type | subjID)`, using weakly informative Cauchy priors.
 - `BayesianMLM_Step2_ModelConvergence.R`: assesses convergence with R-hat statistics, trace plots, and posterior density plots for key parameters.
 - `BayesianMLM_Step3_PosteriorPredictiveCheck.R`: compares observed accuracy distribution against 100 posterior draws (Bayesian p-value / density overlay).
 - `BayesianMLM_Step4_HDI_ROPE.R`: computes 89% and 95% Highest Density Intervals (HDI) for fixed effects and compares them against a Region of Practical Equivalence (ROPE; +/- 0.1 log-odds), supplemented with caterpillar plots.
 - `helper_functions.R`: shared utility functions (`summarySE`, `normDataWithin`, `summarySEwithin`) for computing within-subject standard errors and confidence intervals.
 
 ## Experiment 2
 
 **Design:** `repeat_type` (Satiation vs. Baseline) x `noise_level` (None, Medium, High) -- 2 x 3 within-subjects design.
 
 **Scripts:**
 - `Analysis_1_preprocess.R`: same preprocessing pipeline as Experiment 1 (RT filtering, trial exclusion, variable recoding).
 - `Analysis_2_plot.R`: descriptive accuracy plots by noise level and repeat type.
 - `BayesianMLM_Step1_ModelFitting.R`: fits `correctness ~ noise_level * repeat_type + (noise_level * repeat_type | subjID)` using `brms`.
 - `BayesianMLM_Step2_ModelConvergence.R`: convergence diagnostics (R-hat, trace, density).
 - `BayesianMLM_Step3_PosteriorPredictiveCheck.R`: posterior predictive checks.
 - `BayesianMLM_Step4_HDI_ROPE.R`: HDI + ROPE analysis for fixed effects.
 - `helper_functions.R`: within-subject error bar utilities (same as Experiment 1).
 
 ## Experiment 3
 
 **Design:** `repeat_type` x `noise_level` -- a conceptual replication of Experiment 2 with refinements.
 
 **Scripts:**
 - `Analysis_1_preprocess.R`: same preprocessing pipeline as Experiments 1 and 2.
 - `Analysis_2_plot.R`: descriptive accuracy plots by noise level and repeat type.
 - `BayesianMLM_Step1_ModelFitting.R`: fits the same `brms` model structure as Experiment 2.
 - `BayesianMLM_Step2_ModelConvergence.R`: convergence diagnostics.
 - `BayesianMLM_Step3_PosteriorPredictiveCheck.R`: posterior predictive checks.
 - `BayesianMLM_Step4_HDI_ROPE.R`: HDI + ROPE analysis.
 - `helper_functions.R`: within-subject error bar utilities.
 
 ## Contrast Analysis
 
 Tests whether the noise-level effect on the accuracy difference score (Emotion minus Control for Exp1; Satiation minus Baseline for Exp2 and Exp3) follows a **quadratic (V-shaped)** or **linear** trend.
 
 - `Quadratic vs Linear（Bayes）.R`: fits Bayesian multilevel models with quadratic and linear contrast codes using `brms`, extracts 89% HDI summaries, and compares the two models via leave-one-out cross-validation (LOO-CV).
 - `Quadratic vs Linear（frequenist）.R`: fits frequentist multilevel models with the same contrast codes using `lme4` / `lmerTest`, producing ANOVA tables and model comparison tests.
 
 ## HDDM
 
 Hierarchical drift-diffusion modeling on the combined data from Experiments 2 and 3. The core question is whether the `repeat_type x noise_level` interaction lives in the **drift rate** (`v`), the **boundary separation** (`a`), or both.
 
 **Data Preparation:**
 - `analysis/data_hddm.R`: reads preprocessed trial data from Experiments 2 and 3, reindexes participant IDs, recodes "None" to "Clear", and exports a combined dataset for HDDM fitting.
 
 **Modeling (Jupyter Notebooks):**
 - `analysis/HDDM_Step1_modelfitting.ipynb`: defines the model space (9 candidate models: baseline, v_main, a_main, av_main, v_interaction, a_interaction, v_interaction+a_main, a_interaction+v_main, av_interaction) and fits each using HDDM regression with MCMC sampling.
 - `analysis/HDDM_Step2_modeldiagnosis.ipynb`: extracts drift rate (`v`) and boundary (`a`) parameter posteriors by condition, computes posterior means and HDIs, and produces parameter summary tables.
 - `analysis/HDDM_Step3_modelcomparison.ipynb`: compares all fitted models via DIC (Deviance Information Criterion) and identifies the winning model.
 - `analysis/HDDM_Step4_ppc.ipynb`: runs posterior predictive checks (PPC) using simulated data from the winning model, comparing observed vs. predicted RT distributions and accuracy rates.
 
 **Plotting (R scripts):**
 - `plot/posterior_mean_plot.R`: plots posterior mean drift rates and boundary separations by noise level and repeat type.
 - `plot/observed_predicted_plot.R`: overlays observed RT/accuracy quantiles on model-predicted quantiles for PPC.
 - `plot/ppc_data_plot.R`: density and scatter plots comparing observed vs. model-simulated data.
 - `plot/ppc_data_correlation_plot.R`: correlation plots between observed and predicted summary statistics across conditions.
 
 ## DeepLearning
 
 Deep-learning simulations investigating top-down effects in emotion perception. The analysis is divided into Phase 1 (emotion classifier training) and Phase 2 (odd-one-out simulations with two model variants).
 
 **Main Scripts:**
 - `01_phase1_train_emotion.py`: trains the Phase 1 emotion classifier.
 - `02_phase1_eval_emotion.py`: evaluates the trained classifier and exports performance summaries.
 - `03_compute_prototypes.py`: computes FC9 class prototypes.
 - `04_phase2_model1_random_sampling.py`: runs Phase 2 Model 1 simulations.
 - `05_phase2_model1_plot_random_samples.py`: summarizes and plots Model 1 outputs.
 - `06_phase2_model2_sweep.py`: runs the Model 2 parameter sweep and ablation analyses.
 - `06b_phase2_model2_attention.py`: runs the selected Model 2 configuration.
 - `07_phase2_model2_sweep_plot.py`: summarizes and plots Model 2 sweep outputs.
 - `07b_phase2_model2_attention_plot.py`: summarizes and plots the single-configuration Model 2 results.
 - `phase2_odd_one_out_core.py`: shared core code for Phase 2 odd-one-out evaluation.
 
 **Shared Data:**
 
 - `data/DeepLearning/phase1_train/`: Phase 1 training history, evaluation summaries, and checkpoint files.
 - `data/DeepLearning/phase2_prototypes/`: prototype vectors and prototype-space visualizations.
 - `data/DeepLearning/phase2_model1_random_sampling/`: Model 1 sampling outputs and figures.
 - `data/DeepLearning/phase2_model2_attention/`: single-configuration Model 2 outputs and figures.
 - `data/DeepLearning/phase2_model2_sweep/`: sweep summaries, ablation outputs, and pooled results for Model 2.
 - `data/DeepLearning/README.md`: extended description of the analysis pipeline and output files.
 
 **Reproducibility Note:**
 
 Because the original training stimuli are not shareable, this package is intended to document the analysis workflow and provide the generated outputs used in the manuscript, rather than serve as a fully self-contained end-to-end rerun package.
