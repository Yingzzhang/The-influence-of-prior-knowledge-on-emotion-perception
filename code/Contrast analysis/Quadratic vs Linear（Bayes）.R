# =============================================================================
# Global Setup & Package Loading
# =============================================================================
# Clear the workspace environment
rm(list = ls())

# Load required packages
library(tidyverse)
library(readxl)
library(brms)
library(rstan)
library(tidybayes)

# Set up multi-core processing for Stan
options(mc.cores = parallel::detectCores())

# Define global project directory (change according to your system setup)
projectDir <- "D:\\ck_emotion_manipulations"

# Define global Cauchy priors for the population-level effects (b)
my_priors <- c(
  prior(cauchy(0, 1/sqrt(2)), class = b)
)

# Helper function to extract and format 89% HDI
extract_hdi <- function(model_quad, model_linear) {
  quad_hdi <- model_quad %>%
    gather_draws(b_Intercept, b_noise_quad) %>%
    median_hdi(.width = 0.89)
  
  linear_hdi <- model_linear %>%
    gather_draws(b_Intercept, b_noise_linear) %>%
    median_hdi(.width = 0.89)
  
  hdi_table <- bind_rows(quad_hdi, linear_hdi) %>%
    mutate(model = rep(c("quadratic", "linear"), times = c(nrow(quad_hdi), nrow(linear_hdi)))) %>%
    mutate(across(where(is.numeric), ~ round(.x, 3)))
  
  return(hdi_table)
}

# =============================================================================
# Experiment 1
# =============================================================================
message("--- Running Analysis for Experiment 1 ---")
setwd(file.path(projectDir, "Analysis", "Experiment1"))

# 1. Read and preprocess trial-level data
data_Exp.1 <- read_xlsx("preprocessed_data_trial.xlsx") %>%
  mutate(
    subjID = as.factor(subjID),
    cue_type = as.factor(cue_type),
    noise_level = factor(noise_level, levels = c("None", "Medium", "High"))
  )

# 2. Calculate accuracy differences and contrast codes
data_diff_Exp.1 <- data_Exp.1 %>%
  group_by(subjID, noise_level, cue_type) %>%
  summarise(acc = mean(correctness), .groups = "drop") %>%
  pivot_wider(names_from = cue_type, values_from = acc) %>%
  mutate(
    diff = Emotion - Control,
    noise_linear = case_when(
      noise_level == "None"   ~ -1,
      noise_level == "Medium" ~  0,
      noise_level == "High"   ~  1
    ),
    noise_quad = case_when(
      noise_level == "None"   ~  1,
      noise_level == "Medium" ~ -2,
      noise_level == "High"   ~  1
    )
  )

# 3. Fit Linear Bayesian Model
model_linear_Exp.1 <- brm(
  formula = diff ~ noise_linear + (1 | subjID),
  data = data_diff_Exp.1,
  family = gaussian(),
  prior = my_priors,
  iter = 5000, warmup = 1000, chains = 4, cores = 4, seed = 1,
  control = list(adapt_delta = 0.95), backend = "rstan",
  save_pars = save_pars(all = TRUE)
)
save(model_linear_Exp.1, file = "model_linear_diff.rda")

# 4. Fit Quadratic Bayesian Model (U-shape)
model_quad_Exp.1 <- brm(
  formula = diff ~ noise_quad + (1 | subjID),
  data = data_diff_Exp.1,
  family = gaussian(),
  prior = my_priors,
  iter = 5000, warmup = 1000, chains = 4, cores = 4, seed = 1,
  control = list(adapt_delta = 0.95), backend = "rstan",
  save_pars = save_pars(all = TRUE)
)
save(model_quad_Exp.1, file = "model_quad_diff.rda")

# 5. Summarize models and export 89% HDI summaries
summary(model_linear_Exp.1)
summary(model_quad_Exp.1)

hdi_table_Exp1 <- extract_hdi(model_quad_Exp.1, model_linear_Exp.1)
write_csv(hdi_table_Exp1, "89%hdi_summary_Exp1.csv")

# 6. Model Comparison via Leave-One-Out Cross-Validation (LOO-CV)
loo_linear_Exp.1 <- loo(model_linear_Exp.1, moment_match = TRUE)
loo_quad_Exp.1   <- loo(model_quad_Exp.1, moment_match = TRUE)
loo_compare(loo_linear_Exp.1, loo_quad_Exp.1)


# =============================================================================
# Experiment 2
# =============================================================================
message("--- Running Analysis for Experiment 2 ---")
setwd(file.path(projectDir, "Analysis", "Experiment2"))

# 1. Read and preprocess trial-level data
data_Exp.2 <- read_xlsx("preprocessed_data_trial.xlsx") %>%
  mutate(
    subjID = as.factor(subjID),
    repeat_type = as.factor(repeat_type),
    noise_level = factor(noise_level, levels = c("None", "Medium", "High"))
  )

# 2. Calculate accuracy differences and contrast codes
data_diff_Exp.2 <- data_Exp.2 %>%
  group_by(subjID, noise_level, repeat_type) %>%
  summarise(acc = mean(correctness), .groups = "drop") %>%
  pivot_wider(names_from = repeat_type, values_from = acc) %>%
  mutate(
    diff = Control - Satiation,
    noise_linear = case_when(
      noise_level == "None"   ~ -1,
      noise_level == "Medium" ~  0,
      noise_level == "High"   ~  1
    ),
    noise_quad = case_when(
      noise_level == "None"   ~  1,
      noise_level == "Medium" ~ -2,
      noise_level == "High"   ~  1
    )
  )

# 3. Fit Linear Bayesian Model
model_linear_Exp.2 <- brm(
  formula = diff ~ noise_linear + (1 | subjID),
  data = data_diff_Exp.2,
  family = gaussian(),
  prior = my_priors,
  iter = 5000, warmup = 1000, chains = 4, cores = 4, seed = 1,
  control = list(adapt_delta = 0.95), backend = "rstan",
  save_pars = save_pars(all = TRUE)
)
save(model_linear_Exp.2, file = "model_linear_diff.rda")

# 4. Fit Quadratic Bayesian Model (U-shape)
model_quad_Exp.2 <- brm(
  formula = diff ~ noise_quad + (1 | subjID),
  data = data_diff_Exp.2,
  family = gaussian(),
  prior = my_priors,
  iter = 5000, warmup = 1000, chains = 4, cores = 4, seed = 1,
  control = list(adapt_delta = 0.95), backend = "rstan",
  save_pars = save_pars(all = TRUE)
)
save(model_quad_Exp.2, file = "model_quad_diff.rda")

# 5. Summarize models and export 89% HDI summaries
summary(model_linear_Exp.2)
summary(model_quad_Exp.2)

hdi_table_Exp2 <- extract_hdi(model_quad_Exp.2, model_linear_Exp.2)
write_csv(hdi_table_Exp2, "89%hdi_summary_Exp2.csv")

# 6. Model Comparison via Leave-One-Out Cross-Validation (LOO-CV)
loo_linear_Exp.2 <- loo(model_linear_Exp.2, moment_match = TRUE)
loo_quad_Exp.2   <- loo(model_quad_Exp.2, moment_match = TRUE)
loo_compare(loo_linear_Exp.2, loo_quad_Exp.2)


# =============================================================================
# Experiment 3
# =============================================================================
message("--- Running Analysis for Experiment 3 ---")
setwd(file.path(projectDir, "Analysis", "Experiment3"))

# 1. Read and preprocess trial-level data
data_Exp.3 <- read_xlsx("preprocessed_data_trial.xlsx") %>%
  mutate(
    subjID = as.factor(subjID),
    repeat_type = as.factor(repeat_type),
    noise_level = factor(noise_level, levels = c("None", "Medium", "High"))
  )

# 2. Calculate accuracy differences and contrast codes
data_diff_Exp.3 <- data_Exp.3 %>%
  group_by(subjID, noise_level, repeat_type) %>%
  summarise(acc = mean(correctness), .groups = "drop") %>%
  pivot_wider(names_from = repeat_type, values_from = acc) %>%
  mutate(
    diff = Control - Satiation,
    noise_linear = case_when(
      noise_level == "None"   ~ -1,
      noise_level == "Medium" ~  0,
      noise_level == "High"   ~  1
    ),
    noise_quad = case_when(
      noise_level == "None"   ~  1,
      noise_level == "Medium" ~ -2,
      noise_level == "High"   ~  1
    )
  )

# 3. Fit Linear Bayesian Model
model_linear_Exp.3 <- brm(
  formula = diff ~ noise_linear + (1 | subjID),
  data = data_diff_Exp.3,
  family = gaussian(),
  prior = my_priors,
  iter = 5000, warmup = 1000, chains = 4, cores = 4, seed = 1,
  control = list(adapt_delta = 0.95), backend = "rstan",
  save_pars = save_pars(all = TRUE)
)
save(model_linear_Exp.3, file = "model_linear_diff.rda")

# 4. Fit Quadratic Bayesian Model (U-shape)
model_quad_Exp.3 <- brm(
  formula = diff ~ noise_quad + (1 | subjID),
  data = data_diff_Exp.3,
  family = gaussian(),
  prior = my_priors,
  iter = 5000, warmup = 1000, chains = 4, cores = 4, seed = 1,
  control = list(adapt_delta = 0.95), backend = "rstan",
  save_pars = save_pars(all = TRUE)
)
save(model_quad_Exp.3, file = "model_quad_diff.rda")

# 5. Summarize models and export 89% HDI summaries
summary(model_linear_Exp.3)
summary(model_quad_Exp.3)

hdi_table_Exp3 <- extract_hdi(model_quad_Exp.3, model_linear_Exp.3)
write_csv(hdi_table_Exp3, "89%hdi_summary_Exp3.csv")

# 6. Model Comparison via Leave-One-Out Cross-Validation (LOO-CV)
loo_linear_Exp.3 <- loo(model_linear_Exp.3, moment_match = TRUE)
loo_quad_Exp.3   <- loo(model_quad_Exp.3, moment_match = TRUE)
loo_compare(loo_linear_Exp.3, loo_quad_Exp.3)