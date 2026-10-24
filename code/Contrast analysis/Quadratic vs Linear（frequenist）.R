# =============================================================================
# Global Setup & Package Loading
# =============================================================================
# Clear the workspace environment
rm(list = ls())

# Load required libraries
library(tidyverse)
library(readxl)
library(lme4)
library(lmerTest)  

# Set root project directory
projectDir <- "D:\\ck_emotion_manipulations" 

# =============================================================================
# Experiment 1
# =============================================================================
message("--- Running Analysis for Experiment 1 ---")
setwd(file.path(projectDir, "Analysis", "Experiment1"))

# 1. Read and preprocess data
data_exp1 <- read_xlsx("preprocessed_data_trial.xlsx") %>%
  mutate(
    subjID = as.factor(subjID),
    cue_type = as.factor(cue_type),
    noise_level = as.factor(noise_level)
  )

# 2. Calculate accuracy differences
data_diff1 <- data_exp1 %>%
  group_by(subjID, noise_level, cue_type) %>%
  summarise(acc = mean(correctness), .groups = "drop") %>%
  pivot_wider(names_from = cue_type, values_from = acc) %>%
  mutate(diff = Emotion - Control)

# 3. Contrast coding for noise levels (Quadratic & Linear)
data_diff1 <- data_diff1 %>%
  mutate(
    noise_quad = case_when(
      noise_level == "None"   ~  1,
      noise_level == "Medium" ~ -2,
      noise_level == "High"   ~  1
    ),
    noise_linear = case_when(
      noise_level == "None"   ~ -1,
      noise_level == "Medium" ~  0,
      noise_level == "High"   ~  1
    )
  )

# 4. Quadratic Model (U-shape)
model_quad_lmer1 <- lmer(diff ~ noise_quad + (1 | subjID), data = data_diff1)
summary(model_quad_lmer1)

# 5. Linear Model
model_linear_lmer1 <- lmer(diff ~ noise_linear + (1 | subjID), data = data_diff1)
summary(model_linear_lmer1)

# 6. Model Comparison
AIC(model_quad_lmer1, model_linear_lmer1)
BIC(model_quad_lmer1, model_linear_lmer1)


# =============================================================================
# Experiment 2
# =============================================================================
message("--- Running Analysis for Experiment 2 ---")
setwd(file.path(projectDir, "Analysis", "Experiment2"))

# 1. Read and preprocess data
data_exp2 <- read_xlsx("preprocessed_data_trial.xlsx") %>%
  mutate(
    subjID = as.factor(subjID),
    repeat_type = as.factor(repeat_type),
    noise_level = as.factor(noise_level)
  )

# 2. Calculate accuracy differences
data_diff2 <- data_exp2 %>%
  group_by(subjID, noise_level, repeat_type) %>%
  summarise(acc = mean(correctness), .groups = "drop") %>%
  pivot_wider(names_from = repeat_type, values_from = acc) %>%
  mutate(diff = Control - Satiation) # Adjust based on your column targets

# 3. Contrast coding for noise levels (Quadratic & Linear)
data_diff2 <- data_diff2 %>%
  mutate(
    noise_quad = case_when(
      noise_level == "None"   ~  1,
      noise_level == "Medium" ~ -2,
      noise_level == "High"   ~  1
    ),
    noise_linear = case_when(
      noise_level == "None"   ~ -1,
      noise_level == "Medium" ~  0,
      noise_level == "High"   ~  1
    )
  )

# 4. Quadratic Model (U-shape)
model_quad_lmer2 <- lmer(diff ~ noise_quad + (1 | subjID), data = data_diff2)
summary(model_quad_lmer2)

# 5. Linear Model
model_linear_lmer2 <- lmer(diff ~ noise_linear + (1 | subjID), data = data_diff2)
summary(model_linear_lmer2)

# 6. Model Comparison
AIC(model_quad_lmer2, model_linear_lmer2)
BIC(model_quad_lmer2, model_linear_lmer2)


# =============================================================================
# Experiment 3
# =============================================================================
message("--- Running Analysis for Experiment 3 ---")
setwd(file.path(projectDir, "Analysis", "Experiment3"))

# 1. Read and preprocess data
data_exp3 <- read_xlsx("preprocessed_data_trial.xlsx") %>%
  mutate(
    subjID = as.factor(subjID),
    repeat_type = as.factor(repeat_type),
    noise_level = as.factor(noise_level)
  )

# 2. Calculate accuracy differences
data_diff3 <- data_exp3 %>%
  group_by(subjID, noise_level, repeat_type) %>%
  summarise(acc = mean(correctness), .groups = "drop") %>%
  pivot_wider(names_from = repeat_type, values_from = acc) %>%
  mutate(diff = Control - Satiation)

# 3. Contrast coding for noise levels (Quadratic & Linear)
data_diff3 <- data_diff3 %>%
  mutate(
    noise_quad = case_when(
      noise_level == "None"   ~  1,
      noise_level == "Medium" ~ -2,
      noise_level == "High"   ~  1
    ),
    noise_linear = case_when(
      noise_level == "None"   ~ -1,
      noise_level == "Medium" ~  0,
      noise_level == "High"   ~  1
    )
  )

# 4. Quadratic Model (U-shape)
model_quad_lmer3 <- lmer(diff ~ noise_quad + (1 | subjID), data = data_diff3)
summary(model_quad_lmer3)

# 5. Linear Model
model_linear_lmer3 <- lmer(diff ~ noise_linear + (1 | subjID), data = data_diff3)
summary(model_linear_lmer3)

# 6. Model Comparison
AIC(model_quad_lmer3, model_linear_lmer3)
BIC(model_quad_lmer3, model_linear_lmer3)