# =============================================================================
# Global Setup & Package Loading
# =============================================================================
library(tidyverse)
library(readxl)
library(writexl)

# Define input and output file paths
file_exp2   <- "D:/ck_emotion_manipulations/Analysis/Experiment2/preprocessed_data_trial.xlsx"
file_exp3   <- "D:/ck_emotion_manipulations/Analysis/Experiment3/preprocessed_data_trial.xlsx"
output_file <- "D:/ck_emotion_manipulations/Analysis/HDDM_data_trial.xlsx"

# =============================================================================
# Load and Preprocess Individual Datasets
# =============================================================================
# Read Experiment 2 data, add experiment label, and ensure IDs are numeric
data_exp2 <- read_excel(file_exp2) %>%
  mutate(
    experiment = "Experiment2",
    subjID = as.numeric(subjID),
    participant = as.numeric(participant)
  )

# Read Experiment 3 data, add experiment label, and re-index participant IDs
# (Offsetting by 51 assuming Experiment 2 has a maximum of 50 participants)
data_exp3 <- read_excel(file_exp3) %>%
  mutate(
    experiment = "Experiment3",
    subjID = as.numeric(subjID) + 51,
    participant = as.numeric(participant) + 51
  )

# =============================================================================
# Combine, Clean, and Filter Data
# =============================================================================
# Merge rows, recode "None" noise level to "Clear", and drop the age column
combined_data <- bind_rows(data_exp2, data_exp3) %>%
  mutate(noise_level = if_else(noise_level == "None", "Clear", noise_level)) %>%
  select(-age)

# Verify the dimensions and structure of the combined dataset
head(combined_data)
dim(combined_data)

# =============================================================================
# Export Final Cleaned Dataset
# =============================================================================
write_xlsx(combined_data, output_file)

cat("Data successfully combined, cleaned, and saved to:", output_file, "\n")