# Clear the environment
rm(list=ls())

# Load required packages
library(readr)
library(plyr)
library(tidyverse)
library(dplyr)
library(readxl)

# Set directory paths
projectDir = "D:\\ck_emotion_manipulations"
dataDir = paste(projectDir, "\\Data\\Raw_Data\\Experiment3\\formal data", sep = "")
analysisDir = paste(projectDir, "\\Analysis\\Experiment3", sep = "")

setwd(analysisDir)

# Read all CSV files
filenames <- paste(dataDir, list.files(path = dataDir, pattern = "\\.csv$"), sep = "/")
data <- data.frame()
total_deleted_trials <- 0

# Read and process each file
for (i in 1:length(filenames)) {
  print(paste("Reading file:", filenames[i]))
  
  # Read file
  tempdata <- read.csv(filenames[i], fileEncoding = "UTF-8")
  
  # Convert RT to numeric
  tempdata$RT <- suppressWarnings(as.numeric(tempdata$RT))
  original_n <- nrow(tempdata)
  # Remove practice trials (trialID is NA)
  tempdata <- tempdata[!is.na(tempdata$trialID), ]
  
  # Step 1: Remove RTs that are NA or < 0.2
  tempdata <- tempdata[!is.na(tempdata$RT) & tempdata$RT >= 0.2, ]
  after_step1_n <- nrow(tempdata)
  deleted_step1 <- original_n - after_step1_n
  
  # Step 2: Remove RTs beyond ±2.5 SD
  rt_mean <- mean(tempdata$RT, na.rm = TRUE)
  rt_sd <- sd(tempdata$RT, na.rm = TRUE)
  tempdata <- tempdata[tempdata$RT >= (rt_mean - 2.5 * rt_sd) & tempdata$RT <= (rt_mean + 2.5 * rt_sd), ]
  after_step2_n <- nrow(tempdata)
  deleted_step2 <- after_step1_n - after_step2_n
  
  # Update total deleted
  deleted_total <- deleted_step1 + deleted_step2
  total_deleted_trials <- total_deleted_trials + deleted_total
  
  # Select relevant columns
  tempdata <- subset(tempdata, select = c("participant", "age", "gender", "blockID", "trialID",
                                          "repeat_type", "formal_word", "noise_level", "actor", 
                                          "formal_correct_answer", "correctness", "RT",
                                          "formal_nReps_word","formal_opa","formal_discrimination_key_resp.keys"))
  
  tempdata$participant <- as.factor(tempdata$participant)
  
  # Add emotion_word column based on formal_word (no control condition here)
  tempdata <- tempdata %>%
    dplyr::mutate(emotion_word = case_when(
      formal_word == "恐惧" ~ "fear",
      formal_word == "愤怒" ~ "anger",
      formal_word == "厌恶" ~ "disgust",
      formal_word == "悲伤" ~ "sadness",
      TRUE ~ NA_character_
    ))
  
  # Merge with full dataset
  data <- bind_rows(data, tempdata)
}
data <- data %>%
  rename(response_key = formal_discrimination_key_resp.keys)
data <- data %>%
  filter(RT <= 5)

# Print the total number of deleted trials across all files
print(paste("Total deleted trials across all files:", total_deleted_trials))
table(data$participant, data$repeat_type)
length(unique(data$participant))
#gender
table_gender_participants <- data %>%
  dplyr::distinct(participant, gender) %>%
  dplyr::count(gender)
print(table_gender_participants)
#age
age_summary <- data %>%
  dplyr::group_by(participant) %>%
  dplyr::summarise(age = dplyr::first(age)) %>%  
  dplyr::summarise(
    mean_age = mean(age, na.rm = TRUE),
    sd_age = sd(age, na.rm = TRUE),
    min_age = min(age, na.rm = TRUE),
    max_age = max(age, na.rm = TRUE),
    n_participants = dplyr::n_distinct(participant)
  )
print(age_summary)

# Convert variable types
data$repeat_type <- factor(ifelse(data$repeat_type == 1, "Control", 
                                  ifelse(data$repeat_type == 2, "Satiation", data$repeat_type)),
                           levels = c("Control", "Satiation"))

data$noise_level <- factor(ifelse(data$noise_level == "0", "None", 
                                  ifelse(data$noise_level == "1", "Medium", 
                                         ifelse(data$noise_level == "2", "High", data$noise_level))),
                           levels = c("None", "Medium", "High"))

data$blockID <- as.factor(data$blockID)
data$trialID <- as.factor(data$trialID)
data$subjID <- as.factor(data$participant)

#save
writexl::write_xlsx(data, "preprocessed_data_trial.xlsx")

# Read data file
data_full <- read_xlsx("preprocessed_data_trial.xlsx")
# Calculate accuracy
temp_accuracy <- aggregate(correctness ~ subjID + repeat_type + noise_level, 
                           data = data_full, 
                           FUN = mean, 
                           na.rm = TRUE)

# Calculate RT for correct trials only
data_correct <- subset(data_full, correctness == 1)

temp_RT <- aggregate(RT ~ subjID + repeat_type + noise_level, 
                     data = data_correct, 
                     FUN = mean, 
                     na.rm = TRUE)

# Merge accuracy and RT
data_subj <- data.frame(temp_accuracy, RT = temp_RT$RT)

# Sort the final data frame
data_subj <- data_subj[order(data_subj$subjID, data_subj$repeat_type, data_subj$noise_level), ]

# Save the result as an Excel file
writexl::write_xlsx(data_subj, "preprocessed_data_subj.xlsx")
