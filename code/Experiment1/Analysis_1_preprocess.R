# Read data
rm(list=ls()) # Clear all variables in current environment

library(readr)
library(plyr) # Package for reading files
library(tidyverse)  # Load tidyverse (includes dplyr)
library(dplyr)
library(readxl)

# Set working directory
projectDir = "D:\\ck_emotion_manipulations" # change this line to run on your own computer
dataDir = paste(projectDir,"\\Data\\Raw_Data\\Experiment1\\formal data",sep = "")
analysisDir = paste(projectDir,"\\Analysis\\Experiment1",sep = "")

setwd(analysisDir)

# List all Excel files
filenames <- paste(dataDir, list.files(path = dataDir, pattern = "\\.csv$"), sep = "/")
num_item_per_valence <- length(filenames)
# Initialize an empty list to store data from each file
data <- data.frame()
# For counting total number of deleted trials
total_deleted_trials <- 0

# Read and merge all files
for (i in 1:length(filenames)) {
  print(paste("Reading file:", filenames[i]))
  
  # Read file
  tempdata <- read.csv(filenames[i], fileEncoding = "UTF-8")
  
  # Convert RT to numeric (e.g., for 'None')
  tempdata$RT <- suppressWarnings(as.numeric(tempdata$RT))
  # Record original number of rows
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
  
  deleted_total <- deleted_step1 + deleted_step2
  total_deleted_trials <- total_deleted_trials + deleted_total
  
  # Select required columns
  tempdata <- subset(tempdata, select = c("participant", "age", "gender", "blockID", "trialID",
                                          "cue_type", "formal_word", "noise_level", "actor", 
                                          "formal_correct_answer", "RESP", "correctness", 
                                          "RT","formal_discrimination_key_resp.keys"))
  
  tempdata$participant = as.factor(tempdata$participant)
  
  # Add emotion_word column
  tempdata <- tempdata %>%
    mutate(emotion_word = case_when(
      cue_type == 2 ~ "control",
      
      formal_word == "恐惧" ~ "fear",
      formal_word == "愤怒" ~ "anger",
      formal_word == "厌恶" ~ "disgust",
      formal_word == "悲伤" ~ "sadness",
      
      TRUE ~ NA_character_
    ))
  
  # Append to full dataset
  data <- bind_rows(data, tempdata)
}
data <- data %>%
  rename(response_key = formal_discrimination_key_resp.keys)
data <- data %>%
  filter(RT <= 5)

# Print total number of deleted trials across all files
print(paste("Total deleted trials across all files:", total_deleted_trials))
table(data$participant, data$cue_type)# Generate cross-tabulation to count trials per participant for each cue_type 
length(unique(data$participant))
# gender
table_gender_participants <- data %>%
  dplyr::distinct(participant, gender) %>%
  dplyr::count(gender)

print(table_gender_participants)

# age(Mean and SD)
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

data$cue_type <- factor(ifelse(data$cue_type == 1, "Emotion", 
                                    ifelse(data$cue_type == 2, "Control", data$cue_type)),
                             levels = c("Emotion", "Control"))

data$emotion_word <- factor(data$emotion_word, levels = c("anger",
                                                                    "disgust",
                                                                    "fear",
                                                                    "sadness",
                                                                    "control"))

data$noise_level <- factor(ifelse(data$noise_level == "0", "None", 
                                       ifelse(data$noise_level == "1", "Medium", 
                                              ifelse(data$noise_level == "2", "High", data$noise_level))))


str(data)    
data$blockID = as.factor(data$blockID)
data$trialID = as.factor(data$trialID)
data$emotion_word = as.factor(data$emotion_word)
data$subjID = as.factor(data$participant)

#Bayes (CG)
writexl::write_xlsx(data, "preprocessed_data_trial.xlsx")

# Calculate accuracy
temp_accuracy <- aggregate(correctness ~ subjID + cue_type + noise_level, 
                           data = data, 
                           FUN = mean, 
                           na.rm = TRUE)

# Calculate RT for correct trials only
data_correct <- subset(data, correctness == 1)

temp_RT <- aggregate(RT ~ subjID + cue_type + noise_level, 
                     data = data_correct, 
                     FUN = mean, 
                     na.rm = TRUE)

# Merge accuracy and RT
data_subj <- data.frame(temp_accuracy, RT = temp_RT$RT)

# Sort the final data frame
data_subj <- data_subj[order(data_subj$subjID, data_subj$cue_type, data_subj$noise_level), ]

# Save the result as an Excel file
writexl::write_xlsx(data_subj, "preprocessed_data_subj.xlsx")
