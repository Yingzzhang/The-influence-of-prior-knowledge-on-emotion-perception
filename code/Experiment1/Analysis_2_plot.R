# Read data
rm(list=ls()) # Clear all variables in current environment

# Load necessary packages
library(readxl)
library(ggplot2)
library(reshape2)
library(gridExtra)
library(plyr)       
library(Rmisc)       
library(tidyverse)  
library(RColorBrewer)
library(sjPlot)
library(psych)
library(lme4)
library(car)
library(ggpubr)
library(showtext)

# Set working directory
projectDir = "D:\\ck_emotion_manipulations" # change this line to run on your own computer
dataDir = paste(projectDir,"\\Data\\Raw_Data\\Experiment1\\formal data",sep = "")
analysisDir = paste(projectDir,"\\Analysis\\Experiment1",sep = "")
scriptDir = paste(projectDir,"\\Scripts\\Experiment1",sep = "")
source(paste(scriptDir, "helper_functions.R",sep = "\\"))

setwd(analysisDir)

#load data
data_full <- read_xlsx("preprocessed_data_trial.xlsx")
data_full_subj <- read_xlsx("preprocessed_data_subj.xlsx")

###########################
font_paths <- systemfonts::system_fonts()
# Arial
arial_fonts <- font_paths[grepl("arial", font_paths$family, ignore.case = TRUE), ]
if (nrow(arial_fonts) > 0) {
  font_add("Arial", regular = arial_fonts$path[1])
  cat("Successfully added Arial font\n")
} else {
  cat("Arial font not found, using system default font\n")
}
showtext_auto()

#######################
# accuracy(x=noise_level)
data_full_subj$cue_type <- as.factor(data_full_subj$cue_type)
data_full_subj$noise_level <- as.factor(data_full_subj$noise_level)

datac <- summarySEwithin(data = data_full_subj, measurevar="correctness", betweenvars = NULL,
                         withinvars=c("cue_type","noise_level"), idvar="subjID")
datac
datac$noise_level <- factor(datac$noise_level, levels = c("None", "Medium", "High"))
data_full_subj$noise_level <- factor(data_full_subj$noise_level, levels = c("None", "Medium", "High"))

str(data_full_subj)

p1 <- ggplot(data = data_full_subj, 
             aes(x = noise_level, y = correctness, color = cue_type)) +
  geom_line(data = datac, 
            aes(group = cue_type, linetype = cue_type),
            position = position_dodge(width = 0.1), 
            linewidth = 1.2, 
            alpha = 0.9) +
  geom_point(data = datac, 
             aes(group = cue_type),
             size = 2,
             shape = 21,
             fill = "white",
             stroke = 1.2,
             position = position_dodge(width = 0.1)) +
  geom_errorbar(data = datac,
                aes(ymin = correctness - se,
                    ymax = correctness + se,
                    group = cue_type),
                position = position_dodge(width = 0.1),
                width = 0.15,
                linewidth = 1,
                color = "gray40") +
  scale_y_continuous(
    limits = c(0.4, 0.85),
    breaks = seq(0.4, 0.85, 0.05),
    expand = expansion(mult = 0.02)
  ) +
  scale_color_manual(values = c("#56B4E9", "#F4A6C1")) +
  scale_linetype_manual(values = c("solid", "solid")) +
  
  labs(
    x = "Noise Level",
    y = "Accuracy",
    title = "Experiment 1"
  ) +
  
  theme_minimal(base_family = "Arial") +
  
  theme(
    panel.grid = element_blank(),
    
    axis.title = element_text(
      size = 35,face = "bold",color = "black",family = "Arial"),
    
    axis.text = element_text(
      size = 25,color = "black",family = "Arial" ),
    
    axis.ticks = element_line(
      color = "black",linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    
    axis.line = element_line(
      color = "black",linewidth = 0.8),
    
    legend.position = "None",
    # legend.box.margin = margin(l = 12),
    # legend.title = element_blank(),
    # legend.text = element_text(
    #   size = 25,
    #   family = "Arial"
    # ),
    
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    
    plot.title = element_text(
      size = 35,face = "bold",hjust = 0.5,vjust = 2,color = "black",family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm"))
p1
ggsave("fig1_all_subjects_accuracy.tiff",p1, width = 6, height = 5, dpi = 150)

###################################################
#wide format
subj_wide <- data_full_subj %>%
  pivot_wider(
    id_cols = c(subjID, noise_level),
    names_from = cue_type,
    values_from = correctness,
    values_fn = mean
  )
str(subj_wide) 

#Compute the difference score (Emotion − Control)
subj_wide <- subj_wide %>%
  mutate(diff = Emotion - Control)

#Compute within-subject summary statistics
datac_diff <- summarySEwithin(
  data = subj_wide,
  measurevar = "diff",
  withinvars = "noise_level",
  idvar = "subjID"
)
datac_diff$noise_level <- factor(datac_diff$noise_level,
                                 levels = c("None", "Medium", "High"))
#plot
p2 <-ggplot(datac_diff, aes(x = noise_level, y = diff, group = 1)) +
  geom_line(linewidth = 1.5, color = "black", alpha = 0.9) +
  geom_point(size = 3, shape = 21, fill = "white",
             color = "black", stroke = 1.2) +
  geom_errorbar(aes(ymin = diff - se,
                    ymax = diff + se),
                width = 0.05,
                linewidth = 0.8,
                color ="gray40" ) +
  scale_x_discrete(expand = expansion(mult = c(0.2, 0.2))) +
  scale_y_continuous(
    limits = c(-0.05, 0.05),
    breaks = seq(-0.05, 0.05, 0.01),
    expand = expansion(mult = 0.02)
  )+
  labs(x = "Noise Level",
       y = "Emotion − Control",title = "Experiment 1") +
  theme_minimal(base_size = 14) +
  theme(
    panel.grid = element_blank(),
    axis.title = element_text(size = 35, face = "bold", color = "black",family = "Arial"),
    axis.text  = element_text(size = 25, color = "black",family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line = element_line(color = "black", linewidth = 0.8),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5,vjust =2, color = "black",family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
p2
ggsave("fig2_all_subjects_accuracy_diff.tiff",p2, width = 6, height = 5, dpi = 150)


#####################################
# RT (x = noise_level)
data_full_subj$cue_type <- as.factor(data_full_subj$cue_type)
data_full_subj$noise_level <- as.factor(data_full_subj$noise_level)
datac_rt <- summarySEwithin(
  data = data_full_subj,
  measurevar = "RT",
  betweenvars = NULL,
  withinvars = c("cue_type","noise_level"),
  idvar = "subjID"
)
datac_rt$noise_level <- factor(datac_rt$noise_level, levels = c("None", "Medium", "High"))
data_full_subj$noise_level <- factor(data_full_subj$noise_level, levels = c("None", "Medium", "High"))
str(data_full_subj)

p3 <- ggplot(
  data = data_full_subj,
  aes(x = noise_level, y = RT, color = cue_type)
) +
  geom_line(
    data = datac_rt,
    aes(group = cue_type, linetype = cue_type),
    position = position_dodge(width = 0.3),
    linewidth = 1.2,
    alpha = 0.9
  ) +
  geom_point(
    data = datac_rt,
    aes(group = cue_type),
    size = 2,
    shape = 21,
    fill = "white",
    stroke = 1.2,
    position = position_dodge(width = 0.3)
  ) +
  geom_errorbar(
    data = datac_rt,
    aes(
      ymin = RT - se,
      ymax = RT + se,
      group = cue_type
    ),
    position = position_dodge(width = 0.3),
    width = 0.15,
    linewidth = 1,
    color = "gray40"
  ) +
  scale_y_continuous(
    limits = c(2.3, 3.2),
    breaks = seq(2.3, 3.2, 0.1),
    expand = expansion(mult = 0.02)
  )+
  scale_color_manual(values = c("#56B4E9", "#F4A6C1")) +
  scale_linetype_manual(values = c("solid", "solid")) +
  labs(
    x = "Noise Level",
    y = "Reaction Time (ms)",
    title = "Experiment 1"
  ) +
  theme_minimal(base_family = "Arial") +
  theme(
    panel.grid = element_blank(),
    axis.title = element_text(size = 35, face = "bold", color = "black", family = "Arial"),
    axis.text = element_text(size = 25, color = "black", family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line = element_line(color = "black", linewidth = 0.8),
    
    legend.position = "right",
    legend.box.margin = margin(l = 12),
    legend.title = element_blank(),
    legend.text = element_text(size = 25,family = "Arial"),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(
      size = 35,
      face = "bold",
      hjust = 0.5,
      vjust = 2,
      color = "black",
      family = "Arial"
    ),
    plot.margin = unit(c(1,1,1,1),"cm")
  )
p3
ggsave("fig3_all_subjects_RT.tiff",p3,width = 7,height = 5,dpi = 150)
