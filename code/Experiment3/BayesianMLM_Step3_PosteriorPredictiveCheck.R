
# Set working directory
rm(list=ls())

projectDir = "D:\\ck_emotion_manipulations" # change this line to run on your own computer
dataDir = paste(projectDir,"\\Data\\Raw_Data\\Experiment3\\formal data",sep = "")
analysisDir = paste(projectDir,"\\Analysis\\Experiment3",sep = "")

setwd(analysisDir)

library(tidyverse)
library(readxl)
library(brms)
library(rstan)
library(parallel)
library(ggplot2)
library(dplyr)
library(tidyr)
library(tidybayes)
library(bayesplot)
library(gridExtra)
##################################
##################################
#--Posterior predictive check for m1 (only model)
load("model.Iter.noItem.rda")
pp1 <- brms::pp_check(
  model.Iter.noItem,
  ndraws = 100
) +
  labs(title = "Posterior Predictive Check (Accuracy)", y = NULL) +  
  xlim(0, 1) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5,size =12, face = "bold"),
    panel.border = element_rect(colour = "black", fill = NA, linewidth = 1), 
    panel.grid.major = element_blank(),               
    panel.grid.minor = element_blank(),               
    axis.line.y = element_blank(),                  
    axis.ticks.y = element_blank(),                   
    axis.text.y = element_blank(), 
    axis.text.x = element_text(size = 9,face = "bold"),
    axis.line.x = element_line(colour = "black")    
  )
print(pp1)
ggsave("pp1.png", pp1, width = 6, height = 4, dpi = 150,bg = "white")
##################################
#--Posterior predictive check: grouped violin plot
pp_violin <- pp_check(
  model.Iter.noItem,
  type = "violin_grouped",
  ndraws = 100,
  group = "noise_level",
  x = NULL
) +
  labs(
    title = "Posterior Predictive Check Across Noise Levels",
    y = NULL,
    x = NULL
  ) +
  theme_minimal() +
  theme(
    panel.grid.major = element_blank(),   
    panel.grid.minor = element_blank(),   
    panel.border = element_rect(colour = "black", fill = NA, linewidth = 1), 
    plot.title = element_text(hjust = 0.5,size=12,face="bold" ),  
    axis.ticks.length = unit(0.1, "cm"),    
    axis.ticks = element_line(colour = "black"), 
    axis.text.y = element_text(size = 10,face = "bold"), 
    axis.text.x = element_text(size = 10,face = "bold"),
    legend.text = element_text(size = 10, face = "bold"),
    legend.key.size = unit(0.6, "cm")
  ) +
  scale_fill_manual(
    values = c("y" = "black", "yrep" = "#56B4E9"),
    labels = c("Observed (y)", "Predicted (yrep)")
  ) +
  guides(fill = guide_legend(
    title = NULL,
    label.theme = element_text(size = 10, face = "bold")
  ))

print(pp_violin)
ggsave("pp_violin.png", pp_violin, width = 6, height = 4, dpi = 150,bg = "white")
