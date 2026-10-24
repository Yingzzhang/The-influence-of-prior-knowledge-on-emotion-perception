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
projectDir = "D:\\ck_emotion_manipulations"
analysisDir = paste(projectDir,"\\Analysis\\HDDM",sep = "")
scriptDir = paste(projectDir,"\\Scripts\\HDDM",sep = "")

setwd(analysisDir)

# Load data
data_M6 <- read_csv("M6_posterior_mean.csv")
data_M8 <- read_csv("M8_posterior_mean.csv")

data_M6 <- data_M6 %>%
  mutate(noise_level = fct_recode(as.factor(noise_level), "None" = "Clear"))
data_M8 <- data_M8 %>%
  mutate(noise_level = fct_recode(as.factor(noise_level), "None" = "Clear"))

#########################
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
# v-M6(x=noise_level)
data_M6$repeat_type <- as.factor(data_M6$repeat_type)
data_M6$noise_level <- factor(data_M6$noise_level, levels = c("None", "Medium", "High"))

pM6v <- ggplot(data = data_M6, aes(x = noise_level, y = v_mean, color = repeat_type)) +
  geom_line(data = data_M6, aes(group =repeat_type, linetype = repeat_type),  
            position = position_dodge(width = 0.1), linewidth = 1.2, alpha = 0.9) +
  geom_point(data = data_M6, aes(group = repeat_type),  
             size = 2, shape = 21, fill = "white",
             position = position_dodge(width = 0.1), stroke = 1.2) +
  geom_errorbar(data = data_M6, 
                aes(ymin = v_mean - v_std, ymax = v_mean + v_std, 
                    group = repeat_type),  
                position = position_dodge(width = 0.1), width = 0.15, 
                linewidth = 1, color = "gray40") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray70", linewidth = 0.8)+
  scale_y_continuous(limits = c(-0.10, 0.80), breaks = seq(-0.10, 0.80, 0.1),
                     expand = expansion(mult = 0.02)) +
  scale_color_manual(values = c("#56B4E9", "#F4A6C1")) +
  scale_linetype_manual(values = c("solid", "solid")) +
  labs(x = "Noise Level", y = "Drift rate", title = "Posterior(M6)") +
  theme_minimal(base_size = 14,base_family = "Arial") +
  theme(
    panel.grid = element_blank(), 
    axis.title = element_text(size = 35, face = "bold", color = "black",family = "Arial"),
    axis.text  = element_text(size = 25, color = "black",family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line  = element_line(color = "black", linewidth = 0.8),
    legend.position = "none",
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5, vjust =2, color = "black",family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
pM6v
ggsave("fig6_posterior_v_M6.tiff", pM6v,width = 6, height = 5, dpi = 150)

###############################
#v—M8
data_M8$repeat_type <- as.factor(data_M8$repeat_type)
data_M8$noise_level <- factor(data_M8$noise_level, levels = c("None", "Medium", "High"))

pM8v <- ggplot(data = data_M8, aes(x = noise_level, y = v_mean, color = repeat_type)) +
  geom_line(data = data_M8, aes(group =repeat_type, linetype = repeat_type),  
            position = position_dodge(width = 0.3), linewidth = 1.2, alpha = 0.9) +
  geom_point(data = data_M8, aes(group = repeat_type),  
             size = 2, shape = 21, fill = "white",
             position = position_dodge(width = 0.3), stroke = 1.2) +
  geom_errorbar(data = data_M8, 
                aes(ymin = v_mean - v_std, ymax = v_mean + v_std, 
                    group = repeat_type),  
                position = position_dodge(width = 0.3), width = 0.15, 
                linewidth = 1, color = "gray40") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray70", linewidth = 0.8)+
  scale_y_continuous(limits = c(-0.10, 0.80), breaks = seq(-0.10, 0.80, 0.1),
                     expand = expansion(mult = 0.02)) +
  scale_color_manual(values = c("#56B4E9", "#F4A6C1")) +
  scale_linetype_manual(values = c("solid", "solid")) +
  labs(x = "Noise Level", y = "Drift rate", title = "Posterior(M8)") +
  theme_minimal(base_size = 14,base_family = "Arial") +
  theme(
    panel.grid = element_blank(), 
    axis.title = element_text(size = 35, face = "bold", color = "black",family = "Arial"),
    axis.text  = element_text(size = 25, color = "black",family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line  = element_line(color = "black", linewidth = 0.8),
    legend.position = "none",
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5, vjust =2, color = "black",family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
pM8v
ggsave("fig7_posterior_v_M8.tiff", pM8v,width = 6, height = 5, dpi = 150)


 ###############################
#a—M8
data_M8$repeat_type <- as.factor(data_M8$repeat_type)
data_M8$noise_level <- factor(data_M8$noise_level, levels = c("None", "Medium", "High"))

pM8a <- ggplot(data = data_M8, aes(x = noise_level, y = a_mean, color = repeat_type)) +
  geom_line(data = data_M8, aes(group =repeat_type, linetype = repeat_type),  
            position = position_dodge(width = 0.3), linewidth = 1.2, alpha = 0.9) +
  geom_point(data = data_M8, aes(group = repeat_type),  
             size = 2, shape = 21, fill = "white",
             position = position_dodge(width = 0.3), stroke = 1.2) +
  geom_errorbar(data = data_M8, 
                aes(ymin =a_mean - a_std, ymax = a_mean + a_std, 
                    group = repeat_type),  
                position = position_dodge(width = 0.3), width = 0.15, 
                linewidth = 1, color = "gray40") +
  scale_y_continuous(limits = c(2.25, 2.75), breaks = seq(2.25, 2.75, 0.1),
                     expand = expansion(mult = 0.02)) +
  scale_color_manual(values = c("#56B4E9", "#F4A6C1")) +
  scale_linetype_manual(values = c("solid", "solid")) +
  labs(x = "Noise Level", y = "Decision boundary", title = "Posterior(M8)") +
  theme_minimal(base_size = 14,base_family = "Arial") +
  theme(
    panel.grid = element_blank(), 
    axis.title = element_text(size = 35, face = "bold", color = "black",family = "Arial"),
    axis.text  = element_text(size = 25, color = "black",family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line  = element_line(color = "black", linewidth = 0.8),
    legend.position = "none",  
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5, vjust =2, color = "black",family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
pM8a
ggsave("fig8_posterior_a_M8.tiff", pM8a,width = 6, height = 5, dpi = 150)

##########################
#a-M6
data_M6$noise_level <- factor(data_M6$noise_level, levels = c("None", "Medium", "High"))
pM6a <- ggplot(data = data_M6, aes(x = noise_level, y = a_mean)) +
  geom_line(aes(group = 1),  
            linewidth = 1.2, alpha = 0.9, color = "black") +
  geom_point(size = 2, shape = 21, fill = "white",
             stroke = 1.2, color = "black") +
  geom_errorbar(aes(ymin = a_mean - a_std, ymax = a_mean + a_std),  
                width = 0.15, linewidth = 1, color = "gray40") +
  scale_y_continuous(limits = c(2.25, 2.75), 
                     breaks = seq(2.25, 2.75, 0.1),
                     expand = expansion(mult = 0.02)) +
  labs(x = "Noise Level", y = "Decision boundary", title = "Posterior(M6)") +
  theme_minimal(base_size = 14, base_family = "Arial") +
  theme(
    panel.grid = element_blank(), 
    axis.title = element_text(size = 35, face = "bold", color = "black", family = "Arial"),
    axis.text  = element_text(size = 25, color = "black", family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line  = element_line(color = "black", linewidth = 0.8),
    legend.position = "none",
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5, vjust = 2, color = "black", family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
pM6a
ggsave("fig9_posterior_a_M6.tiff", pM6a, width = 6, height = 5, dpi = 150)

#############################
#t-M6
data_M6$noise_level <- factor(data_M6$noise_level, levels = c("None", "Medium", "High"))
pM6t <- ggplot(data = data_M6, aes(x = noise_level, y = t_mean)) +
  geom_line(aes(group = 1),
            linewidth = 1.2, alpha = 0.9, color = "black") +
  geom_point(size = 2, shape = 21, fill = "white",
             stroke = 1.2, color = "black") +
  geom_errorbar(aes(ymin = t_mean - t_std, ymax = t_mean + t_std),
                width = 0.15, linewidth = 1, color = "gray40") +
  scale_y_continuous(limits = c(1.20, 1.70), 
                     breaks = seq(1.20, 1.70, 0.1),
                     expand = expansion(mult = 0.02))+
  labs(x = "Noise Level", y = "Nondecision time", title = "Posterior(M6)") +
  theme_minimal(base_size = 14, base_family = "Arial") +
  theme(
    panel.grid = element_blank(),
    axis.title = element_text(size = 35, face = "bold", color = "black", family = "Arial"),
    axis.text  = element_text(size = 25, color = "black", family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line  = element_line(color = "black", linewidth = 0.8),
    legend.position = "none",
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5, vjust = 2, color = "black", family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
pM6t
ggsave("fig10_posterior_t_M6.tiff", pM6t, width = 6, height = 5, dpi = 150)

#############################
#t-M8
data_M8$noise_level <- factor(data_M8$noise_level, levels = c("None", "Medium", "High"))
pM8t <- ggplot(data = data_M8, aes(x = noise_level, y = t_mean)) +
  geom_line(aes(group = 1),
            linewidth = 1.2, alpha = 0.9, color = "black") +
  geom_point(size = 2, shape = 21, fill = "white",
             stroke = 1.2, color = "black") +
  geom_errorbar(aes(ymin = t_mean - t_std, ymax = t_mean + t_std),
                width = 0.15, linewidth = 1, color = "gray40") +
  scale_y_continuous(limits = c(1.20, 1.70), 
                     breaks = seq(1.20, 1.70, 0.1),
                     expand = expansion(mult = 0.02))+
  labs(x = "Noise Level", y = "Nondecision time", title = "Posterior(M8)") +
  theme_minimal(base_size = 14, base_family = "Arial") +
  theme(
    panel.grid = element_blank(),
    axis.title = element_text(size = 35, face = "bold", color = "black", family = "Arial"),
    axis.text  = element_text(size = 25, color = "black", family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line  = element_line(color = "black", linewidth = 0.8),
    legend.position = "none",
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5, vjust = 2, color = "black", family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
pM8t
ggsave("fig11_posterior_t_M8.tiff", pM8t, width = 6, height = 5, dpi = 150)
