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

#############################
###observed data
# Load data
# HDDM_data_trial.xlsx contains the combined trial-level data from Experiments 2 and 3.
# hddm_ready_data.csv is the preprocessed version of this dataset (see the preprocessing section in HDDM_Step1_modelfitting.ipynb).
# The model fitting below uses the preprocessed dataset.

data_full_subj <- read_csv("hddm_ready_data.csv")

data_full_subj <- data_full_subj %>%
  mutate(noise_level = fct_recode(as.factor(noise_level), "None" = "Clear"))

#######################
# Accuracy plot(x=noise_level)
data_full_subj$repeat_type <- as.factor(data_full_subj$repeat_type)
data_full_subj$noise_level <- as.factor(data_full_subj$noise_level)

datac <- summarySEwithin(data = data_full_subj, measurevar="response", betweenvars = NULL,
                             withinvars=c("repeat_type","noise_level"), idvar="subj_idx")
datac
datac$noise_level <- factor(datac$noise_level, levels = c("None", "Medium", "High"))
data_full_subj$noise_level <- factor(data_full_subj$noise_level, levels = c("None", "Medium", "High"))

# --- Plot Accuracy without Legend ---
p1 <- ggplot(data = data_full_subj, aes(x = noise_level, y = response, color = repeat_type)) +
  geom_line(data = datac, aes(group = repeat_type, linetype = repeat_type),  
            position = position_dodge(width = 0.1), linewidth = 1.2, alpha = 0.9) +
  geom_point(data = datac, aes(group = repeat_type),  
             size = 2, shape = 21, fill = "white",
             position = position_dodge(width = 0.1), stroke = 1.2) +
  geom_errorbar(data = datac, 
                aes(ymin = response - se, ymax = response + se, 
                    group = repeat_type),  
                position = position_dodge(width = 0.1), width = 0.15,  
                linewidth = 1, color = "gray40") +
  scale_y_continuous(limits = c(0.45, 0.85), breaks = seq(0.45, 0.85, 0.1),
                     expand = expansion(mult = 0.02)) +
  scale_color_manual(values = c("#56B4E9", "#F4A6C1")) +
  scale_linetype_manual(values = c("solid", "solid")) +
  labs(x = "Noise Level", y = "Accuracy", title = "Experiment 2 & 3") +
  theme_minimal(base_size = 14, base_family = "Arial") +
  theme(
    panel.grid = element_blank(), 
    axis.title = element_text(size = 35, face = "bold", color = "black", family = "Arial"),
    axis.text  = element_text(size = 25, color = "black", family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line  = element_line(color = "black", linewidth = 0.8),
    # --- Legend removed here ---
    legend.position = "none", 
    # --------------------------
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5, vjust = 2, color = "black", family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )

p1
ggsave("fig1_accuracy_2&3.tiff", p1,width =6, height = 5, dpi = 150)

#################################
# RT plot(x = noise_level)
data_full_subj$repeat_type <- as.factor(data_full_subj$repeat_type)
data_full_subj$noise_level <- as.factor(data_full_subj$noise_level)
datac_rt <- summarySEwithin(
  data = data_full_subj,
  measurevar = "rt",
  betweenvars = NULL,
  withinvars = c("repeat_type","noise_level"),
  idvar = "subj_idx"
)

datac_rt$noise_level <- factor(datac_rt$noise_level, levels = c("None", "Medium", "High"))
data_full_subj$noise_level <- factor(data_full_subj$noise_level, levels = c("None", "Medium", "High"))

p2 <- ggplot(data = data_full_subj, aes(x = noise_level, y = rt, color = repeat_type)) +
  geom_line(
    data = datac_rt,
    aes(group = repeat_type, linetype = repeat_type),
    position = position_dodge(width = 0.3),
    linewidth = 1.2,
    alpha = 0.9
  ) +
  geom_point(
    data = datac_rt,
    aes(group = repeat_type),
    size = 2,
    shape = 21,
    fill = "white",
    position = position_dodge(width = 0.3),
    stroke = 1.2
  ) +
  geom_errorbar(
    data = datac_rt,
    aes(
      ymin = rt - se,
      ymax = rt + se,
      group = repeat_type
    ),
    position = position_dodge(width = 0.3),
    width = 0.15,
    linewidth = 1,
    color = "gray40"
  ) +
  scale_y_continuous(
    limits = c(2.5, 3.0),
    breaks = seq(2.5, 3.0, 0.1),
    expand = expansion(mult = 0.02)
  )+
  scale_color_manual(values = c("#56B4E9", "#F4A6C1")) +
  scale_linetype_manual(values = c("solid", "solid")) +
  labs(
    x = "Noise Level",
    y = "Reaction Time (ms)",
    title = "Experiment 2 & 3"
  ) +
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
    plot.title = element_text(size = 35, face = "bold",
                              hjust = 0.5, vjust = 2,
                              color = "black", family = "Arial"),
    
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
p2 
ggsave("fig2_RT_2&3.tiff",p2,width = 6,height = 5,dpi = 150)


########################################
####ppc_data
data_ppc_M6 <- read_csv("ppc_data_trial_m6.csv")
print("原始数据列名：")
print(colnames(data_ppc_M6))

#factor
data_ppc_M6 <- data_ppc_M6 %>%
  mutate(
    repeat_type = as.factor(repeat_type),
    noise_level = fct_recode(as.factor(noise_level), None = "Clear"),
    noise_level = fct_relevel(noise_level, "None", "Medium", "High")
  )

# mean+SE
data_ppc_subj_M6 <- data_ppc_M6 %>%
  dplyr::group_by(subj_idx, repeat_type, noise_level) %>% 
  dplyr::summarise(
    ppc_acc_subj_mean = mean(ppc_acc_mean, na.rm = TRUE)
  ) %>%
  dplyr::ungroup()

datac_ppc_M6 <- summarySEwithin(
  data = data_ppc_subj_M6, 
  measurevar = "ppc_acc_subj_mean", 
  betweenvars = NULL,
  withinvars = c("repeat_type", "noise_level"), 
  idvar = "subj_idx"
)
print(datac_ppc_M6)

#plot
datac_ppc_M6$noise_level <- factor(datac_ppc_M6$noise_level, levels = c("None", "Medium", "High"))
p_ppc_M6 <- ggplot(data = data_ppc_M6, aes(x = noise_level, y = ppc_acc_subj_mean, color = repeat_type)) +
  
  geom_line(data = datac_ppc_M6, aes(group = repeat_type, linetype = repeat_type),  
            position = position_dodge(width = 0.1), linewidth = 1.2, alpha = 0.9) +
  geom_point(data = datac_ppc_M6, aes(group = repeat_type),  
             size = 2, shape = 21, fill = "white",
             position = position_dodge(width = 0.1), stroke = 1.2) +
  geom_errorbar(data = datac_ppc_M6, 
                aes(ymin = ppc_acc_subj_mean - se, ymax = ppc_acc_subj_mean + se, 
                    group = repeat_type),  
                position = position_dodge(width = 0.1), width = 0.15, 
                linewidth = 1, color = "gray40") +
  scale_y_continuous(limits = c(0.45, 0.85), breaks = seq(0.45, 0.85, 0.1),
                     expand = expansion(mult = 0.02)) +
  scale_color_manual(values = c("#56B4E9", "#F4A6C1")) +
  scale_linetype_manual(values = c("solid", "solid")) +
  labs(x = "Noise Level", y = "Predicted Accuracy", title = "Accuracy(M6)") +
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
print(p_ppc_M6)

ggsave("fig_ppc_accuracy_M6.tiff", p_ppc_M6, width = 6, height = 5, dpi = 150)


# Difference plot (predicted vs. observed)
########################################
#### ===== OBSERVED DATA =====
########################################
data_obs_subj_M6 <- data_ppc_M6 %>%
  group_by(subj_idx, repeat_type, noise_level) %>%
  summarise(
    acc = mean(response_obs, na.rm = TRUE)
  ) %>%
  ungroup()

# Pivot to wide format + calculate difference
subj_wide_obs_M6 <- data_obs_subj_M6 %>%
  pivot_wider(
    id_cols = c(subj_idx, noise_level),
    names_from = repeat_type,
    values_from = acc
  ) %>%
  mutate(diff = Control - Satiation)

# Calculate within-subject SE
datac_diff_obs_M6 <- summarySEwithin(
  data = subj_wide_obs_M6,
  measurevar = "diff",
  withinvars = "noise_level",
  idvar = "subj_idx"
)

datac_diff_obs_M6$source <- "Observed"

########################################
#### ===== Predicted data =====
########################################
data_ppc_subj_M6 <- data_ppc_M6 %>%
  group_by(subj_idx, repeat_type, noise_level) %>%
  summarise(
    acc = mean(ppc_acc_mean, na.rm = TRUE)
  ) %>%
  ungroup()

# Pivot to wide format + calculate difference
subj_wide_ppc_M6 <- data_ppc_subj_M6 %>%
  pivot_wider(
    id_cols = c(subj_idx, noise_level),
    names_from = repeat_type,
    values_from = acc
  ) %>%
  mutate(diff = Control - Satiation)

# Calculate within-subject SE
datac_diff_ppc_M6 <- summarySEwithin(
  data = subj_wide_ppc_M6,
  measurevar = "diff",
  withinvars = "noise_level",
  idvar = "subj_idx"
)

datac_diff_ppc_M6$source <- "Predicted"

########################################
#### Combine data
########################################
datac_combined <- bind_rows(datac_diff_obs_M6, datac_diff_ppc_M6)

# Factor ordering (ensures consistent plotting order)
datac_combined$noise_level <- factor(
  datac_combined$noise_level,
  levels = c("None", "Medium", "High")
)

########################################
#### Plotting (Observed vs Predicted)
########################################
p_combined <- ggplot() +
  
  # Draw Predicted first (bottom layer)
  geom_line(
    data = subset(datac_combined, source == "Predicted"),
    aes(x = noise_level, y = diff, group = source, color = source),
    linewidth = 1.2, alpha = 0.9
  ) +
  geom_point(
    data = subset(datac_combined, source == "Predicted"),
    aes(x = noise_level, y = diff, color = source),
    size = 2, shape = 21, fill = "white", stroke = 1.2
  ) +
  geom_errorbar(
    data = subset(datac_combined, source == "Predicted"),
    aes(x = noise_level, ymin = diff - se, ymax = diff + se, color = source),
    width = 0.08, linewidth = 0.8
  ) +
  
  # Draw Observed next (top layer)
  geom_line(
    data = subset(datac_combined, source == "Observed"),
    aes(x = noise_level, y = diff, group = source, color = source),
    linewidth = 1.2, alpha = 0.9
  ) +
  geom_point(
    data = subset(datac_combined, source == "Observed"),
    aes(x = noise_level, y = diff, color = source),
    size = 2, shape = 21, fill = "white", stroke = 1.2
  ) +
  geom_errorbar(
    data = subset(datac_combined, source == "Observed"),
    aes(x = noise_level, ymin = diff - se, ymax = diff + se, color = source),
    width = 0.08, linewidth = 0.8
  ) +
  
  scale_color_manual(values = c(
    "Observed" = "#F28E8E",
    "Predicted" = "#7FB3FF"
  )) +
  
  scale_x_discrete(expand = expansion(mult = c(0.2, 0.2))) +
  scale_y_continuous(
    limits = c(-0.06, 0.06),
    breaks = seq(-0.06, 0.06, 0.02),
    expand = expansion(mult = 0.02)
  ) +
  
  labs(
    x = "Noise Level",
    y = "Control - Satiation",
    title = "Accuracy"
  ) +
  
  theme_minimal(base_size = 14) +
  theme(
    panel.grid = element_blank(),
    axis.title = element_text(size = 35, face = "bold", color = "black", family = "Arial"),
    axis.text  = element_text(size = 25, color = "black", family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line = element_line(color = "black", linewidth = 0.8),
    legend.position = "top",
    legend.title = element_blank(),
    legend.text = element_text(size = 20),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold",
                              hjust = 0.5, vjust = 2,
                              color = "black", family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )

print(p_combined)

ggsave("fig_diff_obs&predicted.tiff", p_combined, width = 6, height = 5, dpi = 150)