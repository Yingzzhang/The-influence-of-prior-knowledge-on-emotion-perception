rm(list=ls())
#package
library(readr)
library(ggplot2)
library(dplyr)
library(Rmisc)
library(showtext)

#Arial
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

#Set working directory
projectDir = "D:\\ck_emotion_manipulations"
analysisDir = paste(projectDir,"\\Analysis\\HDDM",sep = "")
scriptDir = paste(projectDir,"\\Scripts\\HDDM",sep = "")

setwd(analysisDir)

#read data
data_ppc_M6 <- read_csv("ppc_data_trial_m6.csv")
print(colnames(data_ppc_M6))

#factor
data_ppc_M6 <- data_ppc_M6 %>%
  mutate(
    repeat_type = as.factor(repeat_type),
    noise_level = recode(noise_level, "Clear" = "None"),
    noise_level = factor(noise_level, levels = c("None", "Medium", "High"))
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
            position = position_dodge(width = 0.3), linewidth = 1.2, alpha = 0.9) +
  geom_point(data = datac_ppc_M6, aes(group = repeat_type),  
             size = 2, shape = 21, fill = "white",
             position = position_dodge(width = 0.3), stroke = 1.2) +
  geom_errorbar(data = datac_ppc_M6, 
                aes(ymin = ppc_acc_subj_mean - se, ymax = ppc_acc_subj_mean + se, 
                    group = repeat_type),  
                position = position_dodge(width = 0.3), width = 0.15, 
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
    legend.position = "right",  
    legend.box.margin = margin(l = 12),
    legend.title = element_blank(),
    legend.text = element_text(size = 25),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5, vjust = 2, color = "black", family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
print(p_ppc_M6)

ggsave("fig_ppc_accuracy_M6.tiff", p_ppc_M6, width = 7, height = 5, dpi = 150)

########################
data_ppc_M8 <- read_csv("ppc_data_trial_m8.csv")
print(colnames(data_ppc_M8))

#factor
data_ppc_M8 <- data_ppc_M8 %>%
  mutate(
    repeat_type = as.factor(repeat_type),
    noise_level = recode(noise_level, "Clear" = "None"),
    noise_level = factor(noise_level, levels = c("None", "Medium", "High"))
  )

# mean+SE
data_ppc_subj_M8 <- data_ppc_M8 %>%
  dplyr::group_by(subj_idx, repeat_type, noise_level) %>% 
  dplyr::summarise(
    ppc_acc_subj_mean = mean(ppc_acc_mean, na.rm = TRUE)
  ) %>%
  dplyr::ungroup()

datac_ppc_M8 <- summarySEwithin(
  data = data_ppc_subj_M8, 
  measurevar = "ppc_acc_subj_mean", 
  betweenvars = NULL,
  withinvars = c("repeat_type", "noise_level"), 
  idvar = "subj_idx"
)
print(datac_ppc_M8)

#plot
datac_ppc_M8$noise_level <- factor(datac_ppc_M8$noise_level, levels = c("None", "Medium", "High"))
p_ppc_M8 <- ggplot(data = data_ppc_M8, aes(x = noise_level, y = ppc_acc_subj_mean, color = repeat_type)) +
  
  geom_line(data = datac_ppc_M8, aes(group = repeat_type, linetype = repeat_type),  
            position = position_dodge(width = 0.3), linewidth = 1.2, alpha = 0.9) +
  geom_point(data = datac_ppc_M8, aes(group = repeat_type),  
             size = 2, shape = 21, fill = "white",
             position = position_dodge(width = 0.3), stroke = 1.2) +
  geom_errorbar(data = datac_ppc_M8, 
                aes(ymin = ppc_acc_subj_mean - se, ymax = ppc_acc_subj_mean + se, 
                    group = repeat_type),  
                position = position_dodge(width = 0.3), width = 0.15, 
                linewidth = 1, color = "gray40") +
  scale_y_continuous(limits = c(0.45, 0.85), breaks = seq(0.45, 0.85, 0.1),
                     expand = expansion(mult = 0.02)) +
  scale_color_manual(values = c("#56B4E9", "#F4A6C1")) +
  scale_linetype_manual(values = c("solid", "solid")) +
  labs(x = "Noise Level", y = "Predicted Accuracy", title = "Accuracy(M8)") +
  theme_minimal(base_size = 14, base_family = "Arial") +
  theme(
    panel.grid = element_blank(), 
    axis.title = element_text(size = 35, face = "bold", color = "black", family = "Arial"),
    axis.text  = element_text(size = 25, color = "black", family = "Arial"),
    axis.ticks = element_line(color = "black", linewidth = 0.5),
    axis.ticks.length = unit(0.1, "cm"),
    axis.line  = element_line(color = "black", linewidth = 0.8),
    legend.position = "right",  
    legend.box.margin = margin(l = 12),
    legend.title = element_blank(),
    legend.text = element_text(size = 25),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = "white"),
    plot.title = element_text(size = 35, face = "bold", hjust = 0.5, vjust = 2, color = "black", family = "Arial"),
    plot.margin = unit(c(1, 1, 1, 1), "cm")
  )
print(p_ppc_M8)

ggsave("fig_ppc_accuracy_M8.tiff", p_ppc_M8, width = 7, height = 5, dpi = 150)
