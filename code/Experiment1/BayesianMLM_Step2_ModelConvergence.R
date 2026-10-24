
# Set working directory
rm(list=ls())

projectDir = "D:\\ck_emotion_manipulations" # change this line to run on your own computer
dataDir = paste(projectDir,"\\Data\\Raw_Data\\Experiment1\\formal data",sep = "")
analysisDir = paste(projectDir,"\\Analysis\\Experiment1",sep = "")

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
library(showtext)

##################################
#--Model convergence for m1
load("model.Iter.noItem.rda")
posterior_Iter_noItem <- as.array(model.Iter.noItem) 

param_names <- c("b_Intercept", "b_noise_levelMedium",
                 "b_noise_levelNone", "b_cue_typeEmotion")
param_labels <- c("Noise(High)", "Noise(Medium)",
                  "Noise(None)", "Cue(Emotion)")

variable_names <- dimnames(posterior_Iter_noItem)[[3]]
variable_names[match(param_names, variable_names)] <- param_labels
dimnames(posterior_Iter_noItem)[[3]] <- variable_names

unique_vars <- unique(dimnames(posterior_Iter_noItem)[[3]])
cat("Number of unique variables:", length(unique_vars), "\n")
cat("First 30 unique variables (including renamed ones):\n")
print(head(unique_vars, 30))

# 1. trace plots for important variables
trace_plot_Iter_noItem = mcmc_trace(
  posterior_Iter_noItem, 
  pars = param_labels,  # Selected parameters
  facet_args = list(
    ncol = 2, 
    strip.position = "left"
  )
) +
  theme(
    legend.position = "none",
    strip.text.y.left = element_text(
      size = 30,     
      face = "bold",
      margin = margin(r = 10)
    ), 
    axis.text.x = element_text(
      size = 18,
      face = "bold"
    ),
    axis.text.y = element_text(
      size = 18,
      face = "bold")
  )

print(trace_plot_Iter_noItem)
ggsave('convergence_trace_plot_Iter_noItem.png', trace_plot_Iter_noItem, width = 10, height = 9,bg = "white")

# 2. auto-correlation
acf_all <- mcmc_acf_bar(
  posterior_Iter_noItem,
  pars = param_labels,
  lags = 20
) +
  theme(
    strip.text = element_text(size = 18,face="bold"),
    plot.title = element_text(size = 18,face="bold"),      
    axis.title.x = element_text(size = 30,face="bold"),    
    axis.title.y = element_text(size = 30,face="bold"),     
    axis.text.x = element_text(size = 18,face="bold"),      
    axis.text.y = element_text(size = 18,face = "bold")       
  )
print(acf_all)
ggsave('convergence_acf_plot_Iter_noItem.jpg', acf_all, width = 10, height = 9)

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

theme_set(bayesplot::theme_default(base_family = "Arial"))

# 3. r hat 
rhats_Iter_noItem <- brms::rhat(model.Iter.noItem)

rhat_values <- brms::rhat(model.Iter.noItem)
rhat_all_params <- data.frame(
  Parameter = names(rhat_values),
  Rhat = as.vector(rhat_values)
)
rhat_all_params <- rhat_all_params[order(-rhat_all_params$Rhat), ]
#table
write.csv(rhat_all_params, "rhat_all_parameters.csv", row.names = FALSE)
print(head(rhat_all_params))

#plot
rhat_all <- mcmc_rhat(rhats_Iter_noItem) + 
  xlab("R-hat value") +
  scale_x_continuous(breaks=c(1.0, 1.01, 1.02), 
                     limits=c(1, 1.02)) +
  geom_vline(
    xintercept = 1.01,
    color = "grey70",
    linetype = "dashed"
  ) +
  theme(legend.position = "none",
        axis.text.x = element_text( size = 45, face="bold",family = "Arial" ), 
        axis.title.x = element_text( size = 50,face = "bold",family = "Arial" ),
        axis.text.y = element_blank(), 
        axis.ticks.y = element_blank(), 
        panel.background = element_rect(fill = "white", color = NA),
        plot.background = element_rect(fill = "white", color = NA) )
print(rhat_all)
ggsave('convergence_rhat_plot_Iter_noItem.png', rhat_all, width = 5, height = 4,bg = "white")

# 4. ESS
# Calculate the total sample size（not include warmup）
ess_ratios_all <- neff_ratio(model.Iter.noItem)
total_samples <- ndraws(model.Iter.noItem)
ess_values <- ess_ratios_all * total_samples
ess_all_params <- data.frame(
  Parameter = names(ess_values),
  ESS = as.vector(ess_values)
)
ess_all_params <- ess_all_params[order(ess_all_params$ESS), ]
write.csv(ess_all_params, "ess_all_parameters.csv", row.names = FALSE)
print(head(ess_all_params))

############### 
ess_ratios_selected <- neff_ratio(
  model.Iter.noItem,
  pars = param_names # Selected parameters
)
head(neff_ratio(model.Iter.noItem))
names(ess_ratios_selected) <- param_labels
total_samples <- ndraws(model.Iter.noItem)
effective_samples <- ess_ratios_selected * total_samples

ess_df <- data.frame(
  Parameter = names(effective_samples),
  ESS = effective_samples
)

ess_df$Parameter <- factor(
  ess_df$Parameter, 
  levels = c("Noise(High)", "Noise(Medium)", "Noise(None)", "Cue(Emotion)")
)

ess_sample_all <- ggplot(ess_df, aes(x = Parameter, y = ESS)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  geom_hline(yintercept = 1000, color = "red", linetype = "dashed") +
  labs(title = NULL, y = "Effective Sample Size", x = NULL) +
  coord_flip() +
  scale_y_continuous(breaks = c(0, 5000)) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid = element_blank(),
    axis.line = element_line(color = "black"),
    axis.ticks.length = unit(0.2, "cm"),
    axis.ticks = element_line(color = "black"),
    axis.text.y = element_text(size = 45, face = "bold",family = "Arial"),
    axis.text.x = element_text(size = 45, face = "bold",family = "Arial"),
    axis.title.x = element_text(size = 50, face = "bold",family = "Arial")
  )
print(ess_sample_all)
ggsave('convergence_ess_sample_plot_Iter_noItem.jpg', ess_sample_all, width = 5, height = 4)
