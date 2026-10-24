#====================================================================
# Individual-level PPC Correlation Scatter Plots
# (Observed vs. Predicted for Accuracy & Correct RT)
#====================================================================
rm(list = ls())

library(tidyverse)
library(ggplot2)
library(scales)
library(conflicted)
library(showtext)
library(stringr)

#Set working directory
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

conflicts_prefer(dplyr::filter)
conflicts_prefer(dplyr::select)

# data(pcc_aggregated)
data <- read_csv("ppc_data_trial_M6.csv")


# factor
data <- data %>%
  mutate(
    subj_idx = as.factor(subj_idx),
    noise_level = noise_level %>% 
      recode("Clear" = "None") %>% 
      factor(levels = c("None", "Medium", "High")),
    repeat_type = factor(repeat_type, levels = c("Control", "Satiation")),
    condition_label = paste(str_to_title(repeat_type), str_to_title(noise_level), sep = " - ")
  )

#Subject-level summary
subject_data <- data %>%
  # rt
  mutate(rt_obs_abs = abs(rt_obs)) %>%
  #group
  group_by(subj_idx, repeat_type, noise_level, condition_label) %>%
  summarise(
    # Accuracy 
    Obs_Acc  = mean(response_obs, na.rm = TRUE),
    Pred_Acc = mean(ppc_acc_mean, na.rm = TRUE),
    # Correct RT
    Obs_RT   = mean(rt_obs_abs[response_obs == 1], na.rm = TRUE),
    Pred_RT  = mean(ppc_rt_mean, na.rm = TRUE),
    .groups  = "drop"
  ) %>%
  drop_na()


color_fit   <- "#F4A6C1"
color_pt    <- "#56B4E9"
font_family <- "Arial"

#correlation
calculate_stats_label <- function(df, obs_col, pred_col) {
  df %>%
    group_by(condition_label) %>%
    summarise(
      r = cor(.data[[obs_col]], .data[[pred_col]], use = "complete.obs"),
      p = cor.test(.data[[obs_col]], .data[[pred_col]])$p.value,
      rmse = sqrt(mean((.data[[obs_col]] - .data[[pred_col]])^2, na.rm = TRUE)),
      .groups = "drop"
    ) %>%
    mutate(
      p_text = ifelse(p < 0.001, "p < .001", sprintf("p = %.3f", p)),
      stat_label = sprintf("r = %.3f\n%s\nRMSE = %.2f", r, p_text, rmse)
    )
}

#plot
create_scatter_plot <- function(data, obs_col, pred_col, metric_name, unit = "") {
  
  all_vals <- c(data[[obs_col]], data[[pred_col]])
  min_val  <- min(all_vals, na.rm = TRUE)
  max_val  <- max(all_vals, na.rm = TRUE)
  padding  <- (max_val - min_val) * 0.1
  lims     <- c(min_val - padding, max_val + padding)
  
  stats_data <- calculate_stats_label(data, obs_col, pred_col)
  
  p <- ggplot(data, aes(x = .data[[obs_col]], y = .data[[pred_col]])) +
    
    geom_abline(intercept = 0, slope = 1,
                color = "gray60", linetype = "dashed", linewidth = 1) +
    
    geom_smooth(method = "lm", se = FALSE,
                color = color_fit, linewidth = 2) +
    
    geom_point(shape = 21, fill = "white",
               color = color_pt, size = 2,
               stroke = 1.2, alpha = 0.8) +
    
    geom_text(
      data = stats_data,
      aes(x = -Inf, y = Inf, label = stat_label),
      hjust = -0.03, vjust = 1.2,
      size = 10, fontface = "bold",
      family = font_family,
      lineheight = 0.9,
      inherit.aes = FALSE
    ) +
    
    facet_wrap(~ condition_label, nrow = 2) +
    
    coord_fixed(ratio = 1, xlim = lims, ylim = lims, clip = "off") +
    
    labs(
      x = sprintf("Observed %s %s", metric_name, unit),
      y = sprintf("Predicted %s %s", metric_name, unit),
      title = sprintf("Correlation analysis(%s)", metric_name)
    ) +
    
    theme_minimal(base_size = 14, base_family = font_family) +
    theme(
      panel.grid = element_blank(),
      
      panel.border = element_rect(color = "black", fill = NA, linewidth = 0.8),
      axis.line = element_blank(),
      
      axis.title = element_text(size = 50, face = "bold"),
      axis.text  = element_text(size = 30, color = "black"),
      
      axis.ticks = element_line(color = "black"),
      axis.ticks.length = unit(0.15, "cm"),
      
      strip.text = element_text(size = 30, face = "bold"),
      
      plot.title = element_text(size = 50, face = "bold", hjust = 0.5),
      
      plot.margin = unit(c(1.5, 1.5, 1.5, 1.5), "cm"),
      legend.position = "none"
    )
  
  return(p)
}

#save
p_rt <- create_scatter_plot(subject_data, "Obs_RT", "Pred_RT", "RT", "(s)")
p_rt
ggsave("fig_rt_scatter_M6.tiff", p_rt,
       width = 15, height = 12, dpi = 150, bg= "white", compression = "lzw")

p_acc <- create_scatter_plot(subject_data, "Obs_Acc", "Pred_Acc", "Accuracy", "")
ggsave("fig_acc_scatter_M6.tiff", p_acc,
       width = 15, height = 12, dpi = 150, bg= "white",compression = "lzw")


#################################3
#overall
# --- 1. Calculate Statistics for Pooled Data ---
calculate_overall_stats <- function(df, obs_col, pred_col) {
  df %>%
    summarise(
      r = cor(.data[[obs_col]], .data[[pred_col]], use = "complete.obs"),
      p = cor.test(.data[[obs_col]], .data[[pred_col]])$p.value,
      rmse = sqrt(mean((.data[[obs_col]] - .data[[pred_col]])^2, na.rm = TRUE)),
      .groups = "drop"
    ) %>%
    mutate(
      p_text = ifelse(p < 0.001, "p < .001", sprintf("p = %.3f", p)),
      stat_label = sprintf("r = %.3f\n%s\nRMSE = %.2f", r, p_text, rmse)
    )
}

# Create Scatter Plot for Pooled Data ---
create_overall_scatter_plot <- function(data, obs_col, pred_col, metric_name, unit = "") {
  
  all_vals <- c(data[[obs_col]], data[[pred_col]])
  min_val  <- min(all_vals, na.rm = TRUE)
  max_val  <- max(all_vals, na.rm = TRUE)
  padding  <- (max_val - min_val) * 0.1
  lims     <- c(min_val - padding, max_val + padding)
  
  overall_stats <- calculate_overall_stats(data, obs_col, pred_col)
  
  p <- ggplot(data, aes(x = .data[[obs_col]], y = .data[[pred_col]])) +
    geom_abline(intercept = 0, slope = 1,
                color = "gray60", linetype = "dashed", linewidth = 1) +
    geom_smooth(method = "lm", se = FALSE,
                color = color_fit, linewidth = 2) +
    geom_point(shape = 21, fill = "white",
               color = color_pt, size = 3,
               stroke = 1.2, alpha = 0.6) +
    geom_text(
      data = overall_stats,
      aes(x = -Inf, y = Inf, label = stat_label),
      hjust = -0.05, vjust = 1.2,
      size = 12, fontface = "bold",
      family = font_family,
      lineheight = 0.9,
      inherit.aes = FALSE
    ) +
    coord_fixed(ratio = 1, xlim = lims, ylim = lims, clip = "off") +
    
    labs(
      x = sprintf("Observed %s %s", metric_name, unit),
      y = sprintf("Predicted %s %s", metric_name, unit),
      title = sprintf("Correlation Analysis(%s)", metric_name)
    ) +
    
    theme_minimal(base_size = 14, base_family = font_family) +
    theme(
      panel.grid = element_blank(),
      
      panel.border = element_blank(), 
      axis.line = element_line(color = "black", linewidth = 1), 
      # ------------------------------------------
      
      axis.title = element_text(size = 45, face = "bold"),
      axis.text  = element_text(size = 30, color = "black"),
      axis.ticks = element_line(color = "black"),
      axis.ticks.length = unit(0.2, "cm"),
      plot.title = element_text(size = 45, face = "bold", hjust = 0.5),
      plot.margin = unit(c(1.5, 1.5, 1.5, 1.5), "cm")
    )
  
  return(p)
}

#  RT 
p_rt_overall <- create_overall_scatter_plot(subject_data, "Obs_RT", "Pred_RT", "RT", "(s)")
print(p_rt_overall)
ggsave("fig_rt_overall_M6.tiff", p_rt_overall,
       width = 10, height = 10, dpi = 150, bg = "white", compression = "lzw")

#  Accuracy 
p_acc_overall <- create_overall_scatter_plot(subject_data, "Obs_Acc", "Pred_Acc", "Accuracy", "")
ggsave("fig_acc_overall_M6.tiff", p_acc_overall,
       width = 10, height = 10, dpi = 150, bg = "white", compression = "lzw")
