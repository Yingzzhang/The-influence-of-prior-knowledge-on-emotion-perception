
# Set working directory
rm(list=ls())

projectDir = "D:\\ck_emotion_manipulations" # change this line to run on your own computer
dataDir = paste(projectDir,"\\Data\\Raw_Data\\Experiment2\\formal data",sep = "")
analysisDir = paste(projectDir,"\\Analysis\\Experiment2",sep = "")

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
library(viridis)  
library(showtext)

##################################
#--load data
data<- read_xlsx("preprocessed_data_trial.xlsx")
load("model.Iter.noItem.rda")

##################################
#--define ROPE
# 1. Define minimum important difference of predicted probability (Δp) ----
# Set based on domain knowledge, These are example values
delta_p <- 0.005  # 0.5% change in accuracy considered practically meaningless

# 2. Calculate the ROPE half-width on the logit scale
# We use a baseline probability (typically 0.5 for maximum sensitivity) 
# to transform the probability delta into log-odds units.
base_p <- 0.5
logit_change <- abs(qlogis(base_p + delta_p) - qlogis(base_p))
rope_half_width <- logit_change

# 3. Establish the ROPE interval (applied to all coefficients)
ROPE <- c(-rope_half_width, rope_half_width)
print(paste("ROPE for all coefficients: [", round(ROPE[1], 4), ",", round(ROPE[2], 4), "]"))

rope_low = ROPE[1]
rope_high = ROPE[2]

#################################
## HDI + ROPE
## 89% based on McElreath (2020)
hdi_89 <- bayestestR::hdi(model.Iter.noItem, ci = 0.89) %>%
  as_tibble() %>%
  select(Parameter, CI_low, CI_high) %>%
  rename(
    hdi_89_low = CI_low,
    hdi_89_high = CI_high
  )

hdi_95 <- bayestestR::hdi(model.Iter.noItem, ci = 0.95) %>%
  as_tibble() %>%
  select(Parameter, CI_low, CI_high) %>%
  rename(
    hdi_low = CI_low,
    hdi_high = CI_high
  )
# --- Merge posterior summary with HDIs ---
para_vals <- posterior_summary(model.Iter.noItem) %>%
  as_tibble(rownames = "Parameter") %>%
  left_join(hdi_89, by = "Parameter") %>%
  left_join(hdi_95, by = "Parameter")

# --- Keep only fixed effects (b_*) and clean names ---
fix_eff <- para_vals %>%
  filter(str_starts(Parameter, "b_")) %>%
  mutate(
    Parameter = str_remove(Parameter, "^b_"),
    Parameter = str_replace(Parameter,
                            "repeat_typeSatiation",
                            "repeat_type"))
# --- Keep target effects and sort ---
eff_names <- c(
  "Intercept",
  "noise_levelMedium",
  "noise_levelNone",
  "repeat_type",
  "noise_levelMedium:repeat_type",
  "noise_levelNone:repeat_type"
)

fix_eff <- fix_eff %>%
  filter(Parameter %in% eff_names) %>%
  arrange(factor(Parameter, levels = eff_names))

# --- Create publication-ready labels ---
fix_eff <- fix_eff %>%
  mutate(
    Label = case_when(
      Parameter == "Intercept" ~ "Noise(High)",
      Parameter == "noise_levelMedium" ~ "Noise(Medium)",
      Parameter == "noise_levelNone" ~ "Noise(None)",
      Parameter == "repeat_type" ~ "Repeat(Satiation)",
      Parameter == "noise_levelMedium:repeat_type" ~ "Noise(Medium) × Repeat",
      Parameter == "noise_levelNone:repeat_type" ~ "Noise(None) × Repeat"
    )
  )

# --- Final formatting ---
fixed_effects <- fix_eff %>%
  mutate(
    Estimate = round(Estimate, 2),
    hdi_89_low = ifelse((hdi_89_high - hdi_89_low) > 0.02,
                        hdi_89_low, NA),
    hdi_89_high = ifelse((hdi_89_high - hdi_89_low) > 0.02,
                         hdi_89_high, NA),
    `95% HDI` = paste(
      format(round(hdi_low, 2), nsmall = 2),
      "to",
      format(round(hdi_high, 2), nsmall = 2)
    )
  )

str(fixed_effects)

# Assuming you have defined:
# rope_low = lower bound of ROPE
# rope_high = upper bound of ROPE
# fixed_effects dataframe with Parameter, Estimate, hdi_89_low, hdi_89_high columns

classification_table <- fixed_effects %>%
  mutate(
    # Classify based on ROPE and 89% HDI
    Significance = case_when(
      # Entire HDI above ROPE -> Positive effect
      hdi_89_low > rope_high ~ "Significant Positive",
      
      # Entire HDI below ROPE -> Negative effect
      hdi_89_high < rope_low ~ "Significant Negative",
      
      # Entire HDI inside ROPE -> Trivial effect
      hdi_89_low >= rope_low & hdi_89_high <= rope_high ~ "Trivial",
      
      # HDI overlaps ROPE -> Inconclusive
      TRUE ~ "Inconclusive"
    ),
    
    # Create formatted HDI string
    `89% HDI` = paste(
      format(round(hdi_89_low, 2), nsmall = 2),
      "to",
      format(round(hdi_89_high, 2), nsmall = 2)
    )
  ) %>%
  select(Label, Estimate, `89% HDI`, Significance)

# View the resulting table
print(classification_table)

# ==============================
# table
# ==============================
library(flextable)
library(officer)
library(stringr)
if ("Label" %in% colnames(classification_table)) {
  classification_table <- classification_table %>%
    rename(Parameter = Label)
}

# ===================================
# Step 1: Format 89% HDI as [lower, upper] and select relevant columns
# ===================================
classification_table <- classification_table %>%
  mutate(`89% HDI` = paste0("[", str_replace_all(`89% HDI`, "\\s+to\\s+", ", "), "]")) %>%
  select(Parameter, Estimate, `89% HDI`, Significance)

# ===================================
# Step 2: Create APA-style three-line table
# ===================================
ft <- flextable(classification_table) %>%
  fontsize(size = 11, part = "all") %>%
  align(j = c("Parameter", "Estimate", "89% HDI", "Significance"), align = "center", part = "all") %>%
  bold(i = 1, part = "header") %>%               # Bold header
  hline_top(part = "header", border = fp_border(width = 1.5)) %>%      # Top line
  hline(i = 1, part = "header", border = fp_border(width = 1.5)) %>%  # Middle line (under header)
  hline_bottom(part = "body", border = fp_border(width = 1.5)) %>%     # Bottom line
  autofit()  # Adjust column widths automatically

# ===================================
# Step 3: Save table to Word
# ===================================
doc <- read_docx() %>%
  body_add_flextable(ft)
ft
print(doc, target = "HDI_Value_Table.docx")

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

# Precompute number of parameters for ROPE rectangle
n_params <- length(eff_names)
rope_data <- data.frame(
  xmin = rope_low,
  xmax = rope_high,
  ymin = 0.5,
  ymax = n_params + 0.5
)
color_palette <- c("#DDA0DD","#00BFC4","#F1948A",
                   "#52BE80", "#F5B041",  "#56B4E9"
)
fixed_effects$Label <- factor(fixed_effects$Label,
                              levels = fix_eff$Label)

p1 <- ggplot(data = fixed_effects, 
             aes(x = Estimate, 
                 y = factor(Label, levels = fix_eff$Label))) +
  geom_rect(data = rope_data,
            aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
            fill = "#2c3e50", alpha = 0.1, inherit.aes = FALSE) +
  geom_vline(xintercept = 0, color = '#e74c3c', linetype = 'dashed', linewidth = 0.8) +
  geom_errorbarh(aes(xmin = hdi_89_low, xmax = hdi_89_high), 
                 height = 0.3, color = "#34495e", linewidth = 1.2) +
  geom_point(aes(fill = Label), 
             size = 4.5, shape = 21, color = "black", stroke = 0.8) +
  scale_fill_manual(values = color_palette) +
  scale_x_continuous(
    limits = c(-0.4, 2), 
    breaks = seq(-0.4, 2, by = 0.4), 
    expand = c(0, 0),
    name = "Parameter values"
  ) +
  labs(#x = "Parameter values", 
       y = NULL,
       title = "Parameter Estimates with 89% HDI") +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = 'none',
    panel.grid.major.x = element_line(color = "grey92"),
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    axis.line.x = element_line(color = "grey80"),
    axis.ticks.x = element_line(color = "grey80"),
    plot.title = element_text(hjust = 0.5, face = "bold",size =60, margin = margin(b = 13),family = "Arial"),
    plot.margin = margin(15, 15, 15, 15),
    axis.text.y = element_text(color = "black", size = 45, face = "bold",family = "Arial"),
    axis.text.x = element_text(color = "black", size = 45,face="bold",family = "Arial"),
    axis.title.x = element_text(margin = margin(t = 10),face="bold",size=60,family = "Arial")
  )
print(p1)

ggsave('HDI_ROPE_plot_Iter_noItem.jpg', 
       p1, width = 7, height = 5, dpi = 300, bg = "white")

###############################################################
###############################################################
# interaction_plot
posterior_samples <- as.data.frame(model.Iter.noItem)

focus_params <- posterior_samples %>% 
  select(
    `b_noise_levelMedium:repeat_typeSatiation`,
    `b_noise_levelNone:repeat_typeSatiation`
  ) %>% 
  pivot_longer(everything(), names_to = "Parameter", values_to = "Value")

focus_params$Value <- round(focus_params$Value, 3)

# Calculate 89% HDI
hdi_all <- bayestestR::hdi(model.Iter.noItem, ci = 0.89)

# # Extract HDI results for parameters of interest
hdi_results <- data.frame(
  Parameter = c("b_noise_levelMedium:repeat_typeSatiation", 
                "b_noise_levelNone:repeat_typeSatiation"),
  stringsAsFactors = FALSE
) %>% 
  mutate(
    hdi_low = sapply(Parameter, function(p) {
      ifelse(p %in% hdi_all$Parameter, 
             hdi_all$CI_low[hdi_all$Parameter == p],
             NA)
    }),
    hdi_high = sapply(Parameter, function(p) {
      ifelse(p %in% hdi_all$Parameter, 
             hdi_all$CI_high[hdi_all$Parameter == p],
             NA)
    }),
    mode = sapply(Parameter, function(p) {
      as.numeric(bayestestR::map_estimate(posterior_samples[[p]]))
    }),
    mode_label = sprintf("Mode = %.3f", mode),
    hdi_label = sprintf("89%% HDI: [%.2f, %.2f]", hdi_low, hdi_high)
  )

# Merge data
plot_data <- focus_params %>% 
  left_join(hdi_results, by = "Parameter")

####################
# Set unified color
unified_color <- "#56B4E9"
P2 <- ggplot(plot_data, aes(x = Value)) +
  # ROPE region
  annotate("rect", xmin = rope_low, xmax = rope_high, 
           ymin = -Inf, ymax = Inf, alpha = 0.15, fill = "red") +
  
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray40", linewidth = 0.5) +
  
  # Plot HDI distribution
  ggdist::stat_halfeye(
    .width = 0.89,
    alpha = 0.6,
    trim = TRUE,
    point_interval = "mode_hdi",
    slab_alpha = 0.7,
    fill = unified_color,  
    color = NA,
    slab_color = NA
  ) +
  
  # Custom HDI Interval Bar
  geom_segment(
    data = hdi_results,
    aes(x = hdi_low, xend = hdi_high, y = -0.001, yend = -0.001),
    color = "gray40",
    linewidth = 1.2
  ) +
  
  # Add mode point only
  geom_point(
    data = hdi_results,
    aes(x = mode, y = -0.001),
    color = "black",
    size = 2,
    shape = 21,
    fill = "white",
    stroke = 1.2
  ) +
  
  # Display numerical HDI values within each plot
  geom_text(
    data = hdi_results,
    aes(x = (hdi_low + hdi_high)/2, y = 0.05,
        label = sprintf("[%.2f, %.2f]", hdi_low, hdi_high)),
    size =10,
    vjust = 0.5,
    hjust = 0.5,
    color = "black"
  ) +
  scale_x_continuous(
    limits = c(-0.6, 0.8),
    breaks = c(-0.6,-0.4,-0.2,0,0.2,0.4,0.6,0.8), 
    labels = scales::number_format(accuracy = 0.1),
    expand = expansion(mult = c(0.05, 0.05))
  ) +
  
  coord_cartesian(
    ylim = c(-0.02, NA)
  ) +
  
  # Use horizontal faceting
  facet_wrap(~ Parameter, 
             ncol = 2,
             scales = "free_y",  # The y-axis can automatically adjust based on the data.
             strip.position = "top",
             labeller = as_labeller(c(
               "b_noise_levelMedium:repeat_typeSatiation" = "Noise(Medium) × Repeat",
               "b_noise_levelNone:repeat_typeSatiation" = "Noise(None) × Repeat"
             ))) +
  
  labs(
    x = "Parameter values", 
    y = NULL,
    title = "Parameter Estimates with 89% HDI"
  ) +
  
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "none",
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    
    # Facet strip style 
    strip.placement = "outside",
    strip.text = element_text(
      size = 45, 
      face = "bold",
      family = "Arial",
      hjust = 0.5,
      margin = margin(b = 10)
    ),
    strip.background = element_blank(),
    
    # panel style
    panel.border = element_rect(
      colour = "black",
      fill = NA,
      linewidth = 0.8
    ),
    panel.spacing = unit(15, "pt"),
    
    # Axis style
    axis.ticks.x = element_line(color = "black", linewidth = 0.6),
    axis.ticks.length.x = unit(0.1, "cm"),
    axis.ticks.y = element_blank(),
    axis.text.y = element_blank(),
    
    # Title style
    plot.title = element_text(
      hjust = 0.5,
      face = "bold",
      size = 60,
      family = "Arial",
      margin = margin(b = 13)
    ),
    
    # Axis text
    axis.text.x = element_text(
      size = 45, 
      face = "bold",
      family = "Arial",
      color = "black",
      margin = margin(t = 5)
    ),
    axis.title.x = element_text(
      size = 60,
      face = "bold",
      family = "Arial",
      margin = margin(t = 10)
    ),
    
    plot.margin = margin(15, 15, 15, 15)
  )

print(P2)
#save
ggsave('HDI_ROPE_plot_Iter_noItem_interaction.jpg', 
       P2, width = 7, height = 5, dpi = 300, bg = "white")
