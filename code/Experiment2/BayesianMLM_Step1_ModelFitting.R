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
##################################
#--read data
data<- read_xlsx("preprocessed_data.xlsx")

#--specification of model
m1 <- correctness ~ 1 + noise_level * repeat_type + (1 + noise_level * repeat_type | subjID)# full, random slopes for subjID

##################################
## Default priors
my_priors_default <- c(
  # Global fixed effects prior (weakly informative)
  prior(cauchy(0, 1/sqrt(2)), class = b)
)

#--plot priors
# the default priors for b are flat (uninformative prior)
# we could set the priors to be a cauchy prior with
# a mean of 0 and a scale parameter of 1/sqrt(2), which is
# a weakly informative prior for a coef parameter.

curve(dcauchy(x, location=0, scale=1/sqrt(2), log = F), 
      xlim = c(-6, 6), col = "blue", frame = FALSE, 
      xlab = "Effect Size", ylab = "Density", 
      lwd = 3, main = "Prior on coef parameter")

##################################
#--how many cores
logical_cores <- detectCores()
physical_cores <- detectCores(logical = FALSE)

print(paste("Logical cores (total):", logical_cores))
print(paste("Physical cores:", physical_cores))
# the cores are logical cores in brm()
##################################
#--Model fitting
# specification of MCMC parameters
n_Burnin <- 1000
n_Iter <- 5000
n_Chains <- 4
n_cores <- 4

# Model-1: make sure sample_prior = 'only' is cancelled
model.Iter.noItem <- brm(
  data = data,
  formula = m1, 
  family = bernoulli(link = "logit"), 
  prior = my_priors_default,
  iter = n_Iter, 
  warmup = n_Burnin, 
  chains = n_Chains, 
  cores = n_cores, 
  seed = 1,
  control = list(adapt_delta = 0.85, max_treedepth = 12),
  backend = "rstan",
  save_pars = save_pars(all = TRUE)
)

# Compute and print elapsed runtime
brms:::elapsed_time(model.Iter.noItem)

# save the fitted model
save(model.Iter.noItem, file = "model.Iter.noItem.rda")
