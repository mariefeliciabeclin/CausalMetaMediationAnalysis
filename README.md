# IPD-MMA

**IPD-MMA** is a Python package for **Individual Patient Data Meta-Analysis (IPD-MA)** of mediation effects across multiple randomized trials or observational studies.

It provides tools to estimate and **transport causal mediation effects**, in particular the **Natural Indirect Effect (NIE)**, across heterogeneous populations.  
The package supports binary, continuous, and survival outcomes, allows for flexible mediator types, and handles missing data (under MAR assumptions) as well as right censoring.



## Overview

When combining multiple studies, results often vary because of differences in **treatment implementation** and **population characteristics**.  

**IPD-MMA** accounts for these differences and enables estimation of mediation effects in a **target population**, while capturing heterogeneity across studies.

We rely on standard mediation notation:
- $Y(a,k, m)$: outcome under treatment $a$ from the study $k$ and mediator $m$  
- $M(a, p)$: mediator under treatment $a$ from the study $p$

This framework is extended to multiple studies by allowing these quantities to vary across study settings.
We estimate mediation effects in a target population by combining information from multiple studies.
The NIE is estimated on the **risk difference scale** : $NIE(a) = \mathbb{E}[Y(a,k, M(1,p)) - Y(a,k, M(0,p)) \mid j]$

Mediation effects are first estimated across studies and then combined to obtain:
- a **summary effect** in the target population,  
- insight into **heterogeneity across studies**.

### Methods Implemented

- G-computation (G-formula)  
- Inverse Probability Weighting (IPW)  
- Inverse Probability of Censoring Weighting (IPCW) (survival)  
- One-step estimator  
- Targeted Maximum Likelihood Estimation (TMLE)

Available models for nuisance parameters include linear regression, logistic regression, splines, decision trees, and random forests. A custom model can also be implemented by editing the `config.py`.


## References

- Vo, T.T. & Vansteelandt, S. (2022)  
- Dahabreh, I.J. et al. (2023)  



## Authors

Marie-Félicia Beclin, Tat-Thang Vo  
*Epilogy Research Group, Université Paris-Est Créteil (Inserm U955)*  
