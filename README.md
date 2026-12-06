# Malaria Audit-First Analysis Pipeline

**Thesis title:** An Audit-First Study of Public Hospital Malaria Records: Finding Data Problems and Measuring What Machine Learning Can Really Predict  

**Author:** Donald Onduso Gekonge (Student ID: 125036867)  
**Programme:** Master of Information Technology (PRJ6999E)  
**Institution:** INTI International University  
**Supervisor:** Dr. Zeyad Abdulhameed Taha Ahmed  

---

## Overview

This repository contains the reproducible Python analysis used in Chapter 4 of the thesis. The pipeline follows an **audit-first** approach:

1. Load and clean the public hospital spreadsheet  
2. Remove exact duplicate rows  
3. Screen for label leakage and near-deterministic columns  
4. Build a small feature set (season indicator, pregnancy, symptom flags)  
5. Compare Logistic Regression, Random Forest and Gradient Boosting  
6. Report cross-validated performance, ablation, baselines and feature importance  

The main empirical finding is that, after de-duplication and removal of leaked or near-deterministic fields, discrimination is moderate (pooled out-of-fold AUC about 0.79–0.80) and is dominated by a season/rainfall indicator whose provenance cannot be verified from the file. The code is intended to support transparent re-analysis, not clinical deployment.

---

## Dataset (not included)

| Item | Detail |
|------|--------|
| Source | Atoyebi et al. (2023), public hospital malaria records (Abuja, Nigeria) |
| Repository | Dryad |
| DOI | [10.5061/dryad.4xgxd25gn](https://doi.org/10.5061/dryad.4xgxd25gn) |
| File |
