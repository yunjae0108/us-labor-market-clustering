# U.S. Labor Market Analysis Using Spectral Clustering

**Georgia Institute of Technology | M.S. in Analytics**  
Yunjae Hwang · ISYE 6740: Computational Data Analysis · Fall 2026

## Overview

This project investigates shared temporal patterns in U.S. job postings across 23 major occupational groups using spectral clustering. It examines how data preprocessing and feature engineering affect clustering quality and interpretation.

## Dataset

- **98,880** raw records covering **964 occupations**
- Monthly job posting counts from September 2015 to September 2025
- Sources: [NLx Job Posting Data](https://doi.org/10.5281/zenodo.22219027) and [O*NET](https://www.onetcenter.org/database.html)

## Methodology

- Data integration, preprocessing, and exploratory analysis
- Monthly percentage changes and standardized three-month moving averages
- Euclidean distance and binary epsilon-neighborhood graphs
- Spectral clustering, hyperparameter tuning, and silhouette evaluation

## Results

| Feature Representation | Best Silhouette Score | Cluster Sizes |
| --- | ---: | ---: |
| Monthly changes — full dataset | 0.3691 | 22:1 |
| Monthly changes — filtered dataset | 0.3715 | 22:1 |
| Standardized MA(3) — filtered dataset | 0.2724 | 16:7 |

Removing potentially unreliable observations improved silhouette scores across the tested thresholds, but singleton clusters persisted. Standardized moving averages produced more balanced clusters despite lower silhouette scores. Substantial overlap remained, highlighting the importance of evaluating clustering results against the research objective, not just one metric.

## Technologies

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Seaborn

## Technical Report

See the [project repository](https://github.com/yunjae0108/us-labor-market-clustering/tree/main) for the accompanying project materials. The report documents the mathematical formulation, experiments, visualizations, and limitations.
