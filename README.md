# Assignment 7: Multi-Class Model Selection using ROC and Precision-Recall Curves

**Student Name:** NAVEEN US

**Roll Number:** DA25M020

**Course:** DA5401 - Data Analytics Laboratory

## Notebook Overview

This notebook implements a comprehensive analysis of multi-class classification using the UCI Landsat Satellite dataset. The goal is to compare various classifier types using ROC (Receiver Operating Characteristic) and Precision-Recall Curves (PRC) for model selection, with special attention to performance across different decision thresholds. The analysis includes both well-performing and poorly-performing models to demonstrate the importance of proper evaluation metrics.

### Primary Objectives

- Apply ROC and PRC analysis for model selection in a multi-class classification environment.
- Compare six different classifiers spanning various complexity levels.
- Identify best and worst performing models using threshold-independent metrics.
- Understand trade-offs between precision and recall across different models.
- Provide comprehensive visualizations and interpretations of model performance.

## Key Components Implemented

### Part A: Data Preparation and Baseline

- Load UCI Landsat Satellite dataset (6 land cover classes).
- Filter out class 7 ("all types present") as specified.
- Perform exploratory data analysis (EDA):
  - Class distribution analysis
  - Spectral band distributions
  - Feature correlation analysis
  - Principal Component Analysis (PCA)
- Standardize features using StandardScaler.
- Train six models: KNN, Decision Tree, Dummy Classifier, Logistic Regression, Naive Bayes, and SVM.
- Calculate baseline metrics: Overall Accuracy and Weighted F1-Score.

### Part B: ROC Analysis for Model Selection

- Explain One-vs-Rest (OvR) approach for multi-class ROC analysis.
- Generate macro-averaged ROC curves for all six models.
- Calculate Area Under the Curve (AUC) for each model.
- Identify model with highest Macro-averaged AUC.
- Identify and explain models with AUC < 0.5 (worse than random).
- Visualize per-class and macro-averaged ROC curves.

### Part C: Precision-Recall Curve (PRC) Analysis

- Explain why PRC is suitable for imbalanced classes.
- Generate macro-averaged PRC curves for all six models.
- Calculate Average Precision (AP) for each model.
- Identify model with highest Average Precision.
- Analyze worst-performing model's PRC behavior.
- Visualize per-class and macro-averaged PRC curves.

### Part D: Final Recommendation

- Compare model rankings from F1-Score, ROC-AUC, and PRC-AP.
- Discuss trade-offs between different metrics.
- Provide final model recommendation with justification.
- Explain why rankings may differ across metrics.

### Brownie Points (Optional)

- Experiment with RandomForest and XGBoost classifiers.
- Identify additional model with AUC < 0.5.

## Key Findings & Conclusions (Summary)

- **Best Performing Models:** Support Vector Machine and Logistic Regression consistently showed high performance across ROC-AUC and PRC-AP metrics.
- **Worst Performing Models:** Dummy Classifier and Naive Bayes showed poor performance, with some classes having AUC < 0.5.
- **Metric Insights:**
  - ROC-AUC provides threshold-independent overall performance measure.
  - PRC-AP is more informative for understanding precision-recall trade-offs.
  - Simple accuracy can be misleading for multi-class problems.
- **Class-Specific Performance:** Different models excel at different classes, highlighting the importance of per-class analysis.
- **Spatial Features:** High correlation between neighboring pixels suggests spatial autocorrelation in satellite imagery.

## Files & Outputs Saved

### Notebook

- `assignment7.ipynb` — main analysis notebook with code, visualizations, and markdown explanations

### Data Files

- `sat.trn` — training data (downloaded from UCI repository)
- `sat.tst` — test data (downloaded from UCI repository)

### Visualization Outputs

- `01_class_distribution.png` — class distribution in train/test sets
- `02_spectral_bands_distribution.png` — spectral band distributions by class
- `03_boxplots_by_class.png` — boxplots of spectral bands across classes
- `04_correlation_heatmap.png` — feature correlation matrix
- `05_pca_variance.png` — PCA explained variance analysis
- `06_performance_comparison.png` — model performance comparison
- `07_roc_curves_*.png` — per-model ROC curves (6 files)
- `08_prc_curves_*.png` — per-model Precision-Recall curves (6 files)
- `09_macro_roc_comparison.png` — macro-averaged ROC comparison
- `10_macro_prc_comparison.png` — macro-averaged PRC comparison

### Documentation

- `README.md` — this file

## How to Run

1. Ensure you are in the correct directory:

   ```
   /Users/naveenus/Documents/MTech/Semester 1/Data Analytics Laboratory/Assignments/Assignment 7/
   ```
2. The dataset will be automatically downloaded when running the notebook, or you can manually download:

   - Training data: https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/sat.trn
   - Test data: https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/sat.tst
3. Open `assignment7.ipynb` in Jupyter Notebook / JupyterLab.
4. Run all cells sequentially to reproduce:

   - Data loading and preprocessing
   - Exploratory data analysis
   - Model training
   - ROC and PRC analysis
   - Visualizations and comparisons

## Requirements

Ensure the Python environment includes:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- urllib (for downloading data)

Install with:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Dataset Information

**Dataset:** Landsat Satellite (Statlog)

- **Source:** UCI Machine Learning Repository
- **Classes:** 6 land cover types (Red Soil, Cotton Crop, Grey Soil, Damp Grey Soil, Vegetation Stubble, Very Damp Grey Soil)
- **Features:** 36 features (4 spectral bands × 9 pixels in 3×3 neighborhood)
- **Training samples:** 4,435 (after filtering class 7)
- **Test samples:** 2,000 (after filtering class 7)

**Citation:** Blake, C. and Merz, C.J. (1998). UCI Repository of machine learning databases. Irvine, CA: University of California, Department of Information and Computer Science.

## Reproducibility Notes

- The notebook uses fixed random_state (42) for all models and train/test operations to ensure reproducibility.
- All visualizations are saved with high DPI (300) for publication quality.
- Feature standardization is applied consistently across all models.
- One-vs-Rest strategy is used for multi-class ROC and PRC analysis.

## Model Details

### Models Evaluated

1. **K-Nearest Neighbors (KNN)** — Instance-based learning with distance weighting
2. **Decision Tree** — Tree-based classifier with max_depth=10
3. **Dummy Classifier** — Baseline using prior strategy (expected poor performance)
4. **Logistic Regression** — Linear model with One-vs-Rest multi-class strategy
5. **Gaussian Naive Bayes** — Probabilistic classifier with independence assumption
6. **Support Vector Machine (SVM)** — RBF kernel with probability estimates enabled

### Evaluation Metrics

- **Accuracy:** Overall correct predictions
- **Precision, Recall, F1-Score:** Macro and weighted averages
- **ROC-AUC:** Area under ROC curve (macro-averaged)
- **Average Precision (AP):** Area under Precision-Recall curve (macro-averaged)
