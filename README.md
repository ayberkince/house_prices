House Prices: Advanced Regression Techniques

An end-to-end exploratory data analysis (EDA), feature engineering, and ensemble modeling project on the Kaggle House Prices: Advanced Regression Techniques dataset (train.csv and test.csv), combining and adapting approaches from two well-known Kaggle notebooks:

Pedro Marcelino — Comprehensive data exploration with Python (structured EDA, target variable inspection, relationship analysis, and data understanding)

Serigne — Stacked Regressions to predict House Prices (skewness handling with Box-Cox transformation, missing-value imputation, one-hot encoding, diverse base models, and out-of-fold stacking)

Project Overview

The notebook (Sale_Price.ipynb) predicts residential home sale prices (SalePrice) using a workflow that moves from visual exploration to regularized linear, kernel, boosting, and stacked ensemble models.

Key Steps in the Notebook

Setup & Data Loading

Loads train.csv (1460 rows, 81 columns) and test.csv (1459 rows, 80 columns).

Inspects target statistics and distribution (SalePrice), including skewness and kurtosis.

Exploratory Data Analysis (inspired by Marcelino)

Examines relationships between SalePrice and key predictors such as OverallQual, YearBuilt, TotalBsmtSF, and GrLivArea using scatter plots and box plots.

Identifies skewed numerical features and checks for missing values across train and test sets.

Feature Engineering & Preprocessing (inspired by Serigne)

Handles missing values across numeric and categorical features (e.g., basement and garage fields filled appropriately).

Applies log transformation to the target (SalePrice) and Box-Cox (boxcox1p) transformation to skewed numerical features.

One-hot encodes categorical variables with pd.get_dummies(...) and aligns train and test feature matrices as numeric (float) arrays.

Modeling & Ensembling

Trains and evaluates diverse regression algorithms using cross-validation (KFold + RMSLE):

Linear & Regularized: Lasso, ElasticNet, BayesianRidge, LassoLarsIC

Kernel: KernelRidge

Tree & Boosting: RandomForestRegressor, GradientBoostingRegressor, XGBoost, LightGBM

Implements custom scikit-learn-compatible ensemble classes:

AveragingModels — simple unweighted blending of cloned base models.

StackingAveragedModels — out-of-fold stacking using cross-validated base predictions fed into a meta-model.

Generates final predictions (transformed back from log space via np.expm1) and exports submission.csv.

Technologies & Libraries

Python 3.12 / JupyterLab

pandas, numpy, scipy

matplotlib, seaborn

scikit-learn

xgboost

lightgbm

Repository Structure

├── Sale_Price.ipynb    # Main EDA, preprocessing, and modeling notebook
├── README.md           # Project documentation
└── data/               # Local dataset folder (not tracked if excluded via .gitignore)


Acknowledgements

This project builds directly on the ideas and workflows shared by the Kaggle community:

Pedro Marcelino — Comprehensive data exploration with Python

Serigne — Stacked Regressions to predict House Prices
